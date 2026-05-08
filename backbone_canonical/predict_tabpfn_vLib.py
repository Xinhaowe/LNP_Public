#!/usr/bin/env python3
"""Predict Box-Cox targets for an unlabeled library using the saved TabPFN pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from tqdm import tqdm

# Descriptor configuration copied from training
PRODUCT_DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]
PRODUCT_DESCRIPTOR_CALC = MolecularDescriptorCalculator(PRODUCT_DESCRIPTOR_NAMES)
BASIC_DESCRIPTOR_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
]
COMPONENT_COLUMNS = ["ligand_group", "head_group", "tail_1", "tail_2"]


def _batched_predict(model, data: np.ndarray, batch_size: int) -> np.ndarray:
    """Run TabPFN predictions in smaller chunks to limit GPU memory usage."""
    if data.size == 0:
        return np.empty((0,), dtype=np.float64)
    if batch_size is None or batch_size <= 0 or batch_size >= len(data):
        return model.predict(data)

    preds: List[np.ndarray] = []
    for start in range(0, len(data), batch_size):
        end = start + batch_size
        preds.append(model.predict(data[start:end]))
    return np.concatenate(preds, axis=0)


def _product_descriptors(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        values = PRODUCT_DESCRIPTOR_CALC.CalcDescriptors(mol)
    except Exception:
        return None
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def _basic_descriptors(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(len(BASIC_DESCRIPTOR_FUNCS), dtype=np.float64)
    values = []
    for _, func in BASIC_DESCRIPTOR_FUNCS:
        try:
            values.append(float(func(mol)))
        except Exception:
            values.append(0.0)
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def compute_descriptor_matrix(df: pd.DataFrame, show_progress: bool = False) -> Tuple[pd.DataFrame, List[int]]:
    records: List[np.ndarray] = []
    valid_indices: List[int] = []
    iterator = enumerate(df["product"].tolist())
    if show_progress:
        iterator = tqdm(iterator, total=len(df), desc="RDKit descriptors", leave=False)
    for idx, smi in iterator:
        prod = _product_descriptors(smi)
        if prod is None:
            continue
        comp_descs = [_basic_descriptors(df.iloc[idx][col]) for col in COMPONENT_COLUMNS]
        records.append(np.concatenate([prod] + comp_descs))
        valid_indices.append(idx)

    descriptor_names = [f"prod_desc_{name}" for name in PRODUCT_DESCRIPTOR_NAMES]
    component_names: List[str] = []
    for col in COMPONENT_COLUMNS:
        component_names.extend([f"{col}_{name}" for name, _ in BASIC_DESCRIPTOR_FUNCS])
    columns = descriptor_names + component_names

    descriptor_df = pd.DataFrame(records, columns=columns, dtype=np.float64)
    descriptor_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    descriptor_df.fillna(descriptor_df.mean(), inplace=True)
    descriptor_df.fillna(0.0, inplace=True)
    return descriptor_df, valid_indices


def plot_distribution(preds: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.hist(preds, bins=60, color="#4C72B0", alpha=0.85)
    plt.xlabel("Predicted Box-Cox value")
    plt.ylabel("Count")
    plt.title("TabPFN predictions (Box-Cox scale)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict Box-Cox targets on an unlabeled library using TabPFN")
    parser.add_argument("--data", type=Path, default=Path("../data/AA-vLibrary_v4_canonical.csv"))
    parser.add_argument("--pipeline", type=Path, default=Path("./models/tabpfn_pipeline.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("./result"))
    parser.add_argument("--start", type=int, default=0, help="Row index to start from")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of rows to process")
    parser.add_argument(
        "--device",
        type=str.lower,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device used by TabPFN (auto -> cuda if available, otherwise cpu)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Chunk size for TabPFN inference; smaller values reduce GPU memory usage",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=20000,
        help="Number of input rows to load per chunk when computing descriptors",
    )
    parser.add_argument(
        "--save-descriptors",
        action="store_true",
        help="Persist the computed descriptor matrices (with source_row) for each chunk",
    )
    args = parser.parse_args()

    # Ensure we load TabPFN weights onto CPU regardless of how they were saved
    if args.device in {"auto", "cuda"}:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    original_torch_load = torch.load

    def cpu_load(*args, **kwargs):
        if "map_location" not in kwargs:
            kwargs["map_location"] = torch.device("cpu")
        return original_torch_load(*args, **kwargs)

    torch.load = cpu_load
    try:
        pipeline: Dict[str, object] = joblib.load(args.pipeline)
    finally:
        torch.load = original_torch_load

    var_selector = pipeline["var_selector"]
    skb = pipeline["select_kbest"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]

    preferred_device = args.device
    if preferred_device == "auto":
        preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
    if preferred_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available.")

    torch_device = torch.device(preferred_device)
    model.device = preferred_device
    model.devices_ = (torch_device,)
    model.use_autocast_ = preferred_device == "cuda"
    model.model_.to(torch_device)
    if getattr(model, "executor_", None) is not None:
        model.executor_.model = model.executor_.model.to(torch_device)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "vlib_predictions_boxcox_tabpfn_no_to8.csv"
    summary_path = output_dir / "vlib_prediction_summary_no_to8.json"

    if results_path.exists():
        results_path.unlink()

    descriptor_dir = None
    if args.save_descriptors:
        descriptor_dir = output_dir / "descriptors"
        descriptor_dir.mkdir(parents=True, exist_ok=True)

    total_rows_read = 0
    rows_considered = 0
    total_predictions = 0
    total_invalid_rows = 0
    chunk_counter = 0
    all_preds: List[np.ndarray] = []

    required_columns = COMPONENT_COLUMNS + ["product"]
    reader = pd.read_csv(args.data, chunksize=args.chunk_size)

    for raw_chunk in reader:
        chunk_len = len(raw_chunk)
        chunk_start_idx = total_rows_read
        chunk_end_idx = chunk_start_idx + chunk_len
        total_rows_read = chunk_end_idx

        # Normalize column names on first chunk
        raw_chunk.columns = [c.strip().lower() for c in raw_chunk.columns]

        missing = [col for col in required_columns if col not in raw_chunk.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if chunk_end_idx <= args.start:
            continue

        start_in_chunk = max(args.start - chunk_start_idx, 0)
        chunk = raw_chunk.iloc[start_in_chunk:].reset_index(drop=True)
        chunk_global_start = chunk_start_idx + start_in_chunk

        if args.limit is not None:
            remaining = args.limit - rows_considered
            if remaining <= 0:
                break
            if len(chunk) > remaining:
                chunk = chunk.iloc[:remaining].reset_index(drop=True)

        if chunk.empty:
            continue

        rows_considered += len(chunk)
        chunk_counter += 1

        descriptor_df, valid_idx = compute_descriptor_matrix(
            chunk, show_progress=(chunk_counter == 1)
        )
        if not valid_idx:
            total_invalid_rows += len(chunk)
            continue

        source_rows = [chunk_global_start + idx for idx in valid_idx]
        descriptor_df.insert(0, "source_row", source_rows)

        df_valid = chunk.iloc[valid_idx].reset_index(drop=True)
        df_valid.insert(0, "source_row", source_rows)

        if descriptor_dir is not None:
            descriptor_path = descriptor_dir / f"descriptors_chunk_{chunk_counter:04d}.parquet"
            descriptor_df.to_parquet(descriptor_path, index=False)

        X = descriptor_df.drop(columns=["source_row"]).to_numpy(dtype=np.float64)
        X_var = var_selector.transform(X)
        if skb is not None:
            X_sel = skb.transform(X_var)
        else:
            X_sel = X_var
        X_scaled = scaler.transform(X_sel)

        preds_bc = _batched_predict(model, X_scaled, args.batch_size)
        df_valid["pred_boxcox"] = preds_bc

        all_preds.append(preds_bc)
        total_predictions += len(preds_bc)
        total_invalid_rows += len(chunk) - len(preds_bc)

        mode = "w" if chunk_counter == 1 else "a"
        header = chunk_counter == 1
        df_valid.to_csv(results_path, index=False, mode=mode, header=header)

        if args.limit is not None and rows_considered >= args.limit:
            break

    if total_predictions == 0:
        raise RuntimeError("No valid molecules parsed from the product SMILES column.")

    preds_concat = np.concatenate(all_preds, axis=0) if len(all_preds) > 1 else all_preds[0]
    plot_distribution(preds_concat, output_dir / "vlib_prediction_distribution_no_to8.png")

    summary = {
        "num_samples": int(total_predictions),
        "invalid_rows_dropped": int(total_invalid_rows),
        "data": str(args.data),
        "pipeline": str(args.pipeline),
        "start": args.start,
        "limit": args.limit,
        "chunk_size": args.chunk_size,
        "chunks_processed": chunk_counter,
        "rows_considered": int(rows_considered),
        "device": preferred_device,
        "batch_size": args.batch_size,
        "descriptors_saved": bool(descriptor_dir),
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    print("Saved predictions to", results_path)
    print("Saved distribution plot to", output_dir / "vlib_prediction_distribution_no_to8.png")

if __name__ == "__main__":
    main()

