#!/usr/bin/env python3
"""Predict log2 normalization values on vLib with extra head/tail structural descriptors."""

from __future__ import annotations

import argparse
import json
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

PRODUCT_DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]
PRODUCT_DESCRIPTOR_CALC = MolecularDescriptorCalculator(PRODUCT_DESCRIPTOR_NAMES)
COMPONENT_DESCRIPTOR_CALC = MolecularDescriptorCalculator(PRODUCT_DESCRIPTOR_NAMES)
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
STRUCTURED_COLUMNS = ["head_group", "tail_1", "tail_2"]


def _descriptor_array(values: Tuple[float, ...]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def _product_descriptors(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        values = PRODUCT_DESCRIPTOR_CALC.CalcDescriptors(mol)
    except Exception:
        return None
    return _descriptor_array(values)


def _full_descriptors(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(len(PRODUCT_DESCRIPTOR_NAMES), dtype=np.float64)
    try:
        values = COMPONENT_DESCRIPTOR_CALC.CalcDescriptors(mol)
    except Exception:
        return np.zeros(len(PRODUCT_DESCRIPTOR_NAMES), dtype=np.float64)
    return _descriptor_array(values)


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
    return _descriptor_array(tuple(values))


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
        structured_descs = [_full_descriptors(df.iloc[idx][col]) for col in STRUCTURED_COLUMNS]
        records.append(np.concatenate([prod] + comp_descs + structured_descs))
        valid_indices.append(idx)

    descriptor_names = [f"prod_desc_{name}" for name in PRODUCT_DESCRIPTOR_NAMES]
    component_names: List[str] = []
    for col in COMPONENT_COLUMNS:
        component_names.extend([f"{col}_{name}" for name, _ in BASIC_DESCRIPTOR_FUNCS])
    structured_names: List[str] = []
    for col in STRUCTURED_COLUMNS:
        structured_names.extend([f"{col}_desc_{name}" for name in PRODUCT_DESCRIPTOR_NAMES])
    columns = descriptor_names + component_names + structured_names

    descriptor_df = pd.DataFrame(records, columns=columns, dtype=np.float64)
    descriptor_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    descriptor_df.fillna(descriptor_df.mean(), inplace=True)
    descriptor_df.fillna(0.0, inplace=True)
    return descriptor_df, valid_indices


def plot_distribution(preds: np.ndarray, path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.hist(preds, bins=60, color="#4C72B0", alpha=0.85)
    plt.xlabel("Predicted log2 normalization value")
    plt.ylabel("Count")
    plt.title("TabPFN log2 predictions distribution")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict log2 normalization on vLib using TabPFN backbone_log model")
    parser.add_argument("--data", type=Path, default=Path("../../data/AA-vLibrary_v4_canonical.csv"))
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=Path("../log10_AA/models/tabpfn_pipeline.pkl"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("inference"))
    parser.add_argument("--chunk-size", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_path = (script_dir / args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    output_dir = (script_dir / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = ["ligand_group", "head_group", "tail_1", "tail_2", "product"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in data: {missing}")

    end = args.start + args.limit if args.limit is not None else None
    df = df.iloc[args.start:end].reset_index(drop=True)

    import torch

    original_torch_load = torch.load

    def cpu_load(*load_args, **load_kwargs):
        if "map_location" not in load_kwargs:
            load_kwargs["map_location"] = torch.device("cpu")
        return original_torch_load(*load_args, **load_kwargs)

    torch.load = cpu_load
    try:
        pipeline_path = (script_dir / args.pipeline).resolve()
        if not pipeline_path.exists():
            fallback = (script_dir.parent / "log10_AA" / "models" / "tabpfn_pipeline.pkl").resolve()
            pipeline_path = fallback if fallback.exists() else pipeline_path
        pipeline: Dict[str, object] = joblib.load(pipeline_path)
    finally:
        torch.load = original_torch_load

    var_selector = pipeline["var_selector"]
    skb = pipeline["select_kbest"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]
    feature_columns = pipeline["feature_columns"]

    torch_device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    model.device = "cuda" if torch_device.type == "cuda" else "cpu"
    model.devices_ = (torch_device,)
    model.use_autocast_ = False
    model.model_.to(torch_device)
    if getattr(model, "executor_", None) is not None:
        model.executor_.model = model.executor_.model.to(torch_device)

    batch_size = args.batch_size
    chunk_size = args.chunk_size
    results: List[pd.DataFrame] = []
    invalid_total = 0

    for start in tqdm(range(0, len(df), chunk_size), desc="TabPFN inference", unit="chunk"):
        batch = df.iloc[start:start + chunk_size].reset_index(drop=True)
        descriptor_df, valid_idx = compute_descriptor_matrix(batch, show_progress=True)
        if not valid_idx:
            invalid_total += len(batch)
            continue
        if len(valid_idx) != len(batch):
            invalid_total += len(batch) - len(valid_idx)

        batch_valid = batch.iloc[valid_idx].reset_index(drop=True)
        descriptor_df = descriptor_df.reindex(columns=feature_columns, fill_value=0.0)

        X_var = var_selector.transform(descriptor_df.to_numpy(dtype=np.float64))
        if skb is not None:
            X_sel = skb.transform(X_var)
        else:
            X_sel = X_var
        X_scaled = scaler.transform(X_sel)

        preds: List[np.ndarray] = []
        for bs_start in range(0, X_scaled.shape[0], batch_size):
            bs_end = bs_start + batch_size
            preds.append(model.predict(X_scaled[bs_start:bs_end]))
        preds = np.concatenate(preds, axis=0)

        result_batch = batch_valid.copy()
        result_batch["pred_log2_normalization"] = preds
        results.append(result_batch)

    if not results:
        raise RuntimeError("No valid molecules processed.")

    results_df = pd.concat(results, ignore_index=True)
    output_csv = output_dir / "vlib_predictions_log2_canonical_v4.csv"
    results_df.to_csv(output_csv, index=False)

    plot_distribution(results_df["pred_log2_normalization"].to_numpy(), output_dir / "prediction_distribution_canonical_v4.png")

    summary = {
        "num_samples": int(len(results_df)),
        "invalid_smiles_filtered": int(invalid_total),
        "start_index": args.start,
        "end_index": args.start + len(results_df),
        "chunk_size": chunk_size,
        "batch_size": batch_size,
    }
    (output_dir / "prediction_summary_canonical_v4.json").write_text(json.dumps(summary, indent=2))

    print("Saved predictions to", output_csv)
    print("Saved distribution plot to", output_dir / "prediction_distribution_canonical_v4.png")
    print("Saved summary to", output_dir / "prediction_summary_canonical_v4.json")


if __name__ == "__main__":
    main()
