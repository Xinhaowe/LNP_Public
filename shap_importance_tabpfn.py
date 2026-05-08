#!/usr/bin/env python3
"""Compute SHAP feature importance for a trained TabPFN pipeline."""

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

from tabpfn_extensions.interpretability import shap as shap_module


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
    values: List[float] = []
    for _, func in BASIC_DESCRIPTOR_FUNCS:
        try:
            values.append(float(func(mol)))
        except Exception:
            values.append(0.0)
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def compute_descriptor_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[int]]:
    records: List[np.ndarray] = []
    valid_indices: List[int] = []
    for idx, smi in enumerate(df["product"].tolist()):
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
    descriptor_df = descriptor_df.clip(lower=-1e6, upper=1e6)
    return descriptor_df, valid_indices


def feature_names_after_selection(pipeline: Dict[str, object]) -> List[str]:
    feature_columns: List[str] = pipeline["feature_columns"]  # type: ignore[index]
    var_selector = pipeline["var_selector"]
    var_support = var_selector.get_support(indices=True)
    names_after_var = [feature_columns[i] for i in var_support]

    skb = pipeline["select_kbest"]
    if skb is not None:
        skb_support = skb.get_support(indices=True)
        return [names_after_var[i] for i in skb_support]
    return names_after_var


def prepare_model_device(model, device: str) -> str:
    import torch  # noqa: WPS433

    preferred_device = device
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
    return preferred_device


def main() -> None:
    parser = argparse.ArgumentParser(description="SHAP feature importance for TabPFN pipeline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--sample-size", type=int, default=100, help="Subsample rows for SHAP (speed).")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--algorithm", type=str, default="permutation", help="SHAP algorithm for TabPFN extension.")
    parser.add_argument("--top-k", type=int, default=20, help="Top features to plot.")
    args = parser.parse_args()

    data_path = args.data
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    pipeline_path = args.pipeline
    if not pipeline_path.exists():
        raise FileNotFoundError(pipeline_path)

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = COMPONENT_COLUMNS + ["product"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    descriptor_df, valid_idx = compute_descriptor_matrix(df)
    if not valid_idx:
        raise RuntimeError("No valid molecules after descriptor computation.")

    pipeline: Dict[str, object] = joblib.load(pipeline_path)
    var_selector = pipeline["var_selector"]
    skb = pipeline["select_kbest"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]

    if args.device in {"auto", "cuda"}:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    preferred_device = prepare_model_device(model, args.device)

    feature_cols = pipeline["feature_columns"]
    descriptor_df = descriptor_df.reindex(columns=feature_cols, fill_value=0.0)
    X_all = descriptor_df.to_numpy(dtype=np.float64)
    X_var = var_selector.transform(X_all)
    if skb is not None:
        X_sel = skb.transform(X_var)
    else:
        X_sel = X_var
    X_scaled = scaler.transform(X_sel)

    feature_names = feature_names_after_selection(pipeline)

    if args.sample_size is not None and 0 < args.sample_size < X_scaled.shape[0]:
        rng = np.random.default_rng(args.random_state)
        sample_idx = np.sort(rng.choice(X_scaled.shape[0], size=args.sample_size, replace=False))
        X_scaled = X_scaled[sample_idx]

    X_df = pd.DataFrame(X_scaled, columns=feature_names)
    shap_values = shap_module.get_shap_values(
        estimator=model,
        test_x=X_df,
        attribute_names=feature_names,
        algorithm=args.algorithm,
    )

    shap_values = np.asarray(shap_values)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    importances = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values(
        by="mean_abs_shap", ascending=False
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "shap_values.npy", shap_values)
    importances.to_csv(output_dir / "shap_feature_importance.csv", index=False)

    top = importances.head(args.top_k)
    plt.figure(figsize=(9, max(4, 0.35 * len(top))))
    plt.barh(top["feature"][::-1], top["mean_abs_shap"][::-1])
    plt.xlabel("Mean |SHAP|")
    plt.title(f"Top {args.top_k} SHAP feature importances")
    plt.tight_layout()
    plt.savefig(output_dir / "shap_feature_importance_top.png", dpi=300)
    plt.close()

    summary = {
        "data": str(data_path),
        "pipeline": str(pipeline_path),
        "device": preferred_device,
        "n_samples": int(X_scaled.shape[0]),
        "n_features": int(X_scaled.shape[1]),
        "algorithm": args.algorithm,
        "top_k_plot": args.top_k,
    }
    (output_dir / "shap_feature_importance_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Saved SHAP importance to {output_dir}")


if __name__ == "__main__":
    main()
