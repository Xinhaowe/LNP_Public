#!/usr/bin/env python3
"""Train TabPFN on log10 target using product + grouped component descriptors."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tabpfn.regressor import TabPFNRegressor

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
    values = []
    for _, func in BASIC_DESCRIPTOR_FUNCS:
        try:
            values.append(float(func(mol)))
        except Exception:
            values.append(0.0)
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def compute_descriptor_matrix(df: pd.DataFrame, feature_set: str) -> Tuple[pd.DataFrame, List[int]]:
    records: List[np.ndarray] = []
    valid_indices: List[int] = []
    for idx, smi in enumerate(df["product"].tolist()):
        prod = _product_descriptors(smi) if feature_set in {"product", "both"} else None
        if feature_set in {"product", "both"} and prod is None:
            continue
        comp_descs = []
        if feature_set in {"group", "both"}:
            comp_descs = [_basic_descriptors(df.iloc[idx][col]) for col in COMPONENT_COLUMNS]
        if feature_set == "product":
            records.append(prod)
        elif feature_set == "group":
            records.append(np.concatenate(comp_descs))
        else:
            records.append(np.concatenate([prod] + comp_descs))
        valid_indices.append(idx)

    columns: List[str] = []
    if feature_set in {"product", "both"}:
        columns.extend([f"prod_desc_{name}" for name in PRODUCT_DESCRIPTOR_NAMES])
    if feature_set in {"group", "both"}:
        component_names: List[str] = []
        for col in COMPONENT_COLUMNS:
            component_names.extend([f"{col}_{name}" for name, _ in BASIC_DESCRIPTOR_FUNCS])
        columns += component_names
    descriptor_df = pd.DataFrame(records, columns=columns, dtype=np.float64)
    descriptor_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    descriptor_df.fillna(descriptor_df.mean(), inplace=True)
    descriptor_df.fillna(0.0, inplace=True)
    descriptor_df = descriptor_df.clip(lower=-1e6, upper=1e6)
    return descriptor_df, valid_indices


@dataclass
class Metrics:
    mse: float
    rmse: float
    mae: float
    r2: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "mse": self.mse,
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
        }


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    mse = mean_squared_error(y_true, y_pred)
    return Metrics(
        mse=float(mse),
        rmse=float(math.sqrt(mse)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
    )


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    order = np.argsort(y_true)
    y_sorted = y_true[order]
    yhat_sorted = y_pred[order]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(y_sorted, label="y (sorted)", lw=2)
    plt.plot(yhat_sorted, label="ŷ (sorted)", lw=2)
    plt.xlabel("Sample (sorted by y)")
    plt.ylabel("Normalization mean")
    plt.title(f"{title}: Sorted y vs ŷ")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(y_true, y_pred, alpha=0.7, edgecolor="k")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", linewidth=2)
    plt.xlabel("y (true)")
    plt.ylabel("ŷ (predicted)")
    plt.title(f"{title}: Scatter y vs ŷ")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def stratify_bins(y: np.ndarray, bins: int, folds: int) -> np.ndarray | None:
    if bins <= 1:
        return None
    labels = pd.qcut(y, q=bins, labels=False, duplicates="drop")
    n_bins = int(pd.Series(labels).nunique(dropna=True))
    if n_bins < folds:
        return None
    return pd.Series(labels).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TabPFN on log10 target (product + grouped component descriptors)"
    )
    parser.add_argument("--data", type=Path, default=Path("../data/AA_lib_R3_log10.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("log10_AA_productonly"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--stratify-bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=48)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument("--target", type=str, default="Mean_Log10")
    parser.add_argument(
        "--feature-set",
        type=str,
        default="both",
        choices=["product", "group", "both"],
        help="Use product descriptors, grouped component descriptors, or both.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_path = args.data
    if not data_path.exists():
        candidates = [
            script_dir / data_path,
            script_dir.parent / data_path,
            script_dir.parent / "data" / data_path.name,
        ]
        data_path = next((cand for cand in candidates if cand.exists()), data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Could not find data at {args.data}")

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]
    target_col = args.target.lower()
    required = ["product", target_col]
    if args.feature_set in {"group", "both"}:
        required += COMPONENT_COLUMNS
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    descriptor_df, valid_idx = compute_descriptor_matrix(df, args.feature_set)
    if not valid_idx:
        raise RuntimeError("No valid molecules after descriptor computation.")
    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    descriptor_df = descriptor_df.reset_index(drop=True)

    X = descriptor_df.to_numpy(dtype=np.float64)
    y = df_valid[target_col].to_numpy(dtype=np.float64)

    base_dir = (script_dir / args.output_dir).resolve()
    if args.feature_set:
        base_dir = base_dir.parent / f"{base_dir.name}_{args.feature_set}"
    models_dir = base_dir / "models"
    result_dir = base_dir / "result"
    models_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    strat_labels = stratify_bins(y, args.stratify_bins, args.folds)
    if strat_labels is not None:
        kf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        split_iter = kf.split(X, strat_labels)
    else:
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        split_iter = kf.split(X)

    all_metrics: List[Metrics] = []
    y_pred_oof = np.empty_like(y)
    selection_enabled = args.topk > 0

    for fold, (train_idx, val_idx) in enumerate(split_iter, start=1):
        X_train_raw, X_val_raw = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        var_selector = VarianceThreshold(threshold=1e-6)
        X_train_var = var_selector.fit_transform(X_train_raw)
        X_val_var = var_selector.transform(X_val_raw)

        if selection_enabled and args.topk < X_train_var.shape[1]:
            skb = SelectKBest(f_regression, k=args.topk)
            X_train_sel = skb.fit_transform(X_train_var, y_train)
            X_val_sel = skb.transform(X_val_var)
        else:
            skb = None
            X_train_sel = X_train_var
            X_val_sel = X_val_var

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_sel)
        X_val_scaled = scaler.transform(X_val_sel)

        device = args.device if args.device in {"cpu", "cuda"} else "cpu"
        model = TabPFNRegressor(
            n_estimators=args.estimators,
            device=device,
            random_state=args.seed + fold,
        )
        model.fit(X_train_scaled, y_train)
        val_pred = model.predict(X_val_scaled)

        metrics = evaluate_metrics(y_val, val_pred)
        all_metrics.append(metrics)
        y_pred_oof[val_idx] = val_pred
        print(f"Fold {fold}: R2={metrics.r2:.4f} | RMSE={metrics.rmse:.4f} | MAE={metrics.mae:.4f}")

    plot_predictions(
        y,
        y_pred_oof,
        result_dir / "y_vs_yhat.png",
        f"TabPFN log10 ({args.feature_set} features)",
    )

    avg_metrics = {
        key: float(np.mean([getattr(m, key) for m in all_metrics]))
        for key in ["mse", "rmse", "mae", "r2"]
    }
    print("Average metrics:", avg_metrics)

    var_selector_full = VarianceThreshold(threshold=1e-6)
    X_full_var = var_selector_full.fit_transform(X)

    if selection_enabled and args.topk < X_full_var.shape[1]:
        skb_full = SelectKBest(f_regression, k=args.topk)
        X_full_sel = skb_full.fit_transform(X_full_var, y)
    else:
        skb_full = None
        X_full_sel = X_full_var

    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full_sel)

    device = args.device if args.device in {"cpu", "cuda"} else "cpu"
    model_full = TabPFNRegressor(
        n_estimators=args.estimators,
        device=device,
        random_state=args.seed,
    )
    model_full.fit(X_full_scaled, y)
    train_pred = model_full.predict(X_full_scaled)
    train_metrics = evaluate_metrics(y, train_pred).to_dict()

    pipeline = {
        "var_selector": var_selector_full,
        "select_kbest": skb_full,
        "scaler": scaler_full,
        "model": model_full,
        "feature_columns": descriptor_df.columns.tolist(),
        "target": target_col,
        "config": {
            "estimators": args.estimators,
            "topk": args.topk,
            "device": args.device,
            "seed": args.seed,
            "folds": args.folds,
            "stratify_bins": args.stratify_bins,
            "data": str(data_path),
            "feature_set": args.feature_set,
        },
    }
    joblib.dump(pipeline, models_dir / "tabpfn_pipeline.pkl")

    metrics_payload = {
        "cv_metrics": [m.to_dict() for m in all_metrics],
        "cv_average": avg_metrics,
        "train_metrics": train_metrics,
    }
    (result_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    predictions_df = pd.DataFrame(
        {
            "entry_id": df_valid.get("entry_id", pd.Series(range(len(df_valid)))),
            "y_true": y,
            "y_pred_full": train_pred,
            "y_pred_oof": y_pred_oof,
        }
    )
    predictions_df.to_csv(result_dir / "training_predictions.csv", index=False)

    print(f"Artifacts saved to {base_dir}")


if __name__ == "__main__":
    main()
