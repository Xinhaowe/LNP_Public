#!/usr/bin/env python3
"""Tree model baselines (CatBoost, XGBoost, RandomForest) on canonical log2 dataset."""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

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


def gpu_available() -> bool:
    # Honor CUDA_VISIBLE_DEVICES if explicitly disabled
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        return False
    try:
        import torch  # noqa: WPS433
        return torch.cuda.is_available()
    except Exception:
        return False


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    spearman = spearmanr(y_true, y_pred).statistic
    pearson = pearsonr(y_true, y_pred)[0]
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearman),
        "pearson": float(pearson),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CatBoost/XGBoost/RandomForest baselines on canonical log2 dataset."
    )
    parser.add_argument("--data", type=Path, default=Path("../../data/input_R3_log2_canonical.csv"))
    parser.add_argument("--target", type=str, default="normalization_mean_log2")
    parser.add_argument("--output-dir", type=Path, default=Path("result_models"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU (avoids CUDA OOM).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["catboost", "xgboost", "random_forest"],
        choices=["catboost", "xgboost", "random_forest"],
        help="Models to run.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap for quick tests (uses first N rows).",
    )
    args = parser.parse_args()

    out_dir = (Path(__file__).resolve().parent / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    required = set(COMPONENT_COLUMNS + ["product", args.target])
    if missing := required - set(df.columns):
        raise ValueError(f"Missing columns: {missing}")

    if args.max_rows:
        df = df.head(args.max_rows).copy()

    descriptor_df, valid_idx = compute_descriptor_matrix(df)
    if not valid_idx:
        raise RuntimeError("No valid molecules after descriptor computation.")
    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    X = descriptor_df.to_numpy(dtype=np.float64)
    y = df_valid[args.target].to_numpy(dtype=np.float64)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    cv = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rng = random.Random(args.seed)
    use_gpu = False if args.force_cpu else gpu_available()

    def run_cv(build_model):
        preds = np.zeros_like(y, dtype=np.float64)
        fold_metrics: List[Dict[str, float]] = []
        for train_idx, val_idx in cv.split(X):
            model = build_model()
            model.fit(X[train_idx], y[train_idx])
            val_pred = model.predict(X[val_idx])
            preds[val_idx] = val_pred
            fold_metrics.append(eval_metrics(y[val_idx], val_pred))
        oof_metrics = eval_metrics(y, preds)
        return preds, fold_metrics, oof_metrics

    def save_outputs(model_name: str, model, oof_pred: np.ndarray, train_pred: np.ndarray, fold_metrics, oof_metrics, train_metrics, params):
        model_dir = out_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump({"model": model, "scaler": scaler}, model_dir / f"{model_name}_model.joblib")

        metrics_payload = {
            "cv_metrics": fold_metrics,
            "cv_average": oof_metrics,
            "train_metrics": train_metrics,
            "best_params": params,
            "folds": args.folds,
            "trials": args.trials if model_name == "catboost" else None,
            "use_gpu": use_gpu if model_name == "catboost" else None,
        }
        (model_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

        preds_df = pd.DataFrame({
            "entry_id": df_valid.get("entry_id", pd.Series(range(len(df_valid)))),
            "y_true": y,
            "y_pred_oof": oof_pred,
            "y_pred_train": train_pred,
        })
        preds_df.to_csv(model_dir / "training_predictions.csv", index=False)

    if "catboost" in args.models:
        def sample_params() -> Dict[str, float | int | str]:
            return {
                "iterations": rng.randint(600, 1200),
                "depth": rng.randint(6, 10),
                "learning_rate": 10 ** rng.uniform(-2.0, -0.5),
                "l2_leaf_reg": 10 ** rng.uniform(-1.0, 1.0),
                "bagging_temperature": rng.uniform(0.0, 5.0),
                "task_type": "GPU" if use_gpu else "CPU",
                "loss_function": "RMSE",
                "bootstrap_type": "Bayesian",
                "verbose": False,
            }

        best_metrics: Dict[str, float] | None = None
        best_params: Dict[str, float | int | str] | None = None
        best_pred: np.ndarray | None = None
        best_fold_metrics: List[Dict[str, float]] | None = None

        for trial in range(1, args.trials + 1):
            params = sample_params()
            preds, fold_metrics, oof_metrics = run_cv(lambda: CatBoostRegressor(**params))
            print(f"[catboost] Trial {trial}: RMSE={oof_metrics['rmse']:.4f} | R2={oof_metrics['r2']:.4f}")
            if best_metrics is None or oof_metrics["rmse"] < best_metrics["rmse"]:
                best_metrics = oof_metrics
                best_params = params
                best_pred = preds.copy()
                best_fold_metrics = fold_metrics

        assert best_params is not None and best_pred is not None and best_fold_metrics is not None
        best_model = CatBoostRegressor(**best_params)
        best_model.fit(X, y)
        train_pred = best_model.predict(X)
        train_metrics = eval_metrics(y, train_pred)
        save_outputs(
            model_name="catboost",
            model=best_model,
            oof_pred=best_pred,
            train_pred=train_pred,
            fold_metrics=best_fold_metrics,
            oof_metrics=best_metrics,
            train_metrics=train_metrics,
            params=best_params,
        )

    if "xgboost" in args.models:
        xgb_params = {
            "n_estimators": 400,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "random_state": args.seed,
            "n_jobs": 8,
            "tree_method": "hist",
        }
        oof_pred, fold_metrics, oof_metrics = run_cv(lambda: XGBRegressor(**xgb_params))
        final_model = XGBRegressor(**xgb_params)
        final_model.fit(X, y)
        train_pred = final_model.predict(X)
        train_metrics = eval_metrics(y, train_pred)
        save_outputs(
            model_name="xgboost",
            model=final_model,
            oof_pred=oof_pred,
            train_pred=train_pred,
            fold_metrics=fold_metrics,
            oof_metrics=oof_metrics,
            train_metrics=train_metrics,
            params=xgb_params,
        )

    if "random_forest" in args.models:
        rf_params = {
            "n_estimators": 600,
            "max_depth": None,
            "max_features": 0.8,
            "random_state": args.seed,
            "n_jobs": -1,
        }
        oof_pred, fold_metrics, oof_metrics = run_cv(lambda: RandomForestRegressor(**rf_params))
        final_model = RandomForestRegressor(**rf_params)
        final_model.fit(X, y)
        train_pred = final_model.predict(X)
        train_metrics = eval_metrics(y, train_pred)
        save_outputs(
            model_name="random_forest",
            model=final_model,
            oof_pred=oof_pred,
            train_pred=train_pred,
            fold_metrics=fold_metrics,
            oof_metrics=oof_metrics,
            train_metrics=train_metrics,
            params=rf_params,
        )

    print(f"Saved metrics to {out_dir}")


if __name__ == "__main__":
    main()
