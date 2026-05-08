#!/usr/bin/env python3
"""TabPFN transfer learning with SMILES-as-language hashed n-gram features."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tabpfn.regressor import TabPFNRegressor


COMPONENT_COLUMNS = ["head_group", "tail_1", "tail_2"]


def stable_hash(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def smiles_to_ngram_hash(smiles: str, ngram: int, n_bins: int) -> np.ndarray:
    vec = np.zeros(n_bins, dtype=np.float64)
    if not smiles:
        return vec
    if len(smiles) < ngram:
        idx = stable_hash(smiles) % n_bins
        vec[idx] += 1.0
        return vec
    for i in range(len(smiles) - ngram + 1):
        token = smiles[i : i + ngram]
        idx = stable_hash(token) % n_bins
        vec[idx] += 1.0
    return vec


def build_feature_matrix(df: pd.DataFrame, ngram: int, n_bins: int) -> np.ndarray:
    matrices = []
    for col in COMPONENT_COLUMNS:
        col_vals = df[col].astype(str).tolist()
        matrices.append(np.vstack([smiles_to_ngram_hash(s, ngram, n_bins) for s in col_vals]))
    return np.concatenate(matrices, axis=1)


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


def load_dataset(path: Path, target_col: str, source_name: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = COMPONENT_COLUMNS + [target_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    df = df.copy()
    df["source"] = source_name
    df["source_row"] = np.arange(len(df))
    y = df[target_col].to_numpy(dtype=np.float64)
    meta = df[["source", "source_row"]].reset_index(drop=True)
    return df, y, meta


def augment_man(
    X: np.ndarray,
    y: np.ndarray,
    is_man: np.ndarray,
    weight: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if weight <= 1.0 or not is_man.any():
        return X, y

    blocks = [X]
    y_blocks = [y]

    X_man = X[is_man]
    y_man = y[is_man]

    full_reps = max(0, int(math.floor(weight)) - 1)
    for _ in range(full_reps):
        blocks.append(X_man)
        y_blocks.append(y_man)

    frac = weight - math.floor(weight)
    if frac > 1e-8:
        k = max(1, int(round(frac * len(X_man))))
        idx = rng.integers(0, len(X_man), size=k)
        blocks.append(X_man[idx])
        y_blocks.append(y_man[idx])

    return np.concatenate(blocks, axis=0), np.concatenate(y_blocks, axis=0)


def stratify_bins(y: np.ndarray, bins: int, folds: int) -> np.ndarray | None:
    if bins <= 1:
        return None
    labels = pd.qcut(y, q=bins, labels=False, duplicates="drop")
    n_bins = int(pd.Series(labels).nunique(dropna=True))
    if n_bins < folds:
        return None
    return pd.Series(labels).to_numpy()


def run_training_for_weight(
    X: np.ndarray,
    y: np.ndarray,
    is_man: np.ndarray,
    feature_names: List[str],
    args: argparse.Namespace,
    weight: float,
) -> Tuple[Dict[str, object], Dict[str, object], pd.DataFrame]:
    if args.cv_on == "man":
        man_idx = np.where(is_man)[0]
        y_man = y[man_idx]
        strat_labels = stratify_bins(y_man, args.stratify_bins, args.folds)
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        ) if strat_labels is not None else KFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        )
        split_iter = splitter.split(y_man, strat_labels) if strat_labels is not None else splitter.split(y_man)
        non_man_idx = np.where(~is_man)[0]
        split_indices = [
            (np.concatenate([non_man_idx, man_idx[train_idx]]), man_idx[val_idx])
            for train_idx, val_idx in split_iter
        ]
    else:
        strat_labels = stratify_bins(y, args.stratify_bins, args.folds)
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        ) if strat_labels is not None else KFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        )
        split_iter = splitter.split(X, strat_labels) if strat_labels is not None else splitter.split(X)
        split_indices = list(split_iter)

    all_metrics: List[Metrics] = []
    y_pred_oof = np.full(y.shape, np.nan, dtype=np.float64)
    selection_enabled = args.topk > 0

    for fold, (train_idx, val_idx) in enumerate(split_indices, start=1):
        rng = np.random.default_rng(args.seed + fold)
        X_train_raw, X_val_raw = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        is_man_train = is_man[train_idx]

        X_train_aug, y_train_aug = augment_man(X_train_raw, y_train, is_man_train, weight, rng)

        var_selector = VarianceThreshold(threshold=1e-6)
        X_train_var = var_selector.fit_transform(X_train_aug)
        X_val_var = var_selector.transform(X_val_raw)

        if selection_enabled and args.topk < X_train_var.shape[1]:
            skb = SelectKBest(f_regression, k=args.topk)
            X_train_sel = skb.fit_transform(X_train_var, y_train_aug)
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
        model.fit(X_train_scaled, y_train_aug)
        val_pred = model.predict(X_val_scaled)

        metrics = evaluate_metrics(y_val, val_pred)
        all_metrics.append(metrics)
        y_pred_oof[val_idx] = val_pred
        print(
            f"Weight {weight} | Fold {fold}: R2={metrics.r2:.4f} | RMSE={metrics.rmse:.4f} | MAE={metrics.mae:.4f}"
        )

    avg_metrics = {
        key: float(np.mean([getattr(m, key) for m in all_metrics]))
        for key in ["mse", "rmse", "mae", "r2"]
    }
    print(f"Weight {weight} | Average metrics: {avg_metrics}")

    rng_full = np.random.default_rng(args.seed + 999)
    X_full_aug, y_full_aug = augment_man(X, y, is_man, weight, rng_full)

    var_selector_full = VarianceThreshold(threshold=1e-6)
    X_full_var = var_selector_full.fit_transform(X_full_aug)

    if selection_enabled and args.topk < X_full_var.shape[1]:
        skb_full = SelectKBest(f_regression, k=args.topk)
        X_full_sel = skb_full.fit_transform(X_full_var, y_full_aug)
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
    model_full.fit(X_full_scaled, y_full_aug)

    X_base_var = var_selector_full.transform(X)
    if skb_full is not None:
        X_base_sel = skb_full.transform(X_base_var)
    else:
        X_base_sel = X_base_var
    X_base_scaled = scaler_full.transform(X_base_sel)

    train_pred = model_full.predict(X_base_scaled)
    train_metrics = evaluate_metrics(y, train_pred).to_dict()

    pipeline = {
        "var_selector": var_selector_full,
        "select_kbest": skb_full,
        "scaler": scaler_full,
        "model": model_full,
        "feature_columns": feature_names,
        "target": args.man_target,
        "config": {
            "estimators": args.estimators,
            "topk": args.topk,
            "device": args.device,
            "seed": args.seed,
            "folds": args.folds,
            "stratify_bins": args.stratify_bins,
            "man_weight": weight,
            "ngram": args.ngram,
            "n_bins": args.n_bins,
        },
    }

    metrics_payload = {
        "cv_metrics": [m.to_dict() for m in all_metrics],
        "cv_average": avg_metrics,
        "train_metrics": train_metrics,
    }

    predictions_df = pd.DataFrame(
        {
            "y_true": y,
            "y_pred_full": train_pred,
            "y_pred_oof": y_pred_oof,
        }
    )

    return pipeline, metrics_payload, predictions_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TabPFN transfer with SMILES language n-grams (AA + MAN)")
    parser.add_argument("--aa-path", type=Path, default=Path("/home/haowei/Lipid/New_attempt/data/AA_lib_R3_log10.csv"))
    parser.add_argument("--man-path", type=Path, default=Path("/home/haowei/Lipid/New_attempt/data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--aa-target", type=str, default="Mean_Log10")
    parser.add_argument("--man-target", type=str, default="log10")
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--stratify-bins", type=int, default=10)
    parser.add_argument("--cv-on", type=str, choices=["man", "all"], default="man")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=48)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument("--ngram", type=int, default=2)
    parser.add_argument("--n-bins", type=int, default=512)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    aa_path = args.aa_path
    man_path = args.man_path
    if not aa_path.exists():
        aa_path = (script_dir / args.aa_path).resolve()
    if not man_path.exists():
        man_path = (script_dir / args.man_path).resolve()

    df_aa, y_aa, meta_aa = load_dataset(aa_path, args.aa_target.lower(), "aa")
    df_man, y_man, meta_man = load_dataset(man_path, args.man_target.lower(), "man")

    X_aa = build_feature_matrix(df_aa, args.ngram, args.n_bins)
    X_man = build_feature_matrix(df_man, args.ngram, args.n_bins)

    X_all = np.concatenate([X_aa, X_man], axis=0)
    y_all = np.concatenate([y_aa, y_man], axis=0)
    meta = pd.concat([meta_aa, meta_man], ignore_index=True).reset_index(drop=True)
    is_man = meta["source"].to_numpy() == "man"

    feature_names = []
    for col in COMPONENT_COLUMNS:
        feature_names.extend([f"{col}_ngram_{i}" for i in range(args.n_bins)])

    output_dir = (script_dir / args.output_dir).resolve()
    models_dir = output_dir / "models"
    result_dir = output_dir / "result"
    models_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    weight_results = []
    best_weight = None
    best_r2 = -np.inf
    best_payload = None
    best_pipeline = None
    best_preds = None

    for weight in args.weights:
        pipeline, metrics_payload, predictions_df = run_training_for_weight(
            X_all, y_all, is_man, feature_names, args, weight
        )
        weight_results.append(
            {
                "weight": float(weight),
                "cv_average": metrics_payload["cv_average"],
                "train_metrics": metrics_payload["train_metrics"],
            }
        )
        if metrics_payload["cv_average"]["r2"] > best_r2:
            best_r2 = metrics_payload["cv_average"]["r2"]
            best_weight = weight
            best_payload = metrics_payload
            best_pipeline = pipeline
            best_preds = predictions_df.copy()

    if best_weight is None or best_pipeline is None or best_payload is None or best_preds is None:
        raise RuntimeError("No successful training runs.")

    joblib.dump(best_pipeline, models_dir / "tabpfn_pipeline.pkl")

    (result_dir / "metrics.json").write_text(json.dumps(best_payload, indent=2))
    summary = {
        "weights_tested": [float(w) for w in args.weights],
        "weight_results": weight_results,
        "best_weight": float(best_weight),
        "best_cv_r2": float(best_r2),
        "aa_rows": int(len(df_aa)),
        "man_rows": int(len(df_man)),
        "total_rows": int(len(X_all)),
        "aa_target": args.aa_target,
        "man_target": args.man_target,
        "cv_on": args.cv_on,
        "ngram": args.ngram,
        "n_bins": args.n_bins,
    }
    (result_dir / "weight_search_summary.json").write_text(json.dumps(summary, indent=2))

    best_preds = best_preds.reset_index(drop=True)
    best_preds.insert(0, "source", meta["source"])
    best_preds.insert(1, "source_row", meta["source_row"])
    best_preds.to_csv(result_dir / "training_predictions.csv", index=False)

    print(f"Best weight: {best_weight} (CV R2={best_r2:.4f})")
    print(f"Artifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
