#!/usr/bin/env python3
"""Training-style repeated-seed CV benchmark for Panel D (PFN + baselines).

Key behavior:
- No stratification: plain KFold only.
- Repeats are different random seeds (default 10 seeds).
- Methods: PFN, CatBoost, XGBoost, RandomForest.
- Exports all fold-level and prediction-level data used for plotting.

Alignment notes:
- PFN path uses descriptor features from common.prepare_xy (training-aligned PFN path).
- Baselines use the same raw 5-column one-hot pipeline as New_attempt/baselines/run_baselines.py.
- MAN ID columns like heda_id/to_id/tc_id are not used.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor
from matplotlib import pyplot as plt
from scipy.stats import ttest_rel
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from common import fit_tabpfn_pipeline, load_lipid_dataframe, predict_with_pipeline, prepare_xy

METHOD_ORDER = ["PFN", "CatBoost", "XGBoost", "RandomForest"]
BASELINE_FEATURE_COLUMNS = ["ligand_group", "head_group", "tail_1", "tail_2", "product"]
PALETTE = {
    "PFN": "#6C8EBF",
    "CatBoost": "#E39C45",
    "XGBoost": "#7FB77E",
    "RandomForest": "#CC6677",
}

PEARSON_METRICS = [
    ("pearson_full", "Pearson Correlation", "Pearson"),
    ("pearson_top25", "Top-25% Pearson", "Top-25% Pearson"),
]

R2_METRICS = [
    ("r2_full", "R2", "R2"),
    ("r2_top25", "Top-25% R2", "Top-25% R2"),
]


def apply_plot_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="talk",
        font="Helvetica",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        },
    )


def _safe_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    if float(np.std(y_true)) < 1e-12 or float(np.std(y_pred)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    if float(np.std(y_true)) < 1e-12:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def _top_fraction_indices(y_true: np.ndarray, frac: float) -> np.ndarray:
    n_top = max(3, int(math.ceil(frac * len(y_true))))
    return np.argsort(y_true)[-n_top:]


def eval_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, top_fraction: float) -> Dict[str, float]:
    idx = _top_fraction_indices(y_true, top_fraction)
    return {
        "pearson_full": _safe_pearson(y_true, y_pred),
        "pearson_top25": _safe_pearson(y_true[idx], y_pred[idx]),
        "r2_full": _safe_r2(y_true, y_pred),
        "r2_top25": _safe_r2(y_true[idx], y_pred[idx]),
    }


def star_from_pvalue(p: float) -> str:
    if np.isnan(p):
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return ""


def paired_ttest(ref: np.ndarray, other: np.ndarray) -> float:
    mask = np.isfinite(ref) & np.isfinite(other)
    if int(mask.sum()) < 2:
        return float("nan")
    res = ttest_rel(ref[mask], other[mask], nan_policy="omit")
    return float(res.pvalue) if np.isfinite(res.pvalue) else float("nan")


def onehot_train_test(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    cat_cols = [c for c in X_train_df.columns if X_train_df[c].dtype == "object"]
    num_cols = [c for c in X_train_df.columns if c not in cat_cols]
    pre = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("numeric", "passthrough", num_cols),
        ],
        remainder="drop",
    )
    X_train = pre.fit_transform(X_train_df)
    X_test = pre.transform(X_test_df)
    return np.asarray(X_train, dtype=np.float64), np.asarray(X_test, dtype=np.float64)


def fit_predict_method(
    method: str,
    *,
    X_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    X_train_base_df: pd.DataFrame,
    X_test_base_df: pd.DataFrame,
    y_train: np.ndarray,
    seed: int,
    fold: int,
    pfn_estimators: int,
    pfn_device: str,
    pfn_topk: int,
    catboost_device: str,
) -> np.ndarray:
    if method == "PFN":
        pipe = fit_tabpfn_pipeline(
            X_train_raw,
            y_train,
            estimators=pfn_estimators,
            device=pfn_device,
            random_state=seed + fold,
            topk=pfn_topk,
        )
        return predict_with_pipeline(pipe, X_test_raw)

    X_train_base, X_test_base = onehot_train_test(X_train_base_df, X_test_base_df)

    if method == "CatBoost":
        params: Dict[str, object] = {
            "loss_function": "RMSE",
            "iterations": 400,
            "depth": 6,
            "learning_rate": 0.05,
            "random_seed": seed,
            "verbose": False,
            "task_type": "GPU" if catboost_device == "gpu" else "CPU",
        }
        model = CatBoostRegressor(**params)
        model.fit(X_train_base, y_train)
        return np.asarray(model.predict(X_test_base), dtype=np.float64)

    if method == "XGBoost":
        model = XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=seed,
        )
        model.fit(X_train_base, y_train)
        return np.asarray(model.predict(X_test_base), dtype=np.float64)

    if method == "RandomForest":
        model = RandomForestRegressor(
            n_estimators=500,
            max_features=1.0,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train_base, y_train)
        return np.asarray(model.predict(X_test_base), dtype=np.float64)

    raise ValueError(f"Unknown method: {method}")


def plot_panel_d(
    dataset_name: str,
    seed_df: pd.DataFrame,
    out_path: Path,
    *,
    metric_specs: Sequence[Tuple[str, str, str]],
    metric_family: str,
) -> Dict[str, object]:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), sharex=True)
    stats_payload: Dict[str, object] = {
        "dataset": dataset_name,
        "panel": "D",
        "metric_family": metric_family,
        "tests": [],
    }

    for ax, (metric_col, title, y_label) in zip(axes, metric_specs):
        summary = (
            seed_df.groupby("method", as_index=False)[metric_col]
            .agg(mean="mean", std="std")
            .set_index("method")
            .reindex(METHOD_ORDER)
            .reset_index()
        )

        x = np.arange(len(METHOD_ORDER), dtype=float)
        means = summary["mean"].to_numpy(dtype=float)
        stds = summary["std"].fillna(0.0).to_numpy(dtype=float)

        ax.bar(
            x,
            means,
            yerr=stds,
            color=[PALETTE[m] for m in METHOD_ORDER],
            width=0.68,
            capsize=4,
            edgecolor="#333333",
            linewidth=0.7,
        )

        for i, method in enumerate(METHOD_ORDER):
            vals = seed_df.loc[seed_df["method"] == method, metric_col].to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(np.full_like(vals, x[i]) + jitter, vals, color="#222222", s=26, alpha=0.85, zorder=5)

        pfn_vals = seed_df.loc[seed_df["method"] == "PFN", metric_col].to_numpy(dtype=float)
        y_base = np.nanmax(means + stds) if np.isfinite(np.nanmax(means + stds)) else 0.0
        y_step = max(0.02, 0.05 * (y_base if y_base > 0 else 1.0))
        y_star = y_base + y_step

        for i, method in enumerate(METHOD_ORDER):
            if method == "PFN":
                continue
            vals = seed_df.loc[seed_df["method"] == method, metric_col].to_numpy(dtype=float)
            p_val = paired_ttest(pfn_vals, vals)
            star = star_from_pvalue(p_val)
            if star:
                ax.text(i, y_star, star, ha="center", va="bottom", fontsize=13, fontweight="bold")
            stats_payload["tests"].append(
                {
                    "metric": metric_col,
                    "comparison": f"PFN vs {method}",
                    "alternative": "two-sided",
                    "p_value": p_val,
                    "significance": star,
                }
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(METHOD_ORDER, rotation=20, ha="right")
        ax.set_ylabel(y_label)

    fig.suptitle(f"{dataset_name} | Panel D: 5-fold CV over multiple seeds (KFold only)", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return stats_payload


def run_dataset(
    *,
    dataset_name: str,
    data_path: Path,
    target_col: str,
    out_root: Path,
    seeds: Sequence[int],
    folds: int,
    top_fraction: float,
    pfn_estimators: int,
    pfn_device: str,
    pfn_topk: int,
    catboost_device: str,
    reference_seed: int,
    stratify_bins: int,
    seed_metric_policy: str,
) -> Dict[str, object]:
    df = load_lipid_dataframe(data_path, target_col)
    ignored_id_columns = [c for c in ["heda_id", "to_id", "tc_id"] if c in df.columns]
    X, y, df_valid, _ = prepare_xy(df, target_col)
    missing_base_cols = [c for c in BASELINE_FEATURE_COLUMNS if c not in df_valid.columns]
    if missing_base_cols:
        raise ValueError(f"Missing baseline feature columns in {dataset_name}: {missing_base_cols}")
    X_base_df = df_valid[BASELINE_FEATURE_COLUMNS].copy()
    row_ids = np.arange(len(y), dtype=int)

    fold_rows: List[Dict[str, object]] = []
    pred_rows: List[Dict[str, object]] = []

    for seed in seeds:
        stratify_labels = None
        if stratify_bins and stratify_bins > 1:
            bins = pd.qcut(y, q=stratify_bins, labels=False, duplicates="drop")
            n_bins = int(pd.Series(bins).nunique(dropna=True))
            if n_bins >= folds:
                stratify_labels = pd.Series(bins).to_numpy()
        if stratify_labels is not None:
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(X, stratify_labels)
        else:
            splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(X)

        for fold, (train_idx, test_idx) in enumerate(split_iter, start=1):
            X_train_raw, X_test_raw = X[train_idx], X[test_idx]
            X_train_base_df, X_test_base_df = X_base_df.iloc[train_idx], X_base_df.iloc[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            for method in METHOD_ORDER:
                y_pred = fit_predict_method(
                    method,
                    X_train_raw=X_train_raw,
                    X_test_raw=X_test_raw,
                    X_train_base_df=X_train_base_df,
                    X_test_base_df=X_test_base_df,
                    y_train=y_train,
                    seed=seed,
                    fold=fold,
                    pfn_estimators=pfn_estimators,
                    pfn_device=pfn_device,
                    pfn_topk=pfn_topk,
                    catboost_device=catboost_device,
                )

                metrics = eval_fold_metrics(y_test, y_pred, top_fraction)
                fold_rows.append(
                    {
                        "dataset": dataset_name,
                        "method": method,
                        "seed": int(seed),
                        "fold": int(fold),
                        "n_test": int(len(test_idx)),
                        **metrics,
                    }
                )

                for rid, yt, yp in zip(row_ids[test_idx], y_test, y_pred):
                    pred_rows.append(
                        {
                            "dataset": dataset_name,
                            "method": method,
                            "seed": int(seed),
                            "fold": int(fold),
                            "row_id": int(rid),
                            "y_true": float(yt),
                            "y_pred": float(yp),
                        }
                    )

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.DataFrame(pred_rows)

    seed_rows_oof: List[Dict[str, object]] = []
    for (ds, method, seed), g in pred_df.groupby(["dataset", "method", "seed"], sort=True):
        y_true_seed = g["y_true"].to_numpy(dtype=np.float64)
        y_pred_seed = g["y_pred"].to_numpy(dtype=np.float64)
        seed_metrics = eval_fold_metrics(y_true_seed, y_pred_seed, top_fraction)
        seed_rows_oof.append(
            {
                "dataset": ds,
                "method": method,
                "seed": int(seed),
                **seed_metrics,
            }
        )
    seed_df_oof = pd.DataFrame(seed_rows_oof).sort_values(["dataset", "method", "seed"])
    seed_df_foldmean = (
        fold_df.groupby(["dataset", "method", "seed"], as_index=False)
        .agg(
            pearson_full=("pearson_full", "mean"),
            pearson_top25=("pearson_top25", "mean"),
            r2_full=("r2_full", "mean"),
            r2_top25=("r2_top25", "mean"),
        )
        .sort_values(["dataset", "method", "seed"])
    )

    if seed_metric_policy == "oof":
        seed_df = seed_df_oof.copy()
    elif seed_metric_policy == "fold_mean":
        seed_df = seed_df_foldmean.copy()
    else:
        # hybrid (default): baselines use OOF (matches baseline scripts),
        # PFN uses fold-mean (matches backbone PFN training metrics.json).
        seed_df = seed_df_oof.copy()
        key_cols = ["dataset", "method", "seed"]
        metric_cols = ["pearson_full", "pearson_top25", "r2_full", "r2_top25"]
        pfn_fold = seed_df_foldmean.loc[seed_df_foldmean["method"] == "PFN", key_cols + metric_cols]
        seed_df = seed_df.merge(
            pfn_fold,
            on=key_cols,
            how="left",
            suffixes=("", "_pfn_fold"),
        )
        for col in metric_cols:
            pfn_col = f"{col}_pfn_fold"
            seed_df[col] = np.where(
                seed_df["method"].eq("PFN") & seed_df[pfn_col].notna(),
                seed_df[pfn_col],
                seed_df[col],
            )
            seed_df.drop(columns=[pfn_col], inplace=True)
        seed_df = seed_df.sort_values(["dataset", "method", "seed"]).reset_index(drop=True)

    summary_df = (
        seed_df.groupby(["dataset", "method"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            pearson_full_mean=("pearson_full", "mean"),
            pearson_full_std=("pearson_full", "std"),
            pearson_top25_mean=("pearson_top25", "mean"),
            pearson_top25_std=("pearson_top25", "std"),
            r2_full_mean=("r2_full", "mean"),
            r2_full_std=("r2_full", "std"),
            r2_top25_mean=("r2_top25", "mean"),
            r2_top25_std=("r2_top25", "std"),
        )
        .sort_values(["dataset", "method"])
    )

    ds_out = out_root / dataset_name
    ds_out.mkdir(parents=True, exist_ok=True)

    fold_df.to_csv(ds_out / "cv_fold_metrics.csv", index=False)
    seed_df.to_csv(ds_out / "cv_seed_metrics.csv", index=False)
    seed_df_oof.to_csv(ds_out / "cv_seed_metrics_oof.csv", index=False)
    seed_df_foldmean.to_csv(ds_out / "cv_seed_metrics_foldmean.csv", index=False)
    summary_df.to_csv(ds_out / "cv_summary_metrics.csv", index=False)
    pred_df.to_csv(ds_out / "cv_fold_predictions.csv", index=False)
    seed_fold_df = fold_df.loc[fold_df["seed"] == int(reference_seed)].copy()
    seed_seed_df = seed_df.loc[seed_df["seed"] == int(reference_seed)].copy()
    seed_pred_df = pred_df.loc[pred_df["seed"] == int(reference_seed)].copy()
    seed_fold_df.to_csv(ds_out / f"cv_fold_metrics_seed{reference_seed}.csv", index=False)
    seed_seed_df.to_csv(ds_out / f"cv_seed_metrics_seed{reference_seed}.csv", index=False)
    seed_pred_df.to_csv(ds_out / f"cv_fold_predictions_seed{reference_seed}.csv", index=False)

    # Explicit plot data exports (seed-level points used by panel D bars)
    seed_df.to_csv(ds_out / "panel_d_plot_data.csv", index=False)

    stats_pearson = plot_panel_d(
        dataset_name,
        seed_df,
        ds_out / "panel_D_pearson.png",
        metric_specs=PEARSON_METRICS,
        metric_family="pearson",
    )
    stats_r2 = plot_panel_d(
        dataset_name,
        seed_df,
        ds_out / "panel_D_r2.png",
        metric_specs=R2_METRICS,
        metric_family="r2",
    )

    payload = {
        "dataset": dataset_name,
        "data_path": str(data_path),
        "target_col": target_col,
        "n_rows": int(len(y)),
        "settings": {
            "n_seeds": len(list(seeds)),
            "seeds": [int(s) for s in seeds],
            "folds": folds,
            "splitter": "StratifiedKFold" if stratify_bins and stratify_bins > 1 else "KFold",
            "stratification": bool(stratify_bins and stratify_bins > 1),
            "top_fraction": top_fraction,
            "methods": METHOD_ORDER,
            "pfn_estimators": pfn_estimators,
            "pfn_device": pfn_device,
            "pfn_topk": pfn_topk,
            "catboost_device": catboost_device,
            "reference_seed": int(reference_seed),
            "stratify_bins": int(stratify_bins),
            "seed_metric_policy": seed_metric_policy,
            "ignored_id_columns_in_source_data": ignored_id_columns,
            "feature_policy": "PFN: descriptor_features_from_prepare_xy; baselines: onehot([ligand_group,head_group,tail_1,tail_2,product])",
            "baseline_feature_columns": BASELINE_FEATURE_COLUMNS,
        },
        "panel_d_stats": {
            "pearson": stats_pearson,
            "r2": stats_r2,
        },
    }
    (ds_out / "panel_d_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Panel D benchmark with training-style repeated seeds (no stratified kfold)")
    parser.add_argument("--aa-data", type=Path, default=Path("../../data/AA_lib_R3_log10.csv"))
    parser.add_argument("--aa-target", type=str, default="Mean_Log10")
    parser.add_argument("--man-data", type=Path, default=Path("../../data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--man-target", type=str, default="log10")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs_panel_d_training_repeats"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--top-fraction", type=float, default=0.25)
    parser.add_argument("--pfn-estimators", type=int, default=48)
    parser.add_argument("--pfn-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--pfn-topk", type=int, default=0)
    parser.add_argument("--catboost-device", type=str, default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--reference-seed", type=int, default=42)
    parser.add_argument(
        "--seed-metric-policy",
        type=str,
        default="hybrid",
        choices=["hybrid", "oof", "fold_mean"],
        help="hybrid: PFN fold-mean + baselines OOF; oof: all OOF; fold_mean: all fold-mean.",
    )
    parser.add_argument(
        "--aa-stratify-bins",
        type=int,
        default=0,
        help=">1 enables stratified bins for AA folds; default 0 keeps plain KFold.",
    )
    parser.add_argument(
        "--man-stratify-bins",
        type=int,
        default=0,
        help=">1 enables stratified bins for MAN folds; default 0 keeps plain KFold.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    aa_path = (script_dir / args.aa_data).resolve()
    man_path = (script_dir / args.man_data).resolve()
    out_root = (script_dir / args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = [args.seed_start + i for i in range(args.n_seeds)]

    apply_plot_style()

    aa_payload = run_dataset(
        dataset_name="AA",
        data_path=aa_path,
        target_col=args.aa_target,
        out_root=out_root,
        seeds=seeds,
        folds=args.folds,
        top_fraction=args.top_fraction,
        pfn_estimators=args.pfn_estimators,
        pfn_device=args.pfn_device,
        pfn_topk=args.pfn_topk,
        catboost_device=args.catboost_device,
        reference_seed=args.reference_seed,
        stratify_bins=args.aa_stratify_bins,
        seed_metric_policy=args.seed_metric_policy,
    )

    man_payload = run_dataset(
        dataset_name="MAN",
        data_path=man_path,
        target_col=args.man_target,
        out_root=out_root,
        seeds=seeds,
        folds=args.folds,
        top_fraction=args.top_fraction,
        pfn_estimators=args.pfn_estimators,
        pfn_device=args.pfn_device,
        pfn_topk=args.pfn_topk,
        catboost_device=args.catboost_device,
        reference_seed=args.reference_seed,
        stratify_bins=args.man_stratify_bins,
        seed_metric_policy=args.seed_metric_policy,
    )

    combined = {
        "settings": {
            "n_seeds": args.n_seeds,
            "seed_start": args.seed_start,
            "seeds": seeds,
            "folds": args.folds,
            "splitter": "KFold",
            "stratification": False,
            "top_fraction": args.top_fraction,
            "methods": METHOD_ORDER,
            "pfn_estimators": args.pfn_estimators,
            "pfn_device": args.pfn_device,
            "pfn_topk": args.pfn_topk,
            "catboost_device": args.catboost_device,
            "reference_seed": args.reference_seed,
            "seed_metric_policy": args.seed_metric_policy,
            "aa_stratify_bins": args.aa_stratify_bins,
            "man_stratify_bins": args.man_stratify_bins,
            "feature_policy": "PFN: descriptor_features_from_prepare_xy; baselines: onehot([ligand_group,head_group,tail_1,tail_2,product])",
            "baseline_feature_columns": BASELINE_FEATURE_COLUMNS,
        },
        "datasets": [aa_payload, man_payload],
    }
    (out_root / "panel_d_benchmark_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print(f"Panel D benchmark outputs written to: {out_root}")


if __name__ == "__main__":
    main()
