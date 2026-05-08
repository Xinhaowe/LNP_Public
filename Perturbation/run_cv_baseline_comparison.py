#!/usr/bin/env python3
"""Repeated-CV comparison of PFN + baselines on AA/MAN with D/E style plots.

Panel D:
- Pearson correlation on full test folds.
- Pearson correlation on top 25% highest y_true samples in each test fold.
- Two-sided paired t-tests vs PFN.

Panel E:
- Same two metrics across label-noise levels.
- One-sided paired t-tests (PFN > baseline) at high-noise levels.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import ttest_rel
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from catboost import CatBoostRegressor
from common import fit_tabpfn_pipeline, load_lipid_dataframe, predict_with_pipeline, prepare_xy

METHOD_ORDER = ["PFN", "CatBoost", "XGBoost", "RandomForest", "LiON"]
PALETTE = {
    "PFN": "#6C8EBF",
    "CatBoost": "#E39C45",
    "XGBoost": "#7FB77E",
    "RandomForest": "#CC6677",
    "LiON": "#8A6FB1",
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
    std_true = float(np.std(y_true))
    std_pred = float(np.std(y_pred))
    if std_true < 1e-12 or std_pred < 1e-12:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def pearson_top_fraction(y_true: np.ndarray, y_pred: np.ndarray, frac: float) -> float:
    if len(y_true) < 4:
        return float("nan")
    n_top = max(3, int(math.ceil(frac * len(y_true))))
    idx = np.argsort(y_true)[-n_top:]
    return _safe_pearson(y_true[idx], y_pred[idx])


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    if float(np.std(y_true)) < 1e-12:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def r2_top_fraction(y_true: np.ndarray, y_pred: np.ndarray, frac: float) -> float:
    if len(y_true) < 4:
        return float("nan")
    n_top = max(3, int(math.ceil(frac * len(y_true))))
    idx = np.argsort(y_true)[-n_top:]
    return _safe_r2(y_true[idx], y_pred[idx])


def build_stratify_labels(y: np.ndarray, bins: int, folds: int) -> np.ndarray | None:
    if bins <= 1:
        return None
    labels = pd.qcut(y, q=min(bins, len(y)), labels=False, duplicates="drop")
    n_bins = int(pd.Series(labels).nunique(dropna=True))
    if n_bins < folds:
        return None
    return np.asarray(labels)


def build_repeated_splits(
    X: np.ndarray,
    y: np.ndarray,
    *,
    folds: int,
    repeats: int,
    seed: int,
    stratify_bins: int,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for rep in range(repeats):
        rep_seed = seed + rep
        strat_labels = build_stratify_labels(y, stratify_bins, folds)
        if strat_labels is not None:
            splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rep_seed)
            split_iter = splitter.split(X, strat_labels)
            split_method = "stratified_kfold"
        else:
            splitter = KFold(n_splits=folds, shuffle=True, random_state=rep_seed)
            split_iter = splitter.split(X)
            split_method = "kfold"

        for fold, (train_idx, test_idx) in enumerate(split_iter, start=1):
            rows.append(
                {
                    "repeat": int(rep),
                    "fold": int(fold),
                    "split_method": split_method,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "split_id": f"r{rep}_f{fold}",
                }
            )
    return rows


def fit_predict_method(
    method: str,
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    smiles_train: np.ndarray,
    smiles_test: np.ndarray,
    lion_cache_dir: Path,
    lion_epochs: int,
    lion_gpu: int,
    lion_conda_env: str,
    lion_worker_script: Path,
    pfn_estimators: int,
    pfn_device: str,
    pfn_topk: int,
    seed: int,
) -> np.ndarray:
    if method == "PFN":
        pipe = fit_tabpfn_pipeline(
            X_train,
            y_train,
            estimators=pfn_estimators,
            device=pfn_device,
            random_state=seed,
            topk=pfn_topk,
        )
        return predict_with_pipeline(pipe, X_test)

    if method == "CatBoost":
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=900,
            depth=8,
            learning_rate=0.05,
            l2_leaf_reg=3.0,
            random_seed=seed,
            verbose=False,
        )
        model.fit(X_train, y_train)
        return np.asarray(model.predict(X_test), dtype=np.float64)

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
            n_jobs=8,
            tree_method="hist",
        )
        model.fit(X_train, y_train)
        return np.asarray(model.predict(X_test), dtype=np.float64)

    if method == "RandomForest":
        model = RandomForestRegressor(
            n_estimators=600,
            max_depth=None,
            max_features=0.8,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)
        return np.asarray(model.predict(X_test), dtype=np.float64)

    if method == "LiON":
        lion_cache_dir.mkdir(parents=True, exist_ok=True)
        train_csv = lion_cache_dir / "train.csv"
        test_csv = lion_cache_dir / "test.csv"
        preds_csv = lion_cache_dir / "preds.csv"

        pd.DataFrame(
            {
                "smiles": smiles_train,
                "quantified_delivery": y_train,
            }
        ).to_csv(train_csv, index=False)
        pd.DataFrame(
            {
                "smiles": smiles_test,
                "quantified_delivery": np.zeros(len(smiles_test), dtype=np.float64),
            }
        ).to_csv(test_csv, index=False)

        cmd = [
            "conda",
            "run",
            "-n",
            lion_conda_env,
            "python",
            str(lion_worker_script),
            "--train-csv",
            str(train_csv),
            "--test-csv",
            str(test_csv),
            "--preds-csv",
            str(preds_csv),
            "--work-dir",
            str(lion_cache_dir),
            "--epochs",
            str(lion_epochs),
            "--seed",
            str(seed),
            "--gpu",
            str(lion_gpu),
        ]
        subprocess.run(cmd, check=True)

        pred_df = pd.read_csv(preds_csv)
        if "quantified_delivery" in pred_df.columns:
            y_pred = pred_df["quantified_delivery"].to_numpy(dtype=np.float64)
        elif "pred_0" in pred_df.columns:
            y_pred = pred_df["pred_0"].to_numpy(dtype=np.float64)
        else:
            num_cols = pred_df.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                raise ValueError(f"LiON preds file has no numeric columns: {preds_csv}")
            y_pred = pred_df[num_cols[0]].to_numpy(dtype=np.float64)
        if y_pred.shape[0] != X_test.shape[0]:
            raise ValueError(
                f"LiON prediction size mismatch: got {y_pred.shape[0]}, expected {X_test.shape[0]}"
            )
        return y_pred

    raise ValueError(f"Unknown method: {method}")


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


def paired_ttest(
    ref: np.ndarray,
    other: np.ndarray,
    *,
    alternative: str = "two-sided",
) -> float:
    mask = np.isfinite(ref) & np.isfinite(other)
    if int(mask.sum()) < 2:
        return float("nan")
    r = ref[mask]
    o = other[mask]
    res = ttest_rel(r, o, nan_policy="omit")
    if not np.isfinite(res.pvalue):
        return float("nan")
    p2 = float(res.pvalue)
    t = float(res.statistic)

    if alternative == "two-sided":
        return p2
    if alternative == "greater":
        return p2 / 2.0 if t > 0 else 1.0 - (p2 / 2.0)
    if alternative == "less":
        return p2 / 2.0 if t < 0 else 1.0 - (p2 / 2.0)
    raise ValueError(f"Unknown alternative: {alternative}")


def _compute_hue_offsets(n_hue: int, total_width: float = 0.82) -> np.ndarray:
    step = total_width / n_hue
    start = -total_width / 2.0 + step / 2.0
    return np.array([start + i * step for i in range(n_hue)], dtype=float)


def plot_panel_d(
    dataset_name: str,
    rep_df: pd.DataFrame,
    out_path: Path,
    *,
    metric_specs: Sequence[Tuple[str, str, str]],
    metric_family: str,
    title_suffix: str,
) -> Dict[str, object]:
    d_df = rep_df[rep_df["sigma"] == 0.0].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.6), sharex=True)
    stats_payload: Dict[str, object] = {
        "dataset": dataset_name,
        "panel": "D",
        "metric_family": metric_family,
        "tests": [],
    }

    for ax, (metric_col, metric_label, y_label) in zip(axes, metric_specs):
        summary = (
            d_df.groupby("method", as_index=False)[metric_col]
            .agg(mean="mean", std="std")
            .set_index("method")
            .reindex(METHOD_ORDER)
            .reset_index()
        )

        x = np.arange(len(METHOD_ORDER), dtype=float)
        means = summary["mean"].to_numpy(dtype=float)
        stds = summary["std"].fillna(0.0).to_numpy(dtype=float)
        colors = [PALETTE[m] for m in METHOD_ORDER]

        ax.bar(x, means, yerr=stds, color=colors, width=0.68, capsize=4, edgecolor="#333333", linewidth=0.7)

        for i, method in enumerate(METHOD_ORDER):
            vals = d_df.loc[d_df["method"] == method, metric_col].to_numpy(dtype=float)
            if len(vals) == 0:
                continue
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(np.full_like(vals, x[i]) + jitter, vals, color="#222222", s=26, alpha=0.85, zorder=5)

        pfn_vals = d_df.loc[d_df["method"] == "PFN", metric_col].to_numpy(dtype=float)
        y_base = np.nanmax(means + stds) if np.isfinite(np.nanmax(means + stds)) else 0.0
        y_step = max(0.02, 0.05 * (y_base if y_base > 0 else 1.0))
        y_star = y_base + y_step

        for i, method in enumerate(METHOD_ORDER):
            if method == "PFN":
                continue
            method_vals = d_df.loc[d_df["method"] == method, metric_col].to_numpy(dtype=float)
            p_val = paired_ttest(pfn_vals, method_vals, alternative="two-sided")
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

        ax.set_title(metric_label)
        ax.set_xticks(x)
        ax.set_xticklabels(METHOD_ORDER, rotation=20, ha="right")
        ax.set_ylabel(y_label)

    fig.suptitle(f"{dataset_name} | D: Performance Comparison ({title_suffix})", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return stats_payload


def plot_panel_e(
    dataset_name: str,
    rep_df: pd.DataFrame,
    out_path: Path,
    *,
    high_noise_threshold: float,
    metric_specs: Sequence[Tuple[str, str, str]],
    metric_family: str,
    title_suffix: str,
) -> Dict[str, object]:
    sigma_levels = sorted(rep_df["sigma"].dropna().unique().tolist())
    sigma_labels = [f"σ={s:g}" for s in sigma_levels]
    sigma_to_pos = {s: i for i, s in enumerate(sigma_levels)}

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 9.6), sharex=True)
    hue_offsets = _compute_hue_offsets(len(METHOD_ORDER), total_width=0.82)

    stats_payload: Dict[str, object] = {
        "dataset": dataset_name,
        "panel": "E",
        "metric_family": metric_family,
        "high_noise_threshold": high_noise_threshold,
        "tests": [],
    }

    for ax, (metric_col, title, y_label) in zip(axes, metric_specs):
        plot_df = rep_df.copy()
        plot_df["sigma_label"] = plot_df["sigma"].map(lambda s: f"σ={s:g}")

        sns.boxplot(
            data=plot_df,
            x="sigma_label",
            y=metric_col,
            hue="method",
            order=sigma_labels,
            hue_order=METHOD_ORDER,
            palette=[PALETTE[m] for m in METHOD_ORDER],
            width=0.82,
            dodge=True,
            showfliers=False,
            linewidth=0.9,
            ax=ax,
        )

        for h_idx, method in enumerate(METHOD_ORDER):
            method_df = plot_df[plot_df["method"] == method]
            for sigma in sigma_levels:
                vals = method_df.loc[method_df["sigma"] == sigma, metric_col].to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                x_center = sigma_to_pos[sigma] + hue_offsets[h_idx]
                jitter = np.linspace(-0.035, 0.035, len(vals)) if len(vals) > 1 else np.array([0.0])
                ax.scatter(
                    np.full_like(vals, x_center) + jitter,
                    vals,
                    s=18,
                    alpha=0.65,
                    color="#1f1f1f",
                    zorder=5,
                )

        for h_idx, method in enumerate(METHOD_ORDER):
            medians = []
            x_positions = []
            for sigma in sigma_levels:
                vals = plot_df.loc[
                    (plot_df["method"] == method) & (plot_df["sigma"] == sigma),
                    metric_col,
                ].to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                medians.append(float(np.nanmedian(vals)))
                x_positions.append(sigma_to_pos[sigma] + hue_offsets[h_idx])
            if medians:
                ax.plot(
                    x_positions,
                    medians,
                    linestyle="--",
                    linewidth=1.7,
                    color=PALETTE[method],
                    alpha=0.95,
                )

        high_df = plot_df[plot_df["sigma"] >= high_noise_threshold]
        pfn_vec = (
            high_df[high_df["method"] == "PFN"]
            .sort_values(["repeat", "sigma"])[metric_col]
            .to_numpy(dtype=float)
        )
        p_text_lines = []
        for method in METHOD_ORDER:
            if method == "PFN":
                continue
            other_vec = (
                high_df[high_df["method"] == method]
                .sort_values(["repeat", "sigma"])[metric_col]
                .to_numpy(dtype=float)
            )
            n = min(len(pfn_vec), len(other_vec))
            p_val = paired_ttest(pfn_vec[:n], other_vec[:n], alternative="greater")
            star = star_from_pvalue(p_val)
            p_text_lines.append(f"PFN>{method}: p={p_val:.3g}{' ' + star if star else ''}")
            stats_payload["tests"].append(
                {
                    "metric": metric_col,
                    "comparison": f"PFN vs {method}",
                    "alternative": "one-sided (PFN > baseline)",
                    "noise_filter": f"sigma >= {high_noise_threshold}",
                    "p_value": p_val,
                    "significance": star,
                }
            )

        ax.set_title(title)
        ax.set_ylabel(y_label)
        ax.legend_.remove()
        ax.text(
            0.01,
            0.04,
            "\n".join(p_text_lines),
            transform=ax.transAxes,
            fontsize=10,
            va="bottom",
            ha="left",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "#cccccc"},
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHOD_ORDER), frameon=True, bbox_to_anchor=(0.5, 1.01))
    axes[-1].set_xlabel("Label Noise Standard Deviation")
    fig.suptitle(f"{dataset_name} | E: Robustness Under Label Noise ({title_suffix})", y=1.06)
    fig.tight_layout()
    fig.savefig(out_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return stats_payload


def run_dataset(
    *,
    dataset_name: str,
    data_path: Path,
    target_col: str,
    output_dir: Path,
    folds: int,
    repeats: int,
    stratify_bins: int,
    seed: int,
    noise_sigmas: Sequence[float],
    top_fraction: float,
    pfn_estimators: int,
    pfn_device: str,
    pfn_topk: int,
    lion_epochs: int,
    lion_gpu: int,
    lion_conda_env: str,
    lion_worker_script: Path,
    strict_training_aligned: bool,
) -> Dict[str, object]:
    df = load_lipid_dataframe(data_path, target_col)
    X, y, _, _ = prepare_xy(df, target_col)
    if "product" not in df.columns:
        raise ValueError(f"'product' column is required for LiON baseline in {data_path}")
    smiles = df["product"].astype(str).to_numpy()

    if strict_training_aligned and dataset_name.upper() == "AA":
        # Match AA training script behavior: plain KFold (no stratification).
        effective_stratify_bins = 0
        split_policy = "aa_kfold_only"
    elif strict_training_aligned and dataset_name.upper() == "MAN":
        # Match MAN training script behavior: stratified when enough quantile bins.
        effective_stratify_bins = stratify_bins
        split_policy = "man_stratified_if_possible"
    else:
        effective_stratify_bins = stratify_bins
        split_policy = "shared_auto_stratify"

    splits = build_repeated_splits(
        X,
        y,
        folds=folds,
        repeats=repeats,
        seed=seed,
        stratify_bins=effective_stratify_bins,
    )

    # Baseline training script scales descriptors globally before CV.
    # Keep this only for strict alignment mode.
    if strict_training_aligned:
        baseline_scaler = StandardScaler()
        X_for_baseline = baseline_scaler.fit_transform(X)
    else:
        X_for_baseline = X

    rows: List[Dict[str, object]] = []
    for split in splits:
        repeat = int(split["repeat"])
        fold = int(split["fold"])
        split_id = str(split["split_id"])
        train_idx = split["train_idx"]
        test_idx = split["test_idx"]
        X_train_pfn, y_train = X[train_idx], y[train_idx]
        X_test_pfn, y_test = X[test_idx], y[test_idx]

        for m_idx, method in enumerate(METHOD_ORDER):
            for sigma in noise_sigmas:
                rng_seed = (
                    seed * 1000003
                    + repeat * 10007
                    + fold * 379
                    + m_idx * 1009
                    + int(round(sigma * 1000.0))
                )
                rng = np.random.default_rng(rng_seed)
                y_train_use = y_train.copy()
                if sigma > 0:
                    y_train_use = y_train_use + rng.normal(0.0, sigma, size=len(y_train_use))

                if method == "PFN":
                    X_train_use = X_train_pfn
                    X_test_use = X_test_pfn
                else:
                    X_train_use = X_for_baseline[train_idx]
                    X_test_use = X_for_baseline[test_idx]

                y_pred = fit_predict_method(
                    method,
                    X_train=X_train_use,
                    y_train=y_train_use,
                    X_test=X_test_use,
                    smiles_train=smiles[train_idx],
                    smiles_test=smiles[test_idx],
                    lion_cache_dir=(
                        output_dir
                        / "_lion_cache"
                        / dataset_name
                        / f"repeat_{repeat:02d}"
                        / f"fold_{fold:02d}"
                        / f"sigma_{sigma:g}"
                        / f"seed_{seed + repeat * 97 + fold * 13 + m_idx}"
                    ),
                    lion_epochs=lion_epochs,
                    lion_gpu=lion_gpu,
                    lion_conda_env=lion_conda_env,
                    lion_worker_script=lion_worker_script,
                    pfn_estimators=pfn_estimators,
                    pfn_device=pfn_device,
                    pfn_topk=pfn_topk,
                    seed=seed + repeat * 97 + fold * 13 + m_idx,
                )

                rows.append(
                    {
                        "dataset": dataset_name,
                        "method": method,
                        "repeat": repeat,
                        "fold": fold,
                        "split_id": split_id,
                        "sigma": float(sigma),
                        "n_test": int(len(y_test)),
                        "pearson_full": _safe_pearson(y_test, y_pred),
                        "pearson_top25": pearson_top_fraction(y_test, y_pred, top_fraction),
                        "r2_full": _safe_r2(y_test, y_pred),
                        "r2_top25": r2_top_fraction(y_test, y_pred, top_fraction),
                    }
                )

    fold_df = pd.DataFrame(rows)
    repeat_df = (
        fold_df.groupby(["dataset", "method", "sigma", "repeat"], as_index=False)
        .agg(
            pearson_full=("pearson_full", "mean"),
            pearson_top25=("pearson_top25", "mean"),
            r2_full=("r2_full", "mean"),
            r2_top25=("r2_top25", "mean"),
        )
        .sort_values(["dataset", "sigma", "method", "repeat"])
    )

    summary_df = (
        repeat_df.groupby(["dataset", "method", "sigma"], as_index=False)
        .agg(
            n_repeats=("repeat", "nunique"),
            pearson_full_mean=("pearson_full", "mean"),
            pearson_full_std=("pearson_full", "std"),
            pearson_top25_mean=("pearson_top25", "mean"),
            pearson_top25_std=("pearson_top25", "std"),
            r2_full_mean=("r2_full", "mean"),
            r2_full_std=("r2_full", "std"),
            r2_top25_mean=("r2_top25", "mean"),
            r2_top25_std=("r2_top25", "std"),
        )
        .sort_values(["dataset", "sigma", "method"])
    )

    dataset_dir = output_dir / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    fold_df.to_csv(dataset_dir / "cv_fold_metrics.csv", index=False)
    repeat_df.to_csv(dataset_dir / "cv_repeat_metrics.csv", index=False)
    summary_df.to_csv(dataset_dir / "cv_summary_metrics.csv", index=False)

    # Training-like view: clean CV metrics without label-noise perturbation.
    fold_sigma0_df = fold_df[fold_df["sigma"] == 0.0].copy()
    repeat_sigma0_df = repeat_df[repeat_df["sigma"] == 0.0].copy()
    summary_sigma0_df = summary_df[summary_df["sigma"] == 0.0].copy()
    fold_sigma0_df.to_csv(dataset_dir / "cv_fold_metrics_sigma0.csv", index=False)
    repeat_sigma0_df.to_csv(dataset_dir / "cv_repeat_metrics_sigma0.csv", index=False)
    summary_sigma0_df.to_csv(dataset_dir / "cv_summary_metrics_sigma0.csv", index=False)

    d_stats_pearson = plot_panel_d(
        dataset_name,
        repeat_df,
        dataset_dir / "panel_D_performance.png",
        metric_specs=PEARSON_METRICS,
        metric_family="pearson",
        title_suffix="Pearson | Repeated 5-fold CV",
    )
    d_stats_r2 = plot_panel_d(
        dataset_name,
        repeat_df,
        dataset_dir / "panel_D_performance_r2.png",
        metric_specs=R2_METRICS,
        metric_family="r2",
        title_suffix="R2 | Repeated 5-fold CV",
    )
    high_noise_threshold = 4.0 if any(s >= 4.0 for s in noise_sigmas) else float(np.median(noise_sigmas))
    e_stats_pearson = plot_panel_e(
        dataset_name,
        repeat_df,
        dataset_dir / "panel_E_robustness.png",
        high_noise_threshold=high_noise_threshold,
        metric_specs=PEARSON_METRICS,
        metric_family="pearson",
        title_suffix="Pearson",
    )
    e_stats_r2 = plot_panel_e(
        dataset_name,
        repeat_df,
        dataset_dir / "panel_E_robustness_r2.png",
        high_noise_threshold=high_noise_threshold,
        metric_specs=R2_METRICS,
        metric_family="r2",
        title_suffix="R2",
    )

    payload = {
        "dataset": dataset_name,
        "data_path": str(data_path),
        "target_col": target_col,
        "n_rows": int(len(y)),
        "settings": {
            "folds": folds,
            "repeats": repeats,
            "stratify_bins": stratify_bins,
            "effective_stratify_bins": effective_stratify_bins,
            "split_policy": split_policy,
            "seed": seed,
            "noise_sigmas": [float(x) for x in noise_sigmas],
            "top_fraction": top_fraction,
            "methods": METHOD_ORDER,
            "pfn_estimators": pfn_estimators,
            "pfn_device": pfn_device,
            "pfn_topk": pfn_topk,
            "strict_training_aligned": strict_training_aligned,
            "lion_epochs": lion_epochs,
            "lion_gpu": lion_gpu,
            "lion_conda_env": lion_conda_env,
            "lion_worker_script": str(lion_worker_script),
        },
        "panel_d_stats": {
            "pearson": d_stats_pearson,
            "r2": d_stats_r2,
        },
        "panel_e_stats": {
            "pearson": e_stats_pearson,
            "r2": e_stats_r2,
        },
    }
    (dataset_dir / "stats_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PFN + baseline repeated-CV benchmark (D/E style plots)")
    parser.add_argument("--aa-data", type=Path, default=Path("../../data/AA_lib_R3_log10.csv"))
    parser.add_argument("--aa-target", type=str, default="Mean_Log10")
    parser.add_argument("--man-data", type=Path, default=Path("../../data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--man-target", type=str, default="log10")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs_benchmark_de"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stratify-bins", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--noise-sigmas",
        type=float,
        nargs="+",
        default=[0.0, 2.0, 4.0, 6.0, 8.0],
    )
    parser.add_argument("--top-fraction", type=float, default=0.25)
    parser.add_argument("--pfn-estimators", type=int, default=48)
    parser.add_argument("--pfn-device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--pfn-topk", type=int, default=0)
    parser.add_argument("--lion-epochs", type=int, default=40)
    parser.add_argument("--lion-gpu", type=int, default=0, help="Set -1 to force CPU for LiON.")
    parser.add_argument("--lion-conda-env", type=str, default="lipid_chemprop")
    parser.add_argument(
        "--lion-worker-script",
        type=Path,
        default=Path(__file__).resolve().with_name("lion_chemprop_worker.py"),
    )
    parser.add_argument(
        "--strict-training-aligned",
        action="store_true",
        help="Match training pipeline split/preprocess conventions (AA KFold; MAN stratified-if-possible; baseline global scaling).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    aa_path = (script_dir / args.aa_data).resolve()
    man_path = (script_dir / args.man_data).resolve()
    out_dir = (script_dir / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_plot_style()

    aa_payload = run_dataset(
        dataset_name="AA",
        data_path=aa_path,
        target_col=args.aa_target,
        output_dir=out_dir,
        folds=args.folds,
        repeats=args.repeats,
        stratify_bins=args.stratify_bins,
        seed=args.seed,
        noise_sigmas=args.noise_sigmas,
        top_fraction=args.top_fraction,
        pfn_estimators=args.pfn_estimators,
        pfn_device=args.pfn_device,
        pfn_topk=args.pfn_topk,
        lion_epochs=args.lion_epochs,
        lion_gpu=args.lion_gpu,
        lion_conda_env=args.lion_conda_env,
        lion_worker_script=args.lion_worker_script,
        strict_training_aligned=args.strict_training_aligned,
    )

    man_payload = run_dataset(
        dataset_name="MAN",
        data_path=man_path,
        target_col=args.man_target,
        output_dir=out_dir,
        folds=args.folds,
        repeats=args.repeats,
        stratify_bins=args.stratify_bins,
        seed=args.seed + 17,
        noise_sigmas=args.noise_sigmas,
        top_fraction=args.top_fraction,
        pfn_estimators=args.pfn_estimators,
        pfn_device=args.pfn_device,
        pfn_topk=args.pfn_topk,
        lion_epochs=args.lion_epochs,
        lion_gpu=args.lion_gpu,
        lion_conda_env=args.lion_conda_env,
        lion_worker_script=args.lion_worker_script,
        strict_training_aligned=args.strict_training_aligned,
    )

    combined = {
        "settings": {
            "folds": args.folds,
            "repeats": args.repeats,
            "stratify_bins": args.stratify_bins,
            "seed": args.seed,
            "noise_sigmas": [float(x) for x in args.noise_sigmas],
            "top_fraction": args.top_fraction,
            "pfn_estimators": args.pfn_estimators,
            "pfn_device": args.pfn_device,
            "pfn_topk": args.pfn_topk,
            "lion_epochs": args.lion_epochs,
            "lion_gpu": args.lion_gpu,
            "lion_conda_env": args.lion_conda_env,
            "lion_worker_script": str(args.lion_worker_script),
            "strict_training_aligned": args.strict_training_aligned,
            "methods": METHOD_ORDER,
        },
        "datasets": [aa_payload, man_payload],
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")

    print(f"Benchmark outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
