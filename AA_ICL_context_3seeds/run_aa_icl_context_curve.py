#!/usr/bin/env python3
"""AA TabPFN: context-size (ICL support size) vs metrics across seeds.

This script keeps the AA feature engineering aligned with the existing
`log_compare/train_log2.py` pipeline (same descriptor builder), then evaluates
how CV metrics change as training context size increases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from tabpfn.regressor import TabPFNRegressor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AA ICL context-size curve with TabPFN (seeds 48/49/50)")
    p.add_argument("--data", type=Path, default=Path("/home/haowei/Lipid/New_attempt/data/AA_lib_R3_log10.csv"))
    p.add_argument("--target", type=str, default="Mean_Log10")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[48, 49, 50])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--context-fracs", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8, 1.0])
    p.add_argument("--min-context", type=int, default=32)
    p.add_argument("--estimators", type=int, default=48)
    p.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--topk", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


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


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = float("nan") if ss_tot < 1e-12 else float(1.0 - ss_res / ss_tot)
    return {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "pearson": _safe_pearson(y_true, y_pred),
    }


def load_feature_builder():
    import importlib.util

    train_script = Path("/home/haowei/Lipid/New_attempt/log_compare/train_log2.py")
    spec = importlib.util.spec_from_file_location("aa_train_log2", train_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import training pipeline from {train_script}")
    import sys
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "compute_descriptor_matrix"):
        raise RuntimeError("compute_descriptor_matrix not found in train_log2.py")
    return mod.compute_descriptor_matrix


def fit_predict_fold(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_val_raw: np.ndarray,
    *,
    estimators: int,
    device: str,
    random_state: int,
    topk: int,
) -> np.ndarray:
    var_selector = VarianceThreshold(threshold=1e-6)
    X_train_var = var_selector.fit_transform(X_train_raw)
    X_val_var = var_selector.transform(X_val_raw)

    if topk > 0 and topk < X_train_var.shape[1]:
        skb = SelectKBest(f_regression, k=topk)
        X_train_sel = skb.fit_transform(X_train_var, y_train)
        X_val_sel = skb.transform(X_val_var)
    else:
        X_train_sel = X_train_var
        X_val_sel = X_val_var

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_sel)
    X_val = scaler.transform(X_val_sel)

    model = TabPFNRegressor(
        n_estimators=estimators,
        device=device,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    y_pred = np.asarray(model.predict(X_val), dtype=np.float64)
    return y_pred


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    apply_plot_style()

    df = pd.read_csv(args.data)
    df.columns = [c.strip().lower() for c in df.columns]
    target_col = args.target.lower()

    compute_descriptor_matrix = load_feature_builder()
    descriptor_df, valid_idx = compute_descriptor_matrix(df)
    if not valid_idx:
        raise RuntimeError("No valid rows after descriptor generation.")

    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    descriptor_df = descriptor_df.reset_index(drop=True)

    X = descriptor_df.to_numpy(dtype=np.float64)
    y = df_valid[target_col].to_numpy(dtype=np.float64)

    if args.smoke:
        X = X[:160]
        y = y[:160]

    rows: List[Dict[str, object]] = []

    for seed in args.seeds:
        kf = KFold(n_splits=args.folds, shuffle=True, random_state=seed)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), start=1):
            X_train_pool = X[train_idx]
            y_train_pool = y[train_idx]
            X_val = X[val_idx]
            y_val = y[val_idx]

            pool_n = len(train_idx)
            for frac in args.context_fracs:
                n_ctx = int(round(float(frac) * pool_n))
                n_ctx = max(args.min_context, n_ctx)
                n_ctx = min(pool_n, n_ctx)

                rng = np.random.default_rng(seed * 10000 + fold_idx * 97 + int(frac * 1000))
                local_sel = np.sort(rng.choice(pool_n, size=n_ctx, replace=False))

                X_train = X_train_pool[local_sel]
                y_train = y_train_pool[local_sel]

                y_pred = fit_predict_fold(
                    X_train,
                    y_train,
                    X_val,
                    estimators=args.estimators,
                    device=args.device,
                    random_state=seed + fold_idx + int(frac * 100),
                    topk=args.topk,
                )
                m = evaluate_metrics(y_val, y_pred)

                rows.append(
                    {
                        "seed": int(seed),
                        "fold": int(fold_idx),
                        "context_frac": float(frac),
                        "context_size": int(n_ctx),
                        "train_pool_size": int(pool_n),
                        "n_val": int(len(val_idx)),
                        **m,
                    }
                )
                print(
                    f"seed={seed} fold={fold_idx} frac={frac:.2f} n_ctx={n_ctx} "
                    f"r2={m['r2']:.4f} pearson={m['pearson']:.4f}"
                )

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(out / "aa_icl_context_metrics_by_fold.csv", index=False)

    seed_summary = (
        detail_df.groupby(["seed", "context_frac", "context_size"], as_index=False)
        .agg(
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            pearson_mean=("pearson", "mean"),
            pearson_std=("pearson", "std"),
            rmse_mean=("rmse", "mean"),
            mae_mean=("mae", "mean"),
        )
        .sort_values(["seed", "context_frac"])
    )
    seed_summary.to_csv(out / "aa_icl_context_metrics_by_seed.csv", index=False)

    overall = (
        detail_df.groupby(["context_frac", "context_size"], as_index=False)
        .agg(
            repeats=("r2", "size"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            pearson_mean=("pearson", "mean"),
            pearson_std=("pearson", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
        )
        .sort_values("context_frac")
    )
    overall.to_csv(out / "aa_icl_context_metrics_summary.csv", index=False)

    # Plot 1: key metrics vs context size
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), sharex=True)

    sns.lineplot(
        data=detail_df,
        x="context_size",
        y="pearson",
        estimator="mean",
        errorbar="sd",
        marker="o",
        linewidth=2.4,
        ax=axes[0],
        color="#2E86AB",
    )
    axes[0].set_title("AA: Pearson vs ICL Context Size")
    axes[0].set_xlabel("ICL context size (train samples per fold)")
    axes[0].set_ylabel("Pearson")

    sns.lineplot(
        data=detail_df,
        x="context_size",
        y="r2",
        estimator="mean",
        errorbar="sd",
        marker="o",
        linewidth=2.4,
        ax=axes[1],
        color="#F18F01",
    )
    axes[1].set_title("AA: R2 vs ICL Context Size")
    axes[1].set_xlabel("ICL context size (train samples per fold)")
    axes[1].set_ylabel("R2")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out / "aa_icl_context_curve_main.png", dpi=260)
    plt.close(fig)

    # Plot 2: per-seed trajectories
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.8, 5.2), sharex=True)
    sns.lineplot(
        data=seed_summary,
        x="context_size",
        y="pearson_mean",
        hue="seed",
        marker="o",
        linewidth=2.1,
        ax=axes2[0],
        palette="tab10",
    )
    axes2[0].set_title("AA: Pearson by Seed")
    axes2[0].set_xlabel("ICL context size")
    axes2[0].set_ylabel("Pearson")

    sns.lineplot(
        data=seed_summary,
        x="context_size",
        y="r2_mean",
        hue="seed",
        marker="o",
        linewidth=2.1,
        ax=axes2[1],
        palette="tab10",
        legend=False,
    )
    axes2[1].set_title("AA: R2 by Seed")
    axes2[1].set_xlabel("ICL context size")
    axes2[1].set_ylabel("R2")

    for ax in axes2:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig2.tight_layout()
    fig2.savefig(out / "aa_icl_context_curve_by_seed.png", dpi=260)
    plt.close(fig2)

    report = {
        "data": str(args.data.resolve()),
        "target": target_col,
        "seeds": [int(s) for s in args.seeds],
        "folds": int(args.folds),
        "context_fracs": [float(x) for x in args.context_fracs],
        "min_context": int(args.min_context),
        "estimators": int(args.estimators),
        "device": args.device,
        "topk": int(args.topk),
        "smoke": bool(args.smoke),
        "outputs": {
            "detail_csv": str((out / "aa_icl_context_metrics_by_fold.csv").resolve()),
            "seed_csv": str((out / "aa_icl_context_metrics_by_seed.csv").resolve()),
            "summary_csv": str((out / "aa_icl_context_metrics_summary.csv").resolve()),
            "plot_main": str((out / "aa_icl_context_curve_main.png").resolve()),
            "plot_seed": str((out / "aa_icl_context_curve_by_seed.png").resolve()),
        },
    }
    (out / "run_summary.json").write_text(json.dumps(report, indent=2))

    print("Done. Outputs at:", out)


if __name__ == "__main__":
    main()
