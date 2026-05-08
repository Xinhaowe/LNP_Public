#!/usr/bin/env python3
"""Run PFN perturbation experiments for AA and MAN datasets."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold

from common import (
    COMPONENT_COLUMNS,
    evaluate_metrics,
    fit_tabpfn_pipeline,
    load_lipid_dataframe,
    predict_with_pipeline,
    prepare_xy,
)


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


def _safe_corr(x: pd.Series, y: pd.Series, method: str) -> float:
    if len(x) < 2:
        return float("nan")
    val = pd.DataFrame({"x": x, "y": y}).corr(method=method).iloc[0, 1]
    return float(val)


def build_stratify_labels(y: np.ndarray, bins: int, folds: int) -> np.ndarray | None:
    if bins <= 1:
        return None
    labels = pd.qcut(y, q=min(bins, len(y)), labels=False, duplicates="drop")
    n_bins = int(pd.Series(labels).nunique(dropna=True))
    if n_bins < folds:
        return None
    return pd.Series(labels).to_numpy()


def build_perturbation_pairs(
    df_pred: pd.DataFrame,
    *,
    factor_cols: List[str],
    target_col: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for factor in factor_cols:
        context_cols = [c for c in factor_cols if c != factor]
        if "ligand_group" in df_pred.columns and "ligand_group" not in context_cols:
            context_cols = ["ligand_group"] + context_cols

        grouped = df_pred.groupby(context_cols, dropna=False, sort=False)
        for context_vals, group in grouped:
            if group[factor].nunique(dropna=False) < 2:
                continue

            idxs = group.index.tolist()
            for i, j in combinations(idxs, 2):
                left = df_pred.loc[i]
                right = df_pred.loc[j]
                obs_delta = float(right[target_col] - left[target_col])
                pred_delta = float(right["y_pred"] - left["y_pred"])

                rows.append(
                    {
                        "factor": factor,
                        "context": str(context_vals),
                        "row_i": int(i),
                        "row_j": int(j),
                        "level_i": str(left[factor]),
                        "level_j": str(right[factor]),
                        "obs_i": float(left[target_col]),
                        "obs_j": float(right[target_col]),
                        "pred_i": float(left["y_pred"]),
                        "pred_j": float(right["y_pred"]),
                        "obs_delta": obs_delta,
                        "pred_delta": pred_delta,
                        "abs_obs_delta": abs(obs_delta),
                        "abs_pred_delta": abs(pred_delta),
                        "delta_sign_agree": int(np.sign(obs_delta) == np.sign(pred_delta)),
                    }
                )

    return pd.DataFrame(rows)


def summarize_perturbation_pairs(pairs_df: pd.DataFrame) -> pd.DataFrame:
    if pairs_df.empty:
        return pd.DataFrame(
            columns=[
                "factor",
                "n_pairs",
                "mean_abs_obs_delta",
                "mean_abs_pred_delta",
                "delta_pearson",
                "delta_spearman",
                "sign_agreement_pct",
            ]
        )

    rows = []
    for factor, g in pairs_df.groupby("factor", sort=True):
        rows.append(
            {
                "factor": factor,
                "n_pairs": int(len(g)),
                "mean_abs_obs_delta": float(g["abs_obs_delta"].mean()),
                "mean_abs_pred_delta": float(g["abs_pred_delta"].mean()),
                "delta_pearson": _safe_corr(g["obs_delta"], g["pred_delta"], "pearson"),
                "delta_spearman": _safe_corr(g["obs_delta"], g["pred_delta"], "spearman"),
                "sign_agreement_pct": float(g["delta_sign_agree"].mean() * 100.0),
            }
        )
    return pd.DataFrame(rows)


def summarize_factor_levels(df_pred: pd.DataFrame, factor_cols: List[str], target_col: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for factor in factor_cols:
        g = (
            df_pred.groupby(factor, dropna=False)
            .agg(
                n=("y_pred", "size"),
                observed_mean=(target_col, "mean"),
                predicted_mean=("y_pred", "mean"),
            )
            .reset_index()
            .rename(columns={factor: "level"})
        )
        g["factor"] = factor
        if len(g) >= 2:
            corr = pd.DataFrame(
                {"o": g["observed_mean"], "p": g["predicted_mean"]}
            ).corr(method="spearman").iloc[0, 1]
            g["level_mean_spearman"] = float(corr)
        else:
            g["level_mean_spearman"] = np.nan
        rows.append(g)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def plot_dataset_outputs(dataset_dir: Path, dataset_name: str, pairs_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    apply_plot_style()

    if not pairs_df.empty:
        long_abs = pairs_df.melt(
            id_vars=["factor"],
            value_vars=["abs_obs_delta", "abs_pred_delta"],
            var_name="delta_type",
            value_name="abs_delta",
        )
        long_abs["delta_type"] = long_abs["delta_type"].map(
            {"abs_obs_delta": "Observed", "abs_pred_delta": "Predicted"}
        )
        plt.figure(figsize=(10, 6))
        sns.boxplot(
            data=long_abs,
            x="factor",
            y="abs_delta",
            hue="delta_type",
            dodge=True,
            width=0.7,
            gap=0.14,
            linewidth=1.1,
        )
        plt.title(f"{dataset_name}: Absolute Delta Distribution by Perturbation Factor")
        plt.xlabel("Perturbation Factor")
        plt.ylabel("Absolute Delta")
        plt.xticks(rotation=12, ha="right")
        plt.tight_layout()
        plt.savefig(dataset_dir / "abs_delta_by_factor.png", dpi=220)
        plt.close()

        g = sns.relplot(
            data=pairs_df,
            x="obs_delta",
            y="pred_delta",
            col="factor",
            kind="scatter",
            height=4.3,
            aspect=1.05,
            alpha=0.5,
            s=32,
        )
        for ax in g.axes.flat:
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            lo = min(x0, y0)
            hi = max(x1, y1)
            ax.plot([lo, hi], [lo, hi], "--", color="black", linewidth=1.1)
            ax.tick_params(axis="x", labelrotation=15)
        g.fig.suptitle(f"{dataset_name}: Perturbation Delta Agreement (Observed vs Predicted)", y=1.03)
        g.savefig(dataset_dir / "delta_scatter_by_factor.png", dpi=220, bbox_inches="tight")
        plt.close(g.fig)

    if not summary_df.empty:
        # Separate panels prevent bar overlap and keep metric scales readable.
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
        sns.barplot(
            data=summary_df,
            x="factor",
            y="delta_spearman",
            hue="factor",
            dodge=False,
            legend=False,
            ax=axes[0],
            width=0.55,
            linewidth=1.1,
        )
        axes[0].set_title(f"{dataset_name}: Delta Spearman")
        axes[0].set_xlabel("Perturbation Factor")
        axes[0].set_ylabel("Spearman")
        axes[0].set_ylim(0.0, 1.02)
        axes[0].tick_params(axis="x", rotation=15)

        sns.barplot(
            data=summary_df,
            x="factor",
            y="sign_agreement_pct",
            hue="factor",
            dodge=False,
            legend=False,
            ax=axes[1],
            width=0.55,
            linewidth=1.1,
        )
        axes[1].set_title(f"{dataset_name}: Sign Agreement")
        axes[1].set_xlabel("Perturbation Factor")
        axes[1].set_ylabel("Agreement (%)")
        axes[1].set_ylim(0.0, 100.0)
        axes[1].tick_params(axis="x", rotation=15)

        fig.suptitle(f"{dataset_name}: Perturbation Agreement Summary", y=1.03)
        fig.tight_layout()
        plt.savefig(dataset_dir / "perturbation_summary_bars.png", dpi=220)
        plt.close(fig)


def run_single_dataset(
    *,
    name: str,
    data_path: Path,
    target_col: str,
    out_root: Path,
    estimators: int,
    device: str,
    seed: int,
    topk: int,
    folds: int,
    stratify_bins: int,
) -> Dict[str, object]:
    df = load_lipid_dataframe(data_path, target_col)
    X, y, df_valid, _ = prepare_xy(df, target_col)
    target_col = target_col.lower()

    if folds < 2:
        raise ValueError("folds must be >= 2")

    stratify_labels = build_stratify_labels(y, stratify_bins, folds)
    if stratify_labels is not None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, stratify_labels)
        split_method = "stratified_kfold"
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X)
        split_method = "kfold"

    y_pred_oof = np.full(y.shape, np.nan, dtype=np.float64)
    fold_rows: List[Dict[str, object]] = []
    oof_fold = np.full(y.shape, -1, dtype=int)
    for fold, (train_idx, val_idx) in enumerate(split_iter, start=1):
        pipeline = fit_tabpfn_pipeline(
            X[train_idx],
            y[train_idx],
            estimators=estimators,
            device=device,
            random_state=seed + fold,
            topk=topk,
        )
        val_pred = predict_with_pipeline(pipeline, X[val_idx])
        y_pred_oof[val_idx] = val_pred
        oof_fold[val_idx] = fold
        fold_rows.append({"fold": fold, **evaluate_metrics(y[val_idx], val_pred)})

    if np.isnan(y_pred_oof).any():
        raise RuntimeError("OOF prediction contains NaN. Check CV split coverage.")
    oof_metrics = evaluate_metrics(y, y_pred_oof)

    pipeline_full = fit_tabpfn_pipeline(
        X,
        y,
        estimators=estimators,
        device=device,
        random_state=seed,
        topk=topk,
    )
    y_pred_full = predict_with_pipeline(pipeline_full, X)
    fit_metrics = evaluate_metrics(y, y_pred_full)

    dataset_dir = out_root / name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    df_pred = df_valid.copy()
    df_pred["y_true"] = y
    df_pred["y_pred"] = y_pred_oof
    df_pred["y_pred_oof"] = y_pred_oof
    df_pred["y_pred_full"] = y_pred_full
    df_pred["cv_fold"] = oof_fold
    df_pred["abs_error"] = np.abs(df_pred["y_pred"] - df_pred["y_true"])
    df_pred.to_csv(dataset_dir / "predictions_cv_oof.csv", index=False)

    pred_full_df = df_valid.copy()
    pred_full_df["y_true"] = y
    pred_full_df["y_pred"] = y_pred_full
    pred_full_df["abs_error"] = np.abs(pred_full_df["y_pred"] - pred_full_df["y_true"])
    pred_full_df.to_csv(dataset_dir / "predictions_full_fit.csv", index=False)

    factor_cols = [c for c in ["head_group", "tail_1", "tail_2"] if c in df_pred.columns]
    pairs_df = build_perturbation_pairs(df_pred, factor_cols=factor_cols, target_col=target_col)
    pairs_df.to_csv(dataset_dir / "perturbation_pairs.csv", index=False)

    summary_df = summarize_perturbation_pairs(pairs_df)
    summary_df.to_csv(dataset_dir / "perturbation_summary_by_factor.csv", index=False)

    level_df = summarize_factor_levels(df_pred, factor_cols=factor_cols, target_col=target_col)
    level_df.to_csv(dataset_dir / "factor_level_effects.csv", index=False)

    plot_dataset_outputs(dataset_dir, name, pairs_df, summary_df)

    payload = {
        "dataset": name,
        "data_path": str(data_path),
        "target_col": target_col,
        "n_rows": int(len(df_pred)),
        "cv_settings": {
            "folds": folds,
            "stratify_bins": stratify_bins,
            "split_method": split_method,
        },
        "cv_fold_metrics": fold_rows,
        "cv_oof_metrics": oof_metrics,
        "fit_metrics": fit_metrics,
        "n_perturbation_pairs": int(len(pairs_df)),
        "factor_summary": summary_df.to_dict(orient="records"),
    }
    (dataset_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PFN perturbation experiments for AA and MAN.")
    parser.add_argument("--aa-data", type=Path, default=Path("../../data/AA_lib_R3_log10.csv"))
    parser.add_argument("--aa-target", type=str, default="Mean_Log10")
    parser.add_argument("--man-data", type=Path, default=Path("../../data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--man-target", type=str, default="log10")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--estimators", type=int, default=48)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--stratify-bins", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    aa_path = (script_dir / args.aa_data).resolve()
    man_path = (script_dir / args.man_data).resolve()
    out_root = (script_dir / args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    aa_payload = run_single_dataset(
        name="AA",
        data_path=aa_path,
        target_col=args.aa_target,
        out_root=out_root,
        estimators=args.estimators,
        device=args.device,
        seed=args.seed,
        topk=args.topk,
        folds=args.folds,
        stratify_bins=args.stratify_bins,
    )
    man_payload = run_single_dataset(
        name="MAN",
        data_path=man_path,
        target_col=args.man_target,
        out_root=out_root,
        estimators=args.estimators,
        device=args.device,
        seed=args.seed + 17,
        topk=args.topk,
        folds=args.folds,
        stratify_bins=args.stratify_bins,
    )

    combined = {
        "settings": {
            "estimators": args.estimators,
            "device": args.device,
            "seed": args.seed,
            "topk": args.topk,
            "folds": args.folds,
            "stratify_bins": args.stratify_bins,
        },
        "datasets": [aa_payload, man_payload],
    }
    (out_root / "perturbation_experiment_summary.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )

    combined_factor_rows: List[Dict[str, object]] = []
    for payload in [aa_payload, man_payload]:
        for row in payload["factor_summary"]:
            merged = {"dataset": payload["dataset"], **row}
            combined_factor_rows.append(merged)
    pd.DataFrame(combined_factor_rows).to_csv(
        out_root / "perturbation_factor_summary_all.csv", index=False
    )

    print(f"Perturbation outputs written to: {out_root}")


if __name__ == "__main__":
    main()
