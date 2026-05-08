#!/usr/bin/env python3
"""Run MAN transfer experiments: AA->MAN zero-shot and few-shot PFN adaptation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.model_selection import KFold, StratifiedKFold

from common import (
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


def _json_safe(value):
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def calibrate_offset(y_true_support: np.ndarray, y_pred_support: np.ndarray) -> Dict[str, float]:
    b = float(np.mean(y_true_support - y_pred_support))
    return {"slope": 1.0, "offset": b}


def calibrate_linear(y_true_support: np.ndarray, y_pred_support: np.ndarray) -> Dict[str, float]:
    if len(y_true_support) < 2 or np.std(y_pred_support) < 1e-12:
        return calibrate_offset(y_true_support, y_pred_support)
    slope, offset = np.polyfit(y_pred_support, y_true_support, 1)
    return {"slope": float(slope), "offset": float(offset)}


def apply_calibration(y_pred: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    return params["slope"] * y_pred + params["offset"]


def sample_support_indices(
    y: np.ndarray,
    support_size: int,
    rng: np.random.Generator,
    stratify_bins: int,
) -> np.ndarray:
    n = len(y)
    if support_size >= n:
        return np.arange(n, dtype=int)
    if support_size <= 0:
        return np.array([], dtype=int)

    if stratify_bins <= 1:
        return np.sort(rng.choice(n, size=support_size, replace=False))

    labels = pd.qcut(y, q=min(stratify_bins, n), labels=False, duplicates="drop")
    labels = np.asarray(labels)
    unique_bins = np.unique(labels)
    if len(unique_bins) < 2 or support_size < len(unique_bins):
        return np.sort(rng.choice(n, size=support_size, replace=False))

    chosen: List[int] = []
    bin_indices = {b: np.where(labels == b)[0] for b in unique_bins}
    for b in unique_bins:
        idx = bin_indices[b]
        if len(idx) == 0:
            continue
        chosen.append(int(rng.choice(idx)))

    remaining = support_size - len(chosen)
    if remaining > 0:
        leftovers = np.setdiff1d(np.arange(n), np.array(chosen, dtype=int), assume_unique=False)
        extra = rng.choice(leftovers, size=remaining, replace=False)
        chosen.extend([int(i) for i in extra])
    return np.sort(np.array(chosen[:support_size], dtype=int))


def build_stratify_labels(y: np.ndarray, bins: int, folds: int) -> np.ndarray | None:
    if bins <= 1:
        return None
    labels = pd.qcut(y, q=min(bins, len(y)), labels=False, duplicates="drop")
    n_bins = int(pd.Series(labels).nunique(dropna=True))
    if n_bins < folds:
        return None
    return pd.Series(labels).to_numpy()


def build_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    *,
    folds: int,
    stratify_bins: int,
    seed: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    strat_labels = build_stratify_labels(y, stratify_bins, folds)
    if strat_labels is not None:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X, strat_labels)
        split_method = "stratified_kfold"
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(X)
        split_method = "kfold"
    return [(train_idx, val_idx) for train_idx, val_idx in split_iter], split_method


def fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_support: np.ndarray,
    X_test: np.ndarray,
    *,
    estimators: int,
    device: str,
    seed: int,
    topk: int,
) -> Tuple[np.ndarray, np.ndarray]:
    pipeline = fit_tabpfn_pipeline(
        X_train,
        y_train,
        estimators=estimators,
        device=device,
        random_state=seed,
        topk=topk,
    )
    y_pred_support = predict_with_pipeline(pipeline, X_support)
    y_pred_test = predict_with_pipeline(pipeline, X_test)
    return y_pred_support, y_pred_test


def evaluate_man_cv(
    X_man: np.ndarray,
    y_man: np.ndarray,
    *,
    folds: int,
    stratify_bins: int,
    estimators: int,
    device: str,
    seed: int,
    topk: int,
) -> Dict[str, float]:
    cv_splits, split_method = build_cv_splits(
        X_man,
        y_man,
        folds=folds,
        stratify_bins=stratify_bins,
        seed=seed,
    )
    rows = []
    for fold, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        y_pred_support, y_pred_val = fit_predict(
            X_train=X_man[train_idx],
            y_train=y_man[train_idx],
            X_support=X_man[train_idx],
            X_test=X_man[val_idx],
            estimators=estimators,
            device=device,
            seed=seed + fold,
            topk=topk,
        )
        _ = y_pred_support
        metrics = evaluate_metrics(y_man[val_idx], y_pred_val)
        rows.append(metrics)
    cv_df = pd.DataFrame(rows)
    mean_metrics = {f"{k}_mean": float(cv_df[k].mean()) for k in cv_df.columns}
    std_metrics = {f"{k}_std": float(cv_df[k].std(ddof=0)) for k in cv_df.columns}
    return {
        **mean_metrics,
        **std_metrics,
        "split_method": split_method,
        "folds": int(folds),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AA->MAN PFN transfer experiment.")
    parser.add_argument("--aa-data", type=Path, default=Path("../../data/AA_lib_R3_log10.csv"))
    parser.add_argument("--aa-target", type=str, default="Mean_Log10")
    parser.add_argument("--man-data", type=Path, default=Path("../../data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--man-target", type=str, default="log10")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--support-sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--stratify-bins", type=int, default=10)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--man-cv-folds", type=int, default=0)
    parser.add_argument("--estimators", type=int, default=48)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    out_dir = (script_dir / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    aa_path = (script_dir / args.aa_data).resolve()
    man_path = (script_dir / args.man_data).resolve()

    aa_df = load_lipid_dataframe(aa_path, args.aa_target)
    man_df = load_lipid_dataframe(man_path, args.man_target)

    X_aa, y_aa, aa_valid, _ = prepare_xy(aa_df, args.aa_target)
    X_man, y_man, man_valid, _ = prepare_xy(man_df, args.man_target)
    _ = aa_valid, man_valid

    cv_folds = args.man_cv_folds if args.man_cv_folds and args.man_cv_folds > 1 else args.folds
    if cv_folds < 2:
        raise ValueError("folds must be >= 2")

    man_cv_splits, transfer_split_method = build_cv_splits(
        X_man,
        y_man,
        folds=cv_folds,
        stratify_bins=args.stratify_bins,
        seed=args.seed + 123,
    )

    rows: List[Dict[str, object]] = []
    pred_rows: List[Dict[str, object]] = []

    # Zero-shot transfer: train on AA only, evaluate on all MAN.
    y_pred_aa_train, y_pred_man_zero = fit_predict(
        X_train=X_aa,
        y_train=y_aa,
        X_support=X_aa,
        X_test=X_man,
        estimators=args.estimators,
        device=args.device,
        seed=args.seed,
        topk=args.topk,
    )
    _ = y_pred_aa_train
    zero_metrics = evaluate_metrics(y_man, y_pred_man_zero)
    rows.append(
        {
            "support_size": 0,
            "repeat": 0,
            "fold": 0,
            "method": "raw",
            "n_test": int(len(y_man)),
            "slope": 1.0,
            "offset": 0.0,
            **zero_metrics,
        }
    )
    for idx, (yt, yp) in enumerate(zip(y_man, y_pred_man_zero)):
        pred_rows.append(
            {
                "support_size": 0,
                "repeat": 0,
                "fold": 0,
                "method": "raw",
                "man_row": int(idx),
                "y_true": float(yt),
                "y_pred": float(yp),
            }
        )

    # Few-shot adaptation on MAN support set.
    support_sizes = sorted(set(int(s) for s in args.support_sizes if s > 0))
    for support_size in support_sizes:
        for fold, (train_pool_idx, test_idx) in enumerate(man_cv_splits, start=1):
            if support_size > len(train_pool_idx):
                continue
            for rep in range(args.repeats):
                rng = np.random.default_rng(args.seed + 1000 * (support_size + 1) + 97 * fold + rep)
                support_local_idx = sample_support_indices(
                    y_man[train_pool_idx],
                    support_size=support_size,
                    rng=rng,
                    stratify_bins=args.stratify_bins,
                )
                support_idx = train_pool_idx[support_local_idx]

                X_support = X_man[support_idx]
                y_support = y_man[support_idx]
                X_test = X_man[test_idx]
                y_test = y_man[test_idx]

                X_train = np.concatenate([X_aa, X_support], axis=0)
                y_train = np.concatenate([y_aa, y_support], axis=0)

                y_pred_support_raw, y_pred_test_raw = fit_predict(
                    X_train=X_train,
                    y_train=y_train,
                    X_support=X_support,
                    X_test=X_test,
                    estimators=args.estimators,
                    device=args.device,
                    seed=args.seed + rep + support_size * 31 + fold * 13,
                    topk=args.topk,
                )

                methods = {
                    "raw": {"slope": 1.0, "offset": 0.0},
                    "global_offset": calibrate_offset(y_support, y_pred_support_raw),
                    "global_linear": calibrate_linear(y_support, y_pred_support_raw),
                }

                for method, params in methods.items():
                    y_pred_test = apply_calibration(y_pred_test_raw, params)
                    m = evaluate_metrics(y_test, y_pred_test)
                    rows.append(
                        {
                            "support_size": int(support_size),
                            "repeat": int(rep),
                            "fold": int(fold),
                            "method": method,
                            "n_test": int(len(y_test)),
                            "slope": float(params["slope"]),
                            "offset": float(params["offset"]),
                            **m,
                        }
                    )
                    for local_i, (yt, yp) in enumerate(zip(y_test, y_pred_test)):
                        pred_rows.append(
                            {
                                "support_size": int(support_size),
                                "repeat": int(rep),
                                "fold": int(fold),
                                "method": method,
                                "man_row": int(test_idx[local_i]),
                                "y_true": float(yt),
                                "y_pred": float(yp),
                            }
                        )

    detail_df = pd.DataFrame(rows)
    pred_df = pd.DataFrame(pred_rows)
    detail_df.to_csv(out_dir / "transfer_detail_metrics.csv", index=False)
    pred_df.to_csv(out_dir / "transfer_test_predictions.csv", index=False)

    agg = (
        detail_df.groupby(["support_size", "method"], as_index=False)
        .agg(
            repeats=("r2", "size"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            spearman_mean=("spearman", "mean"),
            spearman_std=("spearman", "std"),
            pairwise_mean=("pairwise_ordering_accuracy_pct", "mean"),
            pairwise_std=("pairwise_ordering_accuracy_pct", "std"),
        )
        .sort_values(["support_size", "method"])
    )
    agg.to_csv(out_dir / "transfer_aggregate_metrics.csv", index=False)

    man_cv = evaluate_man_cv(
        X_man,
        y_man,
        folds=cv_folds,
        stratify_bins=args.stratify_bins,
        estimators=args.estimators,
        device=args.device,
        seed=args.seed + 999,
        topk=args.topk,
    )

    payload = {
        "settings": {
            "support_sizes": support_sizes,
            "repeats": args.repeats,
            "stratify_bins": args.stratify_bins,
            "folds": args.folds,
            "man_cv_folds_arg": args.man_cv_folds,
            "resolved_cv_folds": cv_folds,
            "man_cv_folds": cv_folds,
            "split_method": transfer_split_method,
            "estimators": args.estimators,
            "device": args.device,
            "seed": args.seed,
            "topk": args.topk,
        },
        "zero_shot_metrics": zero_metrics,
        "man_cv_reference": man_cv,
        "aggregate_rows": agg.to_dict(orient="records"),
    }
    payload = _json_safe(payload)
    (out_dir / "transfer_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    apply_plot_style()
    metric_plots = [
        ("r2", "R2"),
        ("mae", "MAE"),
        ("rmse", "RMSE"),
        ("spearman", "Spearman"),
        ("pairwise_ordering_accuracy_pct", "Pairwise Ordering Accuracy (%)"),
    ]
    plot_df = detail_df.copy()

    for metric_col, label in metric_plots:
        plt.figure(figsize=(9, 6))
        sns.lineplot(
            data=plot_df,
            x="support_size",
            y=metric_col,
            hue="method",
            style="method",
            marker="o",
            linewidth=2.4,
            markersize=9,
            errorbar="sd",
        )
        if metric_col in zero_metrics:
            plt.axhline(
                y=zero_metrics[metric_col],
                color="black",
                linestyle="--",
                linewidth=1.2,
                label="Zero-shot (k=0)",
            )
        cv_key = f"{metric_col}_mean"
        if cv_key in man_cv:
            plt.axhline(
                y=man_cv[cv_key],
                color="gray",
                linestyle=":",
                linewidth=1.4,
                label="MAN CV reference",
            )
        plt.title(f"AA->MAN Transfer: {label} vs MAN Support Size")
        plt.xlabel("MAN support size (k)")
        plt.ylabel(label)
        plt.xticks(sorted(plot_df["support_size"].unique()))
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(out_dir / f"transfer_curve_{metric_col}.png", dpi=220)
        plt.close()

    print(f"Transfer outputs written to: {out_dir}")


if __name__ == "__main__":
    main()
