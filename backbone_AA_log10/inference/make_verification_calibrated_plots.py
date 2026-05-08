#!/usr/bin/env python3
"""Create calibrated comparison plots for matched verification/prediction results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _safe_name(value: str) -> str:
    keep = []
    for ch in str(value):
        if ch.isalnum() or ch in ("_", "-", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("_")[:120]


def _metrics(observed: pd.Series, predicted: pd.Series) -> dict[str, float]:
    err = predicted - observed
    mae = float(err.abs().mean())
    rmse = float(np.sqrt((err**2).mean()))
    bias = float(err.mean())
    pearson = float(pd.DataFrame({"o": observed, "p": predicted}).corr(method="pearson").iloc[0, 1])
    return {
        "pearson": pearson,
        "mae": mae,
        "rmse": rmse,
        "bias_pred_minus_obs": bias,
    }


def _scatter_panel(ax, observed: pd.Series, predicted: pd.Series, title: str, stats: dict[str, float]) -> None:
    ax.scatter(observed, predicted, s=42, alpha=0.85, color="#1f77b4", edgecolors="black", linewidths=0.35)
    vmin = float(min(observed.min(), predicted.min()))
    vmax = float(max(observed.max(), predicted.max()))
    pad = (vmax - vmin) * 0.05
    ax.plot([vmin - pad, vmax + pad], [vmin - pad, vmax + pad], "--", color="#444444", linewidth=1.0)

    slope, intercept = np.polyfit(observed, predicted, 1)
    xfit = np.array([vmin - pad, vmax + pad])
    yfit = slope * xfit + intercept
    ax.plot(xfit, yfit, "-", color="#d62728", linewidth=1.3)

    ax.set_title(title)
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    ax.text(
        0.02,
        0.98,
        f"r={stats['pearson']:.3f}\nMAE={stats['mae']:.3f}\nRMSE={stats['rmse']:.3f}\nBias={stats['bias_pred_minus_obs']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8},
    )


def _save_separate_group_plots(
    df: pd.DataFrame,
    predicted_col: str,
    mode_label: str,
    group_col: str,
    out_root: Path,
) -> None:
    if group_col not in df.columns:
        return

    out_dir = out_root / f"{_safe_name(mode_label).lower()}_by_{_safe_name(group_col).lower()}"
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_min = float(df["observed"].min())
    obs_max = float(df["observed"].max())
    pred_min = float(df[predicted_col].min())
    pred_max = float(df[predicted_col].max())
    x_pad = (obs_max - obs_min) * 0.05 if obs_max > obs_min else 0.1
    y_pad = (pred_max - pred_min) * 0.08 if pred_max > pred_min else 0.1

    for group_value in sorted(df[group_col].astype(str).unique()):
        sub = df[df[group_col].astype(str) == group_value]
        if sub.empty:
            continue
        stats = _metrics(sub["observed"], sub[predicted_col])
        fig, ax = plt.subplots(figsize=(7.2, 6.0))
        _scatter_panel(
            ax=ax,
            observed=sub["observed"],
            predicted=sub[predicted_col],
            title=f"{mode_label} | {group_col}: {group_value}",
            stats=stats,
        )
        ax.set_xlim(obs_min - x_pad, obs_max + x_pad)
        ax.set_ylim(pred_min - y_pad, pred_max + y_pad)
        fig.tight_layout()
        fig.savefig(out_dir / f"{_safe_name(group_value)}.png", dpi=250)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create calibrated verification diagnostic plots.")
    parser.add_argument(
        "--matched-csv",
        type=Path,
        default=Path("verification_vs_prediction_matched_log10.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("verification_plots_calibrated"),
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    matched_path = args.matched_csv if args.matched_csv.is_absolute() else (base / args.matched_csv)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (base / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(matched_path)
    required = {"Head", "observed", "predicted"}
    miss = required - set(df.columns)
    if miss:
        raise ValueError(f"Missing required columns: {sorted(miss)}")

    df = df.copy()

    # Calibration 1: global constant offset.
    global_offset = float((df["observed"] - df["predicted"]).mean())
    df["pred_global_cal"] = df["predicted"] + global_offset

    # Calibration 2: head-wise offset.
    head_offsets = (
        (df["observed"] - df["predicted"])
        .groupby(df["Head"])
        .mean()
        .astype(float)
        .to_dict()
    )
    df["pred_head_cal"] = df["predicted"] + df["Head"].map(head_offsets)

    # Metrics
    m_raw = _metrics(df["observed"], df["predicted"])
    m_global = _metrics(df["observed"], df["pred_global_cal"])
    m_head = _metrics(df["observed"], df["pred_head_cal"])

    # Plot: 3-way comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    _scatter_panel(axes[0], df["observed"], df["predicted"], "Raw Prediction", m_raw)
    _scatter_panel(axes[1], df["observed"], df["pred_global_cal"], "Global Offset Calibrated", m_global)
    _scatter_panel(axes[2], df["observed"], df["pred_head_cal"], "Head-wise Offset Calibrated", m_head)
    fig.suptitle("Verification Calibration Comparison", fontsize=14)
    fig.savefig(out_dir / "calibration_scatter_comparison.png", dpi=250)
    plt.close(fig)

    # Standalone head-wise calibrated scatter (requested for separate export).
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    _scatter_panel(ax, df["observed"], df["pred_head_cal"], "Head-wise Offset Calibrated", m_head)
    fig.tight_layout()
    fig.savefig(out_dir / "headwise_offset_calibrated_scatter.png", dpi=250)
    plt.close(fig)

    # Separate plots per group (not color overlays).
    _save_separate_group_plots(
        df=df,
        predicted_col="predicted",
        mode_label="raw",
        group_col="Head",
        out_root=out_dir,
    )
    _save_separate_group_plots(
        df=df,
        predicted_col="pred_head_cal",
        mode_label="headwise_calibrated",
        group_col="Head",
        out_root=out_dir,
    )
    _save_separate_group_plots(
        df=df,
        predicted_col="predicted",
        mode_label="raw",
        group_col="Tail B",
        out_root=out_dir,
    )
    _save_separate_group_plots(
        df=df,
        predicted_col="pred_head_cal",
        mode_label="headwise_calibrated",
        group_col="Tail B",
        out_root=out_dir,
    )

    # Residual distributions
    df["err_raw"] = df["predicted"] - df["observed"]
    df["err_global"] = df["pred_global_cal"] - df["observed"]
    df["err_head"] = df["pred_head_cal"] - df["observed"]

    fig, ax = plt.subplots(figsize=(8.5, 5.3))
    bins = np.linspace(
        float(min(df["err_raw"].min(), df["err_global"].min(), df["err_head"].min())),
        float(max(df["err_raw"].max(), df["err_global"].max(), df["err_head"].max())),
        16,
    )
    ax.hist(df["err_raw"], bins=bins, alpha=0.45, label="Raw", color="#1f77b4")
    ax.hist(df["err_global"], bins=bins, alpha=0.45, label="Global cal", color="#ff7f0e")
    ax.hist(df["err_head"], bins=bins, alpha=0.45, label="Head cal", color="#2ca02c")
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Residual (predicted - observed)")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution: Raw vs Calibrated")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "calibration_residual_hist_comparison.png", dpi=250)
    plt.close(fig)

    # Save calibrated CSV and metrics JSON.
    out_csv = out_dir / "verification_vs_prediction_matched_with_calibration.csv"
    df.to_csv(out_csv, index=False)

    report = {
        "global_offset_added_to_predictions": global_offset,
        "head_offsets_added_to_predictions": head_offsets,
        "metrics": {
            "raw": m_raw,
            "global_offset_calibrated": m_global,
            "headwise_offset_calibrated": m_head,
        },
    }
    out_json = out_dir / "calibration_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote: {out_dir}")
    print(f"CSV: {out_csv.name}")
    print(f"JSON: {out_json.name}")


if __name__ == "__main__":
    main()
