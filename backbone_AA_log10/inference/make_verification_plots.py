#!/usr/bin/env python3
"""Generate verification-vs-prediction diagnostic plots from matched CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "Head",
    "Tail A",
    "Tail B",
    "observed",
    "predicted",
    "error",
    "abs_error",
}


def _read_matched_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Matched CSV missing columns: {sorted(missing)}")
    return df


def _metrics(df: pd.DataFrame) -> dict[str, float]:
    pearson = float(df[["observed", "predicted"]].corr(method="pearson").iloc[0, 1])
    mae = float(df["abs_error"].mean())
    rmse = float(np.sqrt((df["error"] ** 2).mean()))
    bias = float(df["error"].mean())
    return {"pearson": pearson, "mae": mae, "rmse": rmse, "bias": bias}


def plot_observed_vs_predicted(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    heads = sorted(df["Head"].unique())
    cmap = plt.get_cmap("tab10")
    colors = {head: cmap(i % 10) for i, head in enumerate(heads)}

    for head in heads:
        sub = df[df["Head"] == head]
        ax.scatter(
            sub["observed"],
            sub["predicted"],
            s=50,
            alpha=0.85,
            color=colors[head],
            edgecolors="black",
            linewidths=0.4,
            label=head,
        )

    vmin = float(min(df["observed"].min(), df["predicted"].min()))
    vmax = float(max(df["observed"].max(), df["predicted"].max()))
    pad = (vmax - vmin) * 0.04
    ax.plot([vmin - pad, vmax + pad], [vmin - pad, vmax + pad], "--", color="#444444", linewidth=1.2)

    slope, intercept = np.polyfit(df["observed"], df["predicted"], 1)
    xfit = np.array([vmin - pad, vmax + pad])
    yfit = slope * xfit + intercept
    ax.plot(xfit, yfit, "-", color="#d62728", linewidth=1.5, label="Linear fit")

    m = _metrics(df)
    text = (
        f"Pearson r: {m['pearson']:.3f}\n"
        f"MAE: {m['mae']:.3f}\n"
        f"RMSE: {m['rmse']:.3f}\n"
        f"Bias (pred-obs): {m['bias']:.3f}"
    )
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", fontsize=9, bbox={"facecolor": "white", "alpha": 0.8})

    ax.set_xlabel("Observed (verification)")
    ax.set_ylabel("Predicted")
    ax.set_title("Observed vs Predicted")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_residuals(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    heads = sorted(df["Head"].unique())
    cmap = plt.get_cmap("tab10")
    colors = {head: cmap(i % 10) for i, head in enumerate(heads)}

    for head in heads:
        sub = df[df["Head"] == head]
        ax.scatter(
            sub["predicted"],
            sub["error"],
            s=45,
            alpha=0.85,
            color=colors[head],
            edgecolors="black",
            linewidths=0.35,
            label=head,
        )

    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual (predicted - observed)")
    ax.set_title("Residuals vs Predicted")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_abs_error_hist(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.hist(df["abs_error"], bins=14, color="#4c72b0", edgecolor="white", alpha=0.9)
    ax.set_xlabel("Absolute error")
    ax.set_ylabel("Count")
    ax.set_title("Absolute Error Distribution")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_error_box_by_head(df: pd.DataFrame, out_path: Path) -> None:
    order = df.groupby("Head")["abs_error"].mean().sort_values(ascending=False).index.tolist()
    data = [df[df["Head"] == h]["error"].to_numpy() for h in order]

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    bp = ax.boxplot(data, patch_artist=True, tick_labels=order, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#9ecae1")
        patch.set_alpha(0.85)
    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.0)
    ax.set_xticklabels(order, rotation=22, ha="right")
    ax.set_ylabel("Residual (predicted - observed)")
    ax.set_title("Residuals by Head Group")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_mae_by_head(df: pd.DataFrame, out_path: Path) -> None:
    mae = df.groupby("Head")["abs_error"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.arange(len(mae.index))
    ax.bar(x, mae.values, color="#55a868", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(mae.index, rotation=22, ha="right")
    ax.set_ylabel("MAE")
    ax.set_title("Mean Absolute Error by Head Group")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def plot_mean_error_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    pivot = df.pivot_table(index="Head", columns="Tail B", values="error", aggfunc="mean")
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)
    if pivot.empty:
        return

    vals = pivot.to_numpy()
    vmax = float(np.nanmax(np.abs(vals)))
    if vmax == 0:
        vmax = 1.0

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    im = ax.imshow(vals, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=20, ha="right")
    ax.set_yticklabels(pivot.index)
    ax.set_title("Mean Residual by Head x Tail B")

    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=9, color="black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Residual (predicted - observed)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verification diagnostic plots.")
    parser.add_argument(
        "--matched-csv",
        type=Path,
        default=Path("verification_vs_prediction_matched_log10.csv"),
        help="Matched CSV generated from verification and prediction tables.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("verification_plots"),
        help="Directory to write output PNG plots.",
    )
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    matched_path = args.matched_csv if args.matched_csv.is_absolute() else (base / args.matched_csv)
    out_dir = args.output_dir if args.output_dir.is_absolute() else (base / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _read_matched_csv(matched_path)

    plot_observed_vs_predicted(df, out_dir / "observed_vs_predicted.png")
    plot_residuals(df, out_dir / "residuals_vs_predicted.png")
    plot_abs_error_hist(df, out_dir / "abs_error_histogram.png")
    plot_error_box_by_head(df, out_dir / "residuals_by_head_boxplot.png")
    plot_mae_by_head(df, out_dir / "mae_by_head.png")
    plot_mean_error_heatmap(df, out_dir / "mean_residual_heatmap_head_tailB.png")

    print(f"Wrote plots to: {out_dir}")


if __name__ == "__main__":
    main()
