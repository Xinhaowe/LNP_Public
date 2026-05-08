#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import gaussian_kde


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Create ridge plots for top-10 head/tail1/tail2 distributions.")
    p.add_argument(
        "--input-dir",
        type=Path,
        default=Path("/home/haowei/Lipid/New_attempt/log_compare/AA_vlib_top10_violin_subids_20260430/outputs"),
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def apply_plot_style() -> None:
    sns.set_theme(
        style="white",
        context="talk",
        font="Helvetica",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
        },
    )


def ridge_plot(
    long_csv: Path,
    summary_csv: Path,
    out_png: Path,
    title: str,
    dpi: int,
) -> dict:
    df = pd.read_csv(long_csv)
    sm = pd.read_csv(summary_csv)

    # Rank order from summary (highest mean first)
    sm = sm.sort_values("rank_by_mean_pred", ascending=True)
    order: List[str] = sm["sub_id"].tolist()

    # X range from all values + small padding
    x = df["pred_value"].to_numpy(dtype=float)
    xmin, xmax = float(np.min(x)), float(np.max(x))
    pad = 0.04 * (xmax - xmin if xmax > xmin else 1.0)
    xmin -= pad
    xmax += pad
    xgrid = np.linspace(xmin, xmax, 500)

    fig, ax = plt.subplots(figsize=(13.2, 7.6))

    n = len(order)
    overlap = 0.30  # bigger -> more overlap
    ridge_height = 1.0
    y_step = ridge_height * (1.0 - overlap)

    cmap = plt.get_cmap("coolwarm")

    for i, sid in enumerate(order):
        vals = df.loc[df["sub_id"] == sid, "pred_value"].to_numpy(dtype=float)
        if len(vals) < 2:
            continue

        kde = gaussian_kde(vals)
        dens = kde(xgrid)
        dmax = float(np.max(dens)) if np.max(dens) > 0 else 1.0
        dens = dens / dmax

        y0 = (n - 1 - i) * y_step
        y_curve = y0 + dens * ridge_height

        # 2D mask for gradient fill under ridge curve.
        ny = 160
        ygrid = np.linspace(y0, y0 + ridge_height, ny)
        X, Y = np.meshgrid(xgrid, ygrid)
        Ytop = y_curve[np.newaxis, :]
        C = np.tile(xgrid, (ny, 1))
        Cmask = np.ma.array(C, mask=(Y > Ytop))

        ax.pcolormesh(
            X,
            Y,
            Cmask,
            shading="auto",
            cmap=cmap,
            vmin=xmin,
            vmax=xmax,
            alpha=0.95,
            linewidth=0,
            rasterized=True,
        )

        ax.plot(xgrid, y_curve, color="#333333", linewidth=1.0, alpha=0.95)

        # Left-side label, no y ticks.
        ax.text(
            xmin + 0.005 * (xmax - xmin),
            y0 + ridge_height * 0.08,
            sid,
            fontsize=11,
            color="#222222",
            va="bottom",
            ha="left",
        )

    ax.set_title(title, pad=12)
    ax.set_xlabel("Predicted log10 normalization")
    ax.set_ylabel("")

    # Keep only vertical grid lines on x-axis.
    ax.xaxis.grid(True, color="#D9D9D9", linewidth=0.9, alpha=0.8)
    ax.yaxis.grid(False)
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False)

    # Clean white layout.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.2, (n - 1) * y_step + ridge_height + 0.15)

    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)

    return {
        "long_csv": str(long_csv),
        "summary_csv": str(summary_csv),
        "out_png": str(out_png),
        "n_groups": int(n),
        "x_min": float(xmin),
        "x_max": float(xmax),
        "overlap": float(overlap),
    }


def main() -> None:
    args = parse_args()
    in_dir = args.input_dir.resolve()
    out_dir = args.output_dir.resolve() if args.output_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    apply_plot_style()

    jobs = [
        (
            in_dir / "top10_head_group_long.csv",
            in_dir / "top10_head_group_summary.csv",
            out_dir / "ridge_top10_head_group.png",
            "AA vLibrary Top-10 Head Group Distribution (Ridge Plot)",
        ),
        (
            in_dir / "top10_tail_1_long.csv",
            in_dir / "top10_tail_1_summary.csv",
            out_dir / "ridge_top10_tail_1.png",
            "AA vLibrary Top-10 Tail 1 Distribution (Ridge Plot)",
        ),
        (
            in_dir / "top10_tail_2_long.csv",
            in_dir / "top10_tail_2_summary.csv",
            out_dir / "ridge_top10_tail_2.png",
            "AA vLibrary Top-10 Tail 2 Distribution (Ridge Plot)",
        ),
    ]

    report = {}
    for long_csv, summary_csv, out_png, title in jobs:
        report[out_png.stem] = ridge_plot(
            long_csv=long_csv,
            summary_csv=summary_csv,
            out_png=out_png,
            title=title,
            dpi=args.dpi,
        )

    report_path = out_dir / "ridge_plot_run_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Done. Ridge plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
