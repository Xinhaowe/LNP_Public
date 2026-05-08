#!/usr/bin/env python3
"""Create split-panel Panel D plots with a broken y-axis.

Upper panel:
- Primary metric as bar chart (mean +/- std across seeds)
- Significance stars vs PFN

Lower panel:
- Secondary metric shown as boxplot (for top-25% metrics)
- Color aligned with model bars
- Median labels inside boxes
- Only top outliers shown as points
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.stats import ttest_rel

METHOD_ORDER = ["PFN", "CatBoost", "XGBoost", "RandomForest"]
PALETTE = {
    "PFN": "#6C8EBF",
    "CatBoost": "#E39C45",
    "XGBoost": "#7FB77E",
    "RandomForest": "#CC6677",
}

FAMILY_PRESETS = {
    "pearson": {
        "primary_col": "pearson_full",
        "secondary_col": "pearson_top25",
        "primary_label": "Pearson Correlation",
        "secondary_label": "Top-25% Pearson",
    },
    "r2": {
        "primary_col": "r2_full",
        "secondary_col": "r2_top25",
        "primary_label": "R2",
        "secondary_label": "Top-25% R2",
    },
}


def apply_style() -> None:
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


def star_from_pvalue(p: float) -> str:
    if not np.isfinite(p):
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


def _top_outliers(values: np.ndarray, q: float, min_points: int) -> np.ndarray:
    if len(values) == 0:
        return values
    q = float(min(max(q, 0.0), 1.0))
    thr = float(np.quantile(values, q))
    top = values[values >= thr]
    if len(top) < min_points:
        idx = np.argsort(values)[-min_points:]
        top = values[idx]
    return np.sort(top)


def _draw_break_marks(ax_top: plt.Axes, ax_bottom: plt.Axes, d: float = 0.012) -> None:
    kwargs = dict(color="k", clip_on=False, linewidth=1.2)
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_bottom.plot((-d, +d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)
    ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)


def _prepare_method_values(seed_df: pd.DataFrame, col: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for method in METHOD_ORDER:
        vals = seed_df.loc[seed_df["method"] == method, col].to_numpy(dtype=float)
        out[method] = vals[np.isfinite(vals)]
    return out


def plot_broken_panel(
    *,
    dataset: str,
    seed_df: pd.DataFrame,
    out_png: Path,
    out_stats: Path,
    primary_col: str,
    secondary_col: str,
    primary_label: str,
    secondary_label: str,
    upper_ylim: Tuple[float, float],
    lower_ylim: Tuple[float, float],
    panel_title: str,
    show_top_outliers: bool,
    outlier_quantile: float,
    outlier_min_points: int,
) -> None:
    fig = plt.figure(figsize=(8.8, 8.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 2.2], hspace=0.05)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bottom = fig.add_subplot(gs[1, 0], sharex=ax_top)

    x = np.arange(len(METHOD_ORDER), dtype=float)

    # Upper panel: bar + error + significance stars
    top_vals = _prepare_method_values(seed_df, primary_col)
    means = np.array([np.mean(top_vals[m]) if len(top_vals[m]) else np.nan for m in METHOD_ORDER], dtype=float)
    stds = np.array([np.std(top_vals[m], ddof=1) if len(top_vals[m]) > 1 else 0.0 for m in METHOD_ORDER], dtype=float)

    ax_top.bar(
        x,
        means,
        yerr=stds,
        color=[PALETTE[m] for m in METHOD_ORDER],
        width=0.66,
        capsize=4,
        edgecolor="#333333",
        linewidth=0.8,
        zorder=2,
    )

    pfn_vals = top_vals.get("PFN", np.array([], dtype=float))
    tests: List[Dict[str, object]] = []
    star_y = upper_ylim[1] - 0.03 * (upper_ylim[1] - upper_ylim[0])
    for i, method in enumerate(METHOD_ORDER):
        if method == "PFN":
            continue
        vals = top_vals.get(method, np.array([], dtype=float))
        p = paired_ttest(pfn_vals, vals)
        star = star_from_pvalue(p)
        if star:
            ax_top.text(i, star_y, star, ha="center", va="bottom", fontsize=13, fontweight="bold")
        tests.append(
            {
                "metric": primary_col,
                "comparison": f"PFN vs {method}",
                "p_value": p,
                "significance": star,
            }
        )

    ax_top.set_ylabel(primary_label)
    ax_top.set_ylim(*upper_ylim)
    ax_top.grid(axis="y", alpha=0.35)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(labelbottom=False)

    # Lower panel: boxplot for top-25 metric
    bot_vals = _prepare_method_values(seed_df, secondary_col)
    box_data = [bot_vals[m] for m in METHOD_ORDER]
    bp = ax_bottom.boxplot(
        box_data,
        positions=x,
        widths=0.62,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.8},
        boxprops={"linewidth": 1.0, "edgecolor": "#333333"},
        whiskerprops={"linewidth": 1.0, "color": "#333333"},
        capprops={"linewidth": 1.0, "color": "#333333"},
    )
    for patch, method in zip(bp["boxes"], METHOD_ORDER):
        patch.set_facecolor(PALETTE[method])
        patch.set_alpha(0.92)

    # Median labels inside boxes
    y_span = lower_ylim[1] - lower_ylim[0]
    for i, method in enumerate(METHOD_ORDER):
        vals = bot_vals[method]
        if len(vals) == 0:
            continue
        med = float(np.median(vals))
        label = f"{med:.3f}"
        y_txt = np.clip(med, lower_ylim[0] + 0.05 * y_span, lower_ylim[1] - 0.05 * y_span)
        ax_bottom.text(i, y_txt, label, ha="center", va="center", fontsize=9, color="white", fontweight="bold")

    if show_top_outliers:
        for i, method in enumerate(METHOD_ORDER):
            vals = bot_vals[method]
            if len(vals) == 0:
                continue
            top = _top_outliers(vals, outlier_quantile, outlier_min_points)
            if len(top) == 0:
                continue
            jitter = np.linspace(-0.06, 0.06, len(top)) if len(top) > 1 else np.array([0.0])
            ax_bottom.scatter(np.full(len(top), x[i]) + jitter, top, s=28, color="#111111", alpha=0.9, zorder=4)

    ax_bottom.set_ylabel(secondary_label)
    ax_bottom.set_ylim(*lower_ylim)
    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(METHOD_ORDER, rotation=28, ha="right")
    ax_bottom.grid(axis="y", alpha=0.35)
    ax_bottom.spines["top"].set_visible(False)

    _draw_break_marks(ax_top, ax_bottom)

    fig.text(0.01, 0.99, panel_title, ha="left", va="top", fontsize=22, fontweight="bold")
    fig.text(0.08, 0.99, f"{dataset} | Broken-Axis Composite", ha="left", va="top", fontsize=13, fontweight="bold")

    fig.subplots_adjust(top=0.92, hspace=0.05, left=0.12, right=0.97, bottom=0.11)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    stats = {
        "dataset": dataset,
        "panel_title": panel_title,
        "primary_metric": primary_col,
        "secondary_metric": secondary_col,
        "upper_ylim": list(upper_ylim),
        "lower_ylim": list(lower_ylim),
        "gap_range": [lower_ylim[1], upper_ylim[0]],
        "show_top_outliers": show_top_outliers,
        "outlier_quantile": outlier_quantile,
        "outlier_min_points": outlier_min_points,
        "upper_bar_summary": {
            m: {
                "mean": float(np.mean(top_vals[m])) if len(top_vals[m]) else float("nan"),
                "std": float(np.std(top_vals[m], ddof=1)) if len(top_vals[m]) > 1 else 0.0,
            }
            for m in METHOD_ORDER
        },
        "lower_box_summary": {
            m: {
                "median": float(np.median(bot_vals[m])) if len(bot_vals[m]) else float("nan"),
                "q1": float(np.quantile(bot_vals[m], 0.25)) if len(bot_vals[m]) else float("nan"),
                "q3": float(np.quantile(bot_vals[m], 0.75)) if len(bot_vals[m]) else float("nan"),
            }
            for m in METHOD_ORDER
        },
        "tests": tests,
    }
    out_stats.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Broken-axis composite Panel D plot from existing cv_seed_metrics.csv")
    parser.add_argument("--input-root", type=Path, required=True, help="Folder containing AA/MAN with cv_seed_metrics.csv")
    parser.add_argument("--datasets", nargs="+", default=["AA", "MAN"])
    parser.add_argument("--family", choices=["pearson", "r2", "custom"], default="pearson")
    parser.add_argument("--primary-col", type=str, default="")
    parser.add_argument("--secondary-col", type=str, default="")
    parser.add_argument("--primary-label", type=str, default="")
    parser.add_argument("--secondary-label", type=str, default="")
    parser.add_argument("--upper-ylim", type=float, nargs=2, required=True)
    parser.add_argument("--lower-ylim", type=float, nargs=2, required=True)
    parser.add_argument("--panel-title", type=str, default="D")
    parser.add_argument("--prefix", type=str, default="panel_D_broken")
    parser.add_argument("--show-top-outliers", action="store_true")
    parser.add_argument("--outlier-quantile", type=float, default=0.90)
    parser.add_argument("--outlier-min-points", type=int, default=1)
    return parser.parse_args()


def resolve_metric_config(args: argparse.Namespace) -> Dict[str, str]:
    if args.family in FAMILY_PRESETS:
        return FAMILY_PRESETS[args.family]
    if not all([args.primary_col, args.secondary_col, args.primary_label, args.secondary_label]):
        raise ValueError("For family=custom, set --primary-col --secondary-col --primary-label --secondary-label")
    return {
        "primary_col": args.primary_col,
        "secondary_col": args.secondary_col,
        "primary_label": args.primary_label,
        "secondary_label": args.secondary_label,
    }


def main() -> None:
    args = parse_args()
    apply_style()
    cfg = resolve_metric_config(args)

    upper_ylim = (float(args.upper_ylim[0]), float(args.upper_ylim[1]))
    lower_ylim = (float(args.lower_ylim[0]), float(args.lower_ylim[1]))
    if not (upper_ylim[0] < upper_ylim[1] and lower_ylim[0] < lower_ylim[1]):
        raise ValueError("Invalid ylim range")
    if not (lower_ylim[1] < upper_ylim[0]):
        raise ValueError("Broken axis requires lower_ylim[1] < upper_ylim[0]")

    for ds in args.datasets:
        csv_path = args.input_root / ds / "cv_seed_metrics.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing {csv_path}")
        seed_df = pd.read_csv(csv_path)

        out_png = args.input_root / ds / f"{args.prefix}_{args.family}.png"
        out_stats = args.input_root / ds / f"{args.prefix}_{args.family}_stats.json"

        plot_broken_panel(
            dataset=ds,
            seed_df=seed_df,
            out_png=out_png,
            out_stats=out_stats,
            primary_col=cfg["primary_col"],
            secondary_col=cfg["secondary_col"],
            primary_label=cfg["primary_label"],
            secondary_label=cfg["secondary_label"],
            upper_ylim=upper_ylim,
            lower_ylim=lower_ylim,
            panel_title=args.panel_title,
            show_top_outliers=bool(args.show_top_outliers),
            outlier_quantile=args.outlier_quantile,
            outlier_min_points=args.outlier_min_points,
        )
        print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
