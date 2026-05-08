#!/usr/bin/env python3
"""Reference-style Panel D: two side-by-side broken-axis bar charts.

Layout matches the paper-style panel D left figure:
- Metric 1 (full set) on left, metric 2 (top-25%) on right
- Each metric uses a broken y-axis (top + bottom with a middle gap)
- Bars: mean +/- std across seeds
- Significance stars (paired t-test vs PFN) on top segment
- Rotated model labels and value labels in lower segment

No retraining required: reads existing cv_seed_metrics.csv files.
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
        "metric_left": ("pearson_full", "Pearson Correlation"),
        "metric_right": ("pearson_top25", "Top-25% Pearson"),
        "left_lower_ylim": (0.0, 0.2),
        "right_lower_ylim": (0.0, 0.2),
    },
    "r2": {
        "metric_left": ("r2_full", "R2"),
        "metric_right": ("r2_top25", "Top-25% -R2 (Gap to 0)"),
        # For R2, left/right ranges often need to differ (right side is usually negative).
        "left_lower_ylim": (0.0, 0.2),
        "right_lower_ylim": (-3.6, -2.0),
    },
}


def apply_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="paper",
        font="Helvetica",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.titlesize": 10,
            "axes.labelsize": 9.5,
            "axes.labelweight": "semibold",
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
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


def _draw_break_marks(ax_top: plt.Axes, ax_bottom: plt.Axes, d: float = 0.012) -> None:
    kwargs = dict(color="k", clip_on=False, linewidth=1.1)
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_bottom.plot((-d, +d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)
    ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)


def _apply_transform(values: np.ndarray, transform: str) -> np.ndarray:
    if transform == "none":
        return values
    if transform == "neg_to_pos":
        return -values
    raise ValueError(f"Unsupported transform: {transform}")


def _method_arrays(seed_df: pd.DataFrame, metric_col: str, transform: str = "none") -> Dict[str, np.ndarray]:
    arrays: Dict[str, np.ndarray] = {}
    for m in METHOD_ORDER:
        vals = seed_df.loc[seed_df["method"] == m, metric_col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        arrays[m] = _apply_transform(vals, transform)
    return arrays


def _auto_upper_ylim(means: np.ndarray, stds: np.ndarray, lower_max: float) -> Tuple[float, float]:
    finite = np.isfinite(means)
    if not finite.any():
        return (lower_max + 0.05, lower_max + 0.25)
    lo = float(np.min(means[finite] - stds[finite]))
    hi = float(np.max(means[finite] + stds[finite]))
    span = max(1e-3, hi - lo)
    upper_min = lo - 0.10 * span
    upper_max = hi + 0.14 * span
    # Ensure real visible gap
    upper_min = max(upper_min, lower_max + max(0.02, 0.06 * span))
    if upper_max <= upper_min:
        upper_max = upper_min + 0.2
    return (upper_min, upper_max)


def _draw_metric_broken(
    ax_top: plt.Axes,
    ax_bottom: plt.Axes,
    *,
    seed_df: pd.DataFrame,
    metric_col: str,
    y_label: str,
    lower_ylim: Tuple[float, float],
    upper_ylim: Tuple[float, float] | None,
    label_rotation: float,
    star_offset_frac: float,
    value_fontsize: float,
    star_fontsize: float,
    show_value_labels: bool,
    transform: str,
) -> List[Dict[str, object]]:
    x = np.arange(len(METHOD_ORDER), dtype=float)
    arrays = _method_arrays(seed_df, metric_col, transform=transform)
    means = np.array([np.mean(arrays[m]) if len(arrays[m]) else np.nan for m in METHOD_ORDER], dtype=float)
    stds = np.array([np.std(arrays[m], ddof=1) if len(arrays[m]) > 1 else 0.0 for m in METHOD_ORDER], dtype=float)

    if upper_ylim is None:
        upper_ylim = _auto_upper_ylim(means, stds, lower_ylim[1])

    bar_kwargs = dict(
        color=[PALETTE[m] for m in METHOD_ORDER],
        edgecolor="#333333",
        linewidth=0.8,
        width=0.66,
        zorder=2,
    )

    ax_top.bar(x, means, yerr=stds, capsize=4, **bar_kwargs)
    ax_bottom.bar(x, means, **bar_kwargs)

    ax_top.set_ylim(*upper_ylim)
    ax_bottom.set_ylim(*lower_ylim)

    ax_top.set_ylabel(y_label)
    ax_bottom.set_ylabel("")

    # Stars on top
    tests: List[Dict[str, object]] = []
    pfn = arrays.get("PFN", np.array([], dtype=float))
    y_star = upper_ylim[1] - star_offset_frac * (upper_ylim[1] - upper_ylim[0])
    for i, m in enumerate(METHOD_ORDER):
        if m == "PFN":
            continue
        p = paired_ttest(pfn, arrays[m])
        s = star_from_pvalue(p)
        if s:
            ax_top.text(i, y_star, s, ha="center", va="bottom", fontsize=star_fontsize, fontweight="bold")
        tests.append(
            {
                "metric": metric_col,
                "comparison": f"PFN vs {m}",
                "transform": transform,
                "p_value": p,
                "significance": s,
            }
        )

    # Numeric bar labels in lower segment (inside clipped bar)
    if show_value_labels:
        y_mid = lower_ylim[0] + 0.52 * (lower_ylim[1] - lower_ylim[0])
        for i, mean in enumerate(means):
            if not np.isfinite(mean):
                continue
            ax_bottom.text(
                i,
                y_mid,
                f"{mean:.3f}",
                ha="center",
                va="center",
                rotation=90,
                fontsize=value_fontsize,
                color="white",
                fontweight="bold",
            )

    ax_bottom.set_xticks(x)
    ax_bottom.set_xticklabels(METHOD_ORDER, rotation=label_rotation, ha="right")

    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.tick_params(labelbottom=False)
    ax_top.grid(axis="y", alpha=0.34)
    ax_bottom.grid(axis="y", alpha=0.34)

    _draw_break_marks(ax_top, ax_bottom)
    return tests


def plot_panel_d(
    *,
    dataset: str,
    seed_df: pd.DataFrame,
    out_png: Path,
    out_stats: Path,
    metric_left: Tuple[str, str],
    metric_right: Tuple[str, str],
    left_lower_ylim: Tuple[float, float],
    right_lower_ylim: Tuple[float, float],
    left_upper_ylim: Tuple[float, float] | None,
    right_upper_ylim: Tuple[float, float] | None,
    left_transform: str,
    right_transform: str,
    panel_title: str,
    label_rotation: float,
    figsize: Tuple[float, float],
    dpi: int,
    top_height_ratio: float,
    wspace: float,
    hspace: float,
    star_offset_frac: float,
    value_fontsize: float,
    star_fontsize: float,
    panel_letter_size: float,
    dataset_title_size: float,
    show_value_labels: bool,
) -> None:
    top_h = max(1.0, float(top_height_ratio))
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[top_h, 1.0], wspace=wspace, hspace=hspace)

    ax_lt = fig.add_subplot(gs[0, 0])
    ax_lb = fig.add_subplot(gs[1, 0], sharex=ax_lt)
    ax_rt = fig.add_subplot(gs[0, 1])
    ax_rb = fig.add_subplot(gs[1, 1], sharex=ax_rt)

    tests_left = _draw_metric_broken(
        ax_lt,
        ax_lb,
        seed_df=seed_df,
        metric_col=metric_left[0],
        y_label=metric_left[1],
        lower_ylim=left_lower_ylim,
        upper_ylim=left_upper_ylim,
        label_rotation=label_rotation,
        star_offset_frac=star_offset_frac,
        value_fontsize=value_fontsize,
        star_fontsize=star_fontsize,
        show_value_labels=show_value_labels,
        transform=left_transform,
    )
    tests_right = _draw_metric_broken(
        ax_rt,
        ax_rb,
        seed_df=seed_df,
        metric_col=metric_right[0],
        y_label=metric_right[1],
        lower_ylim=right_lower_ylim,
        upper_ylim=right_upper_ylim,
        label_rotation=label_rotation,
        star_offset_frac=star_offset_frac,
        value_fontsize=value_fontsize,
        star_fontsize=star_fontsize,
        show_value_labels=show_value_labels,
        transform=right_transform,
    )

    fig.text(0.01, 0.99, panel_title, ha="left", va="top", fontsize=panel_letter_size, fontweight="bold")
    fig.text(0.06, 0.99, f"{dataset}", ha="left", va="top", fontsize=dataset_title_size, fontweight="bold")

    fig.subplots_adjust(top=0.88, bottom=0.19, left=0.08, right=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "dataset": dataset,
        "panel_title": panel_title,
        "metric_left": {"col": metric_left[0], "label": metric_left[1]},
        "metric_right": {"col": metric_right[0], "label": metric_right[1]},
        "left_lower_ylim": list(left_lower_ylim),
        "right_lower_ylim": list(right_lower_ylim),
        "left_upper_ylim": list(left_upper_ylim) if left_upper_ylim is not None else None,
        "right_upper_ylim": list(right_upper_ylim) if right_upper_ylim is not None else None,
        "left_transform": left_transform,
        "right_transform": right_transform,
        "style": {
            "figsize": list(figsize),
            "dpi": dpi,
            "top_height_ratio": top_height_ratio,
            "wspace": wspace,
            "hspace": hspace,
            "star_offset_frac": star_offset_frac,
            "value_fontsize": value_fontsize,
            "star_fontsize": star_fontsize,
            "panel_letter_size": panel_letter_size,
            "dataset_title_size": dataset_title_size,
            "show_value_labels": show_value_labels,
        },
        "tests": tests_left + tests_right,
    }
    out_stats.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_opt_pair(values: Sequence[float] | None) -> Tuple[float, float] | None:
    if values is None:
        return None
    if len(values) != 2:
        raise ValueError("Need two values for ylim")
    lo, hi = float(values[0]), float(values[1])
    if not lo < hi:
        raise ValueError("ylim must satisfy low < high")
    return (lo, hi)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Reference-style Panel D (two side-by-side broken-axis bar charts)")
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", default=["AA", "MAN"])
    p.add_argument("--family", choices=["pearson", "r2", "custom"], default="pearson")
    p.add_argument("--metric-left-col", type=str, default="")
    p.add_argument("--metric-left-label", type=str, default="")
    p.add_argument("--metric-right-col", type=str, default="")
    p.add_argument("--metric-right-label", type=str, default="")
    p.add_argument("--left-lower-ylim", type=float, nargs=2, default=None)
    p.add_argument("--right-lower-ylim", type=float, nargs=2, default=None)
    p.add_argument("--left-upper-ylim", type=float, nargs=2, default=None)
    p.add_argument("--right-upper-ylim", type=float, nargs=2, default=None)
    p.add_argument("--left-transform", choices=["none", "neg_to_pos"], default="none")
    p.add_argument("--right-transform", choices=["none", "neg_to_pos"], default="none")
    p.add_argument("--panel-title", type=str, default="D")
    p.add_argument("--prefix", type=str, default="panel_D_refstyle")
    p.add_argument("--label-rotation", type=float, default=38.0)
    p.add_argument("--figsize", type=float, nargs=2, default=[7.1, 3.9])
    p.add_argument("--dpi", type=int, default=260)
    p.add_argument("--top-height-ratio", type=float, default=3.0)
    p.add_argument("--wspace", type=float, default=0.20)
    p.add_argument("--hspace", type=float, default=0.05)
    p.add_argument("--star-offset-frac", type=float, default=0.05)
    p.add_argument("--value-fontsize", type=float, default=6.0)
    p.add_argument("--star-fontsize", type=float, default=10.0)
    p.add_argument("--panel-letter-size", type=float, default=15.5)
    p.add_argument("--dataset-title-size", type=float, default=10.5)
    p.add_argument("--hide-value-labels", action="store_true")
    return p.parse_args()


def resolve_config(args: argparse.Namespace) -> Tuple[Tuple[str, str], Tuple[str, str], Tuple[float, float], Tuple[float, float]]:
    if args.family in FAMILY_PRESETS:
        cfg = FAMILY_PRESETS[args.family]
        left = cfg["metric_left"]
        right = cfg["metric_right"]
        left_lower = tuple(args.left_lower_ylim) if args.left_lower_ylim is not None else cfg["left_lower_ylim"]
        right_lower = tuple(args.right_lower_ylim) if args.right_lower_ylim is not None else cfg["right_lower_ylim"]
        return left, right, (float(left_lower[0]), float(left_lower[1])), (float(right_lower[0]), float(right_lower[1]))

    if not all([args.metric_left_col, args.metric_left_label, args.metric_right_col, args.metric_right_label]):
        raise ValueError("custom family requires left/right col+label")
    if args.left_lower_ylim is None or args.right_lower_ylim is None:
        raise ValueError("custom family requires --left-lower-ylim and --right-lower-ylim")
    left = (args.metric_left_col, args.metric_left_label)
    right = (args.metric_right_col, args.metric_right_label)
    return (
        left,
        right,
        (float(args.left_lower_ylim[0]), float(args.left_lower_ylim[1])),
        (float(args.right_lower_ylim[0]), float(args.right_lower_ylim[1])),
    )


def main() -> None:
    args = parse_args()
    apply_style()

    metric_left, metric_right, left_lower_ylim, right_lower_ylim = resolve_config(args)
    l_upper = _parse_opt_pair(args.left_upper_ylim)
    r_upper = _parse_opt_pair(args.right_upper_ylim)

    for ds in args.datasets:
        csv_path = args.input_root / ds / "cv_seed_metrics.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing {csv_path}")
        seed_df = pd.read_csv(csv_path)

        out_png = args.input_root / ds / f"{args.prefix}_{args.family}.png"
        out_stats = args.input_root / ds / f"{args.prefix}_{args.family}_stats.json"

        plot_panel_d(
            dataset=ds,
            seed_df=seed_df,
            out_png=out_png,
            out_stats=out_stats,
            metric_left=metric_left,
            metric_right=metric_right,
            left_lower_ylim=left_lower_ylim,
            right_lower_ylim=right_lower_ylim,
            left_upper_ylim=l_upper,
            right_upper_ylim=r_upper,
            left_transform=args.left_transform,
            right_transform=args.right_transform,
            panel_title=args.panel_title,
            label_rotation=float(args.label_rotation),
            figsize=(float(args.figsize[0]), float(args.figsize[1])),
            dpi=int(args.dpi),
            top_height_ratio=float(args.top_height_ratio),
            wspace=float(args.wspace),
            hspace=float(args.hspace),
            star_offset_frac=float(args.star_offset_frac),
            value_fontsize=float(args.value_fontsize),
            star_fontsize=float(args.star_fontsize),
            panel_letter_size=float(args.panel_letter_size),
            dataset_title_size=float(args.dataset_title_size),
            show_value_labels=not bool(args.hide_value_labels),
        )
        print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
