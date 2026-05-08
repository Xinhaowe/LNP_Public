#!/usr/bin/env python3
"""Enhanced Panel D plotting from existing CV seed metrics (no retraining required).

Design goals requested by user:
- Keep x layout, stretch y-axis differences for clarity.
- Do not scatter every seed point.
- Show intervals for central data and only high-end outliers as points.
- For all-negative top-25% R2, plot an easier-to-read transformed view.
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

PREFERRED_METHOD_ORDER = ["PFN", "CatBoost", "XGBoost", "RandomForest", "LiON"]
PALETTE = {
    "PFN": "#6C8EBF",
    "CatBoost": "#E39C45",
    "XGBoost": "#7FB77E",
    "RandomForest": "#CC6677",
    "LiON": "#9B59B6",
}

PEARSON_SPECS = [
    ("pearson_full", "Pearson Correlation", "Pearson"),
    ("pearson_top25", "Top-25% Pearson", "Top-25% Pearson"),
]

R2_SPECS = [
    ("r2_full", "R2", "R2"),
    ("r2_top25", "Top-25% R2", "Top-25% R2"),
]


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


def resolve_method_order(seed_df: pd.DataFrame) -> List[str]:
    present = [str(m) for m in seed_df["method"].dropna().unique().tolist()]
    ordered = [m for m in PREFERRED_METHOD_ORDER if m in present]
    ordered.extend([m for m in present if m not in ordered])
    return ordered


def paired_ttest(ref: np.ndarray, other: np.ndarray) -> float:
    mask = np.isfinite(ref) & np.isfinite(other)
    if int(mask.sum()) < 2:
        return float("nan")
    res = ttest_rel(ref[mask], other[mask], nan_policy="omit")
    return float(res.pvalue) if np.isfinite(res.pvalue) else float("nan")


def _summary_stats(values: np.ndarray, interval: str) -> Tuple[float, float, float]:
    center = float(np.mean(values))
    if interval == "iqr":
        lo = float(np.quantile(values, 0.25))
        hi = float(np.quantile(values, 0.75))
    else:
        lo = float(np.quantile(values, 0.10))
        hi = float(np.quantile(values, 0.90))
    return center, lo, hi


def _top_outliers(values: np.ndarray, q: float, min_points: int) -> np.ndarray:
    if len(values) == 0:
        return values
    q = min(max(q, 0.0), 1.0)
    threshold = float(np.quantile(values, q))
    out = values[values >= threshold]
    if len(out) < min_points:
        idx = np.argsort(values)[-min_points:]
        out = values[idx]
    return np.sort(out)


def _display_metric(df: pd.DataFrame, metric_col: str) -> Tuple[np.ndarray, str, str]:
    vals = df[metric_col].to_numpy(dtype=float)
    if metric_col == "r2_top25" and np.all(np.isfinite(vals)) and np.nanmax(vals) < 0:
        # For all-negative top-25% R2, show distance to zero for readability.
        # lower is better because it means R2 is closer to 0.
        return -vals, "Top-25% R2 Gap to 0", "-R2 (Top-25%, lower is better)"
    return vals, metric_col, ""


def _set_tight_ylim(ax: plt.Axes, all_values: List[float], pad_frac: float, force_zero_min: bool = False) -> None:
    arr = np.asarray(all_values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    pad = max(1e-4, span * pad_frac)
    y_lo = lo - pad
    y_hi = hi + pad
    if force_zero_min:
        y_lo = max(0.0, y_lo)
    if y_hi <= y_lo:
        y_hi = y_lo + 1e-3
    ax.set_ylim(y_lo, y_hi)


def plot_family(
    dataset: str,
    seed_df: pd.DataFrame,
    method_order: Sequence[str],
    specs: Sequence[Tuple[str, str, str]],
    out_png: Path,
    out_stats: Path,
    *,
    interval: str,
    outlier_quantile: float,
    outlier_min_points: int,
    y_pad_frac: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 8.0), sharex=True)

    stats_payload: Dict[str, object] = {
        "dataset": dataset,
        "plot": out_png.name,
        "interval": interval,
        "outlier_quantile": outlier_quantile,
        "tests": [],
    }

    for ax, (metric_col, title, y_label_default) in zip(axes, specs):
        x = np.arange(len(method_order), dtype=float)
        centers: List[float] = []
        interval_los: List[float] = []
        interval_his: List[float] = []
        all_for_ylim: List[float] = []
        per_method_display: Dict[str, np.ndarray] = {}
        outlier_points: Dict[str, np.ndarray] = {}

        for method in method_order:
            vals_raw = seed_df.loc[seed_df["method"] == method, metric_col].to_numpy(dtype=float)
            if len(vals_raw) == 0:
                per_method_display[method] = np.array([], dtype=float)
                outlier_points[method] = np.array([], dtype=float)
                centers.append(np.nan)
                interval_los.append(np.nan)
                interval_his.append(np.nan)
                continue

            tmp = pd.DataFrame({metric_col: vals_raw})
            vals, metric_display_name, display_label = _display_metric(tmp, metric_col)
            per_method_display[method] = vals
            c, lo, hi = _summary_stats(vals, interval)
            top = _top_outliers(vals, outlier_quantile, outlier_min_points)
            outlier_points[method] = top

            centers.append(c)
            interval_los.append(lo)
            interval_his.append(hi)
            all_for_ylim.extend([c, lo, hi])
            all_for_ylim.extend(top.tolist())

        centers_arr = np.asarray(centers, dtype=float)
        lo_arr = np.asarray(interval_los, dtype=float)
        hi_arr = np.asarray(interval_his, dtype=float)

        bars = ax.bar(
            x,
            centers_arr,
            color=[PALETTE.get(m, "#888888") for m in method_order],
            width=0.64,
            edgecolor="#333333",
            linewidth=0.7,
            alpha=0.92,
            zorder=2,
        )

        # Interval for central distribution (instead of all points)
        for i in range(len(method_order)):
            if not np.isfinite(lo_arr[i]) or not np.isfinite(hi_arr[i]):
                continue
            ax.vlines(x[i], lo_arr[i], hi_arr[i], color="#111111", linewidth=3.2, zorder=4)
            ax.hlines([lo_arr[i], hi_arr[i]], x[i] - 0.12, x[i] + 0.12, color="#111111", linewidth=1.6, zorder=4)

        # Only show high-end outliers
        for i, method in enumerate(method_order):
            pts = outlier_points[method]
            if len(pts) == 0:
                continue
            jit = np.linspace(-0.06, 0.06, len(pts)) if len(pts) > 1 else np.array([0.0])
            ax.scatter(np.full(len(pts), x[i]) + jit, pts, s=38, marker="o", color="#111111", alpha=0.9, zorder=5)

        pfn_vals = per_method_display.get("PFN", np.array([], dtype=float))
        y_for_stars = np.nanmax(np.asarray(all_for_ylim, dtype=float)) if all_for_ylim else 0.0
        y_star = y_for_stars + max(0.01, abs(y_for_stars) * 0.04)

        for i, method in enumerate(method_order):
            if method == "PFN":
                continue
            vals = per_method_display.get(method, np.array([], dtype=float))
            p = paired_ttest(pfn_vals, vals)
            st = star_from_pvalue(p)
            if st:
                ax.text(i, y_star, st, ha="center", va="bottom", fontsize=13, fontweight="bold")
            stats_payload["tests"].append(
                {
                    "metric": metric_col,
                    "comparison": f"PFN vs {method}",
                    "p_value": p,
                    "significance": st,
                }
            )

        y_label = display_label if display_label else y_label_default
        title_use = title
        if metric_col == "r2_top25" and y_label.startswith("-R2"):
            title_use = "Top-25% R2 (Transformed for Clarity)"

        force_zero = bool(metric_col == "r2_top25" and y_label.startswith("-R2"))
        _set_tight_ylim(ax, all_for_ylim + ([y_star] if np.isfinite(y_star) else []), y_pad_frac, force_zero_min=force_zero)

        ax.set_title(title_use)
        ax.set_xticks(x)
        ax.set_xticklabels(method_order, rotation=20, ha="right")
        ax.set_ylabel(y_label)
        ax.grid(axis="y", alpha=0.35)

    fig.suptitle(f"{dataset} | Panel D (Enhanced): Interval + Outlier View", y=1.03)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=280, bbox_inches="tight")
    plt.close(fig)

    out_stats.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Enhanced panel D plotting from existing cv_seed_metrics.csv")
    parser.add_argument("--input-root", type=Path, required=True, help="Folder containing AA/MAN subfolders with cv_seed_metrics.csv")
    parser.add_argument("--datasets", nargs="+", default=["AA", "MAN"])
    parser.add_argument("--interval", choices=["p10p90", "iqr"], default="p10p90")
    parser.add_argument("--outlier-quantile", type=float, default=0.90)
    parser.add_argument("--outlier-min-points", type=int, default=1)
    parser.add_argument("--y-pad-frac", type=float, default=0.08)
    parser.add_argument("--prefix", type=str, default="panel_D")
    parser.add_argument("--seed-csv-name", type=str, default="cv_seed_metrics.csv")
    parser.add_argument("--repeat-csv-name", type=str, default="cv_repeat_metrics.csv")
    args = parser.parse_args()

    apply_style()

    for ds in args.datasets:
        ds_dir = args.input_root / ds
        seed_csv = ds_dir / args.seed_csv_name
        repeat_csv = ds_dir / args.repeat_csv_name
        if seed_csv.exists():
            seed_df = pd.read_csv(seed_csv)
        elif repeat_csv.exists():
            repeat_df = pd.read_csv(repeat_csv)
            if "sigma" in repeat_df.columns:
                repeat_df = repeat_df[np.isclose(repeat_df["sigma"].astype(float), 0.0)].copy()
            if repeat_df.empty:
                raise ValueError(
                    f"{repeat_csv} exists but has no sigma=0 rows for Panel D plotting."
                )
            seed_df = repeat_df.rename(columns={"repeat": "seed"})
        else:
            raise FileNotFoundError(
                f"Missing both {seed_csv} and {repeat_csv}"
            )
        method_order = resolve_method_order(seed_df)

        out_dir = ds_dir
        pearson_png = out_dir / f"{args.prefix}_pearson_enhanced.png"
        pearson_stats = out_dir / f"{args.prefix}_pearson_enhanced_stats.json"
        r2_png = out_dir / f"{args.prefix}_r2_enhanced.png"
        r2_stats = out_dir / f"{args.prefix}_r2_enhanced_stats.json"

        plot_family(
            ds,
            seed_df,
            method_order,
            PEARSON_SPECS,
            pearson_png,
            pearson_stats,
            interval=args.interval,
            outlier_quantile=args.outlier_quantile,
            outlier_min_points=args.outlier_min_points,
            y_pad_frac=args.y_pad_frac,
        )
        plot_family(
            ds,
            seed_df,
            method_order,
            R2_SPECS,
            r2_png,
            r2_stats,
            interval=args.interval,
            outlier_quantile=args.outlier_quantile,
            outlier_min_points=args.outlier_min_points,
            y_pad_frac=args.y_pad_frac,
        )
        print(f"Saved enhanced Panel D plots for {ds} in {out_dir}")


if __name__ == "__main__":
    main()
