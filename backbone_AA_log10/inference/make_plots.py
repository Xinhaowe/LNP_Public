#!/usr/bin/env python3
"""Generate inference and feature-importance plots from CSV outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PREDICTION_CANDIDATE_COLUMNS = (
    "pred_log10_normalization",
    "pred_log2_normalization",
    "pred_boxcox",
    "prediction",
    "pred",
)


def _resolve_existing(base: Path, preferred: Path, fallbacks: Iterable[Path]) -> Path:
    candidate = preferred if preferred.is_absolute() else (base / preferred)
    if candidate.exists():
        return candidate.resolve()
    for fallback in fallbacks:
        probe = fallback if fallback.is_absolute() else (base / fallback)
        if probe.exists():
            return probe.resolve()
    raise FileNotFoundError(f"Could not locate file: {preferred}")


def _prediction_column(df: pd.DataFrame) -> str:
    for col in PREDICTION_CANDIDATE_COLUMNS:
        if col in df.columns:
            return col
    raise ValueError(
        "Could not find prediction column. Tried: "
        + ", ".join(PREDICTION_CANDIDATE_COLUMNS)
    )


def _normalize(values: pd.Series) -> pd.Series:
    lo = float(values.min())
    hi = float(values.max())
    if hi <= lo:
        return pd.Series(np.ones(len(values)), index=values.index)
    return (values - lo) / (hi - lo)


def plot_feature_bar(df_imp: pd.DataFrame, out_path: Path, top_n: int) -> None:
    top = df_imp.sort_values("importance_mean", ascending=False).head(top_n)
    if top.empty:
        return
    plt.figure(figsize=(10, max(4, 0.35 * len(top))))
    plt.barh(top["feature"][::-1], top["importance_mean"][::-1], color="#4C72B0")
    plt.xlabel("Permutation importance (mean decrease in R2)")
    plt.title(f"Top {len(top)} features")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_feature_bubble(df_imp: pd.DataFrame, out_path: Path, top_n: int) -> None:
    top = df_imp.sort_values("importance_mean", ascending=False).head(top_n).reset_index(drop=True)
    if top.empty:
        return
    imp_norm = _normalize(top["importance_mean"])
    if "importance_std" in top.columns:
        std_norm = _normalize(top["importance_std"])
    else:
        std_norm = imp_norm
    sizes = 120 + 900 * std_norm.to_numpy()
    y_pos = np.arange(len(top))

    plt.figure(figsize=(11, max(5, 0.34 * len(top))))
    plt.scatter(
        top["importance_mean"],
        y_pos,
        s=sizes,
        c=imp_norm,
        cmap="Blues",
        alpha=0.85,
        edgecolors="black",
        linewidths=0.4,
    )
    plt.yticks(y_pos, top["feature"])
    plt.xlabel("Permutation importance (mean decrease in R2)")
    plt.ylabel("Feature")
    plt.title(f"Feature importance bubble plot (top {len(top)})")
    cbar = plt.colorbar()
    cbar.set_label("Relative importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_group_violin(df: pd.DataFrame, group_col: str, pred_col: str, out_path: Path) -> None:
    means = df.groupby(group_col)[pred_col].mean().sort_values(ascending=False)
    if means.empty:
        return
    order = means.index.tolist()
    values = [df[df[group_col] == name][pred_col] for name in order]

    plt.figure(figsize=(max(8, 0.35 * len(order)), 5))
    plt.violinplot(values, showmeans=True, showextrema=False)
    plt.xticks(range(1, len(order) + 1), order, rotation=50, ha="right")
    plt.ylabel(pred_col)
    plt.title(f"Prediction distribution by {group_col}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_head_tail_bubble(
    df: pd.DataFrame,
    head_col: str,
    tail_col: str,
    pred_col: str,
    out_path: Path,
    max_points: int,
) -> None:
    agg = df.groupby([head_col, tail_col])[pred_col].mean().reset_index()
    if agg.empty:
        return
    if max_points > 0 and len(agg) > max_points:
        agg = agg.nlargest(max_points, pred_col).copy()
    agg["norm"] = _normalize(agg[pred_col])
    sizes = 100 + 700 * agg["norm"].to_numpy()

    plt.figure(figsize=(12, 6))
    plt.scatter(
        agg[head_col],
        agg[tail_col],
        s=sizes,
        c=agg["norm"],
        cmap="Blues",
        alpha=0.8,
        edgecolors="black",
        linewidths=0.3,
    )
    plt.xticks(rotation=45, ha="right")
    plt.title("Head vs tail mean prediction")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_head_tail_heatmap(df: pd.DataFrame, head_col: str, tail_col: str, pred_col: str, out_path: Path) -> None:
    pivot = df.pivot_table(index=tail_col, columns=head_col, values=pred_col, aggfunc="mean")
    if pivot.empty:
        return
    plt.figure(figsize=(max(10, 0.25 * len(pivot.columns)), max(6, 0.22 * len(pivot.index))))
    im = plt.imshow(pivot.to_numpy(), aspect="auto", cmap="Blues")
    x_ticks = range(len(pivot.columns))
    y_ticks = range(len(pivot.index))
    plt.xticks(x_ticks, pivot.columns, rotation=50, ha="right", fontsize=7)
    plt.yticks(y_ticks, pivot.index, fontsize=7)
    plt.xlabel("Head group")
    plt.ylabel("Tail_1")
    plt.title("Head-tail mean prediction heatmap")
    cbar = plt.colorbar(im)
    cbar.set_label(pred_col)
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def _safe_name(value: str) -> str:
    keep = []
    for ch in value:
        if ch.isalnum() or ch in ("_", "-", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)[:80]


def plot_heatmaps_by_tail2(
    df: pd.DataFrame,
    head_col: str,
    tail1_col: str,
    tail2_col: str,
    pred_col: str,
    out_dir: Path,
    max_tail2: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = df[tail2_col].value_counts().index.tolist()
    if max_tail2 > 0:
        order = order[:max_tail2]

    for tail2_value in order:
        sub = df[df[tail2_col] == tail2_value]
        pivot = sub.pivot_table(index=tail1_col, columns=head_col, values=pred_col, aggfunc="mean")
        if pivot.empty:
            continue
        plt.figure(figsize=(max(9, 0.23 * len(pivot.columns)), max(5, 0.22 * len(pivot.index))))
        im = plt.imshow(pivot.to_numpy(), aspect="auto", cmap="Blues")
        plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=50, ha="right", fontsize=7)
        plt.yticks(range(len(pivot.index)), pivot.index, fontsize=7)
        plt.xlabel("Head group")
        plt.ylabel("Tail_1")
        plt.title(f"Heatmap for {tail2_col}={tail2_value}")
        cbar = plt.colorbar(im)
        cbar.set_label(pred_col)
        plt.tight_layout()
        plt.savefig(out_dir / f"heatmap_{tail2_col}_{_safe_name(str(tail2_value))}.png", dpi=230)
        plt.close()


def plot_prediction_hist(df: pd.DataFrame, pred_col: str, out_path: Path) -> None:
    plt.figure(figsize=(8, 4))
    plt.hist(df[pred_col], bins=60, color="#4C72B0", alpha=0.85)
    plt.xlabel(pred_col)
    plt.ylabel("Count")
    plt.title("Prediction distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def plot_head_tail_network(df: pd.DataFrame, head_col: str, tail_col: str, pred_col: str, out_path: Path) -> None:
    try:
        import networkx as nx
    except Exception as exc:  # pragma: no cover
        print(f"Skipping network plot (networkx unavailable): {exc}")
        return

    head_means = df.groupby(head_col)[pred_col].mean()
    tail_means = df.groupby(tail_col)[pred_col].mean()
    edges = df.groupby([head_col, tail_col])[pred_col].mean().reset_index()

    graph = nx.Graph()
    for head, val in head_means.items():
        graph.add_node(f"H:{head}", weight=float(val))
    for tail, val in tail_means.items():
        graph.add_node(f"T:{tail}", weight=float(val))
    for _, row in edges.iterrows():
        graph.add_edge(f"H:{row[head_col]}", f"T:{row[tail_col]}", weight=float(row[pred_col]))

    pos = nx.spring_layout(graph, seed=42, weight="weight", k=0.7)
    node_weights = [graph.nodes[node]["weight"] for node in graph.nodes]
    plt.figure(figsize=(11, 8))
    nx.draw(
        graph,
        pos,
        with_labels=True,
        node_size=320,
        node_color=node_weights,
        cmap="Blues",
        edge_color="#888888",
        alpha=0.85,
        font_size=7,
    )
    plt.title("Head-tail co-occurrence network")
    plt.tight_layout()
    plt.savefig(out_path, dpi=250)
    plt.close()


def _short_ids(values: pd.Series, prefix: str) -> dict[str, str]:
    unique = sorted(values.astype(str).unique())
    return {name: f"{prefix}_{idx+1}" for idx, name in enumerate(unique)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Make inference and feature-importance plots.")
    parser.add_argument("--predictions", type=Path, default=Path("vlib_predictions_log10_canonical_v4.csv"))
    parser.add_argument(
        "--importance-csv",
        type=Path,
        default=Path("../feature_importance/tabpfn_feature_importance2.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--top-percent", type=float, default=1.0, help="Use top fraction for inference plots.")
    parser.add_argument("--top-n-features", type=int, default=30)
    parser.add_argument("--max-head-tail-bubbles", type=int, default=300)
    parser.add_argument("--max-tail2-heatmaps", type=int, default=12)
    parser.add_argument("--skip-inference-plots", action="store_true")
    parser.add_argument("--skip-importance-plots", action="store_true")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    out_dir = (base / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    preds_path = _resolve_existing(
        base,
        args.predictions,
        (
            Path("vlib_predictions_log10_canonical_v4.csv"),
            Path("vlib_predictions_log2_canonical_v4.csv"),
            Path("vlib_predictions_log2_canonical.csv"),
        ),
    )
    df = pd.read_csv(preds_path)
    pred_col = _prediction_column(df)

    required_inference_cols = {"head_group", "tail_1", "tail_2", pred_col}
    missing_inference = required_inference_cols - set(df.columns)
    if missing_inference:
        raise ValueError(f"Prediction CSV missing columns: {sorted(missing_inference)}")

    if not args.skip_inference_plots:
        top_pct = max(0.0, min(1.0, args.top_percent))
        if top_pct < 1.0:
            threshold = df[pred_col].quantile(1 - top_pct)
            df_plot = df[df[pred_col] >= threshold].reset_index(drop=True)
            print(f"Using top {top_pct*100:.1f}% predictions (n={len(df_plot)}).")
        else:
            df_plot = df.copy()

        head_ids = _short_ids(df_plot["head_group"], "head")
        tail1_ids = _short_ids(df_plot["tail_1"], "tail1")
        tail2_ids = _short_ids(df_plot["tail_2"], "tail2")
        df_plot["head_id"] = df_plot["head_group"].astype(str).map(head_ids)
        df_plot["tail1_id"] = df_plot["tail_1"].astype(str).map(tail1_ids)
        df_plot["tail2_id"] = df_plot["tail_2"].astype(str).map(tail2_ids)

        plot_group_violin(df_plot, "head_id", pred_col, out_dir / "head_violin.png")
        plot_group_violin(df_plot, "tail1_id", pred_col, out_dir / "tail1_violin.png")
        plot_head_tail_bubble(
            df_plot,
            "head_id",
            "tail1_id",
            pred_col,
            out_dir / "head_tail_bubble.png",
            args.max_head_tail_bubbles,
        )
        plot_head_tail_heatmap(df_plot, "head_id", "tail1_id", pred_col, out_dir / "head_tail_heatmap.png")
        plot_heatmaps_by_tail2(
            df_plot,
            "head_id",
            "tail1_id",
            "tail2_id",
            pred_col,
            out_dir / "heatmaps",
            args.max_tail2_heatmaps,
        )
        plot_prediction_hist(df_plot, pred_col, out_dir / "prediction_hist.png")
        plot_head_tail_network(df_plot, "head_id", "tail1_id", pred_col, out_dir / "head_tail_network.png")

    if not args.skip_importance_plots:
        imp_path = _resolve_existing(
            base,
            args.importance_csv,
            (
                Path("../feature_importance/tabpfn_feature_importance2.csv"),
                Path("../feature_importance/tabpfn_feature_importance.csv"),
            ),
        )
        df_imp = pd.read_csv(imp_path)
        required_importance_cols = {"feature", "importance_mean"}
        missing_importance = required_importance_cols - set(df_imp.columns)
        if missing_importance:
            raise ValueError(f"Importance CSV missing columns: {sorted(missing_importance)}")
        plot_feature_bar(df_imp, out_dir / "feature_importance_bar.png", args.top_n_features)
        plot_feature_bubble(df_imp, out_dir / "feature_importance_bubble.png", args.top_n_features)


if __name__ == "__main__":
    main()
