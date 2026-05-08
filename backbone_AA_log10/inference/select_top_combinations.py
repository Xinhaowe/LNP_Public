#!/usr/bin/env python3
"""Select top head/tail combinations from TabPFN vLib predictions (canonical data).

Steps (all percentages are configurable, default 10%):
1) Drop the expensive head motif from consideration.
2) Rank heads by mean predicted value and keep the top N% (at least 1).
3) Within those rows, rank tail_1 groups and keep the top N%.
4) Within the remaining rows, rank tail_2 groups and keep the top N%.
Saves the filtered rows plus a small JSON summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

EXPENSIVE_HEADS = {
    "NCCCN1CCN(CCCNCCCN)CC1",
    "CCN(CCCN)CCCN",
    "NCCCNCCN1CCN(CCCN)CC1",
}
EXPENSIVE_TAIL2 = {
    "[C-]#[N+]CCCCCCCCCC=C",
    "[C-]#[N+]CCCCCCCCCCC=C",
    "[C-]#[N+]CCCCCCC=C",
    "[C-]#[N+]CCCOCCCCCCCCCCCC",
    "[C-]#[N+]CCCCCCCCC=C",
    "[C-]#[N+]CCCCCCCC/C=C/C/C=C/CCCCC",
    "[C-]#[N+]CCCCCCCC/C=C/C/C=C/C/C=C/CC",
}


def top_percent(values, pct: float) -> list[str]:
    """Return the top pct (0-1) categories by mean score; always at least 1."""
    grouped = values.groupby(level=0).mean()
    k = max(1, int(len(grouped) * pct))
    return grouped.sort_values(ascending=False).head(k).index.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select top head/tail combinations from vLib predictions."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("vlib_predictions_log10_canonical_v4.csv"),
        help="CSV with columns head_group, tail_1, tail_2, pred_log10_normalization",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("vlib_top10_combination_selection_canonical_v4_log10.csv"),
        help="Filtered combinations CSV output",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=Path("vlib_top10_combination_selection_summary_v4_log10.json"),
        help="Summary statistics output",
    )
    parser.add_argument("--percent", type=float, default=0.14, help="Fraction to keep at each stage (0-1)")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    required = {"head_group", "tail_1", "tail_2", "pred_log10_normalization"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Drop the expensive heads/tails from consideration up front
    df = df[~df["head_group"].isin(EXPENSIVE_HEADS)].copy()
    df = df[~df["tail_2"].isin(EXPENSIVE_TAIL2)].copy()

    # Top heads
    head_means = df.set_index("head_group")["pred_log10_normalization"]
    top_heads = top_percent(head_means, args.percent)
    df_head = df[df["head_group"].isin(top_heads)].copy()

    # Top tail_1 within selected heads
    tail1_means = df_head.set_index("tail_1")["pred_log10_normalization"]
    top_tail1 = top_percent(tail1_means, args.percent)
    df_tail1 = df_head[df_head["tail_1"].isin(top_tail1)].copy()

    # Top tail_2 within remaining rows
    tail2_means = df_tail1.set_index("tail_2")["pred_log10_normalization"]
    top_tail2 = top_percent(tail2_means, args.percent)
    df_tail2 = df_tail1[df_tail1["tail_2"].isin(top_tail2)].copy()

    df_tail2.to_csv(args.output_csv, index=False)

    summary = {
        "input_rows": int(len(df)),
        "top_heads_count": len(top_heads),
        "top_tail1_count": len(top_tail1),
        "top_tail2_count": len(top_tail2),
        "kept_rows": int(len(df_tail2)),
        "top_heads": top_heads,
        "top_tail1": top_tail1,
        "top_tail2": top_tail2,
        "percent": args.percent,
        "excluded_heads": sorted(EXPENSIVE_HEADS),
        "excluded_tail2": sorted(EXPENSIVE_TAIL2),
    }
    args.summary_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved {len(df_tail2)} rows to {args.output_csv}")
    print(f"Summary -> {args.summary_json}")


if __name__ == "__main__":
    main()
