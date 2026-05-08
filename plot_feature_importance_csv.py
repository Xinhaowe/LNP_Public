#!/usr/bin/env python3
"""Plot feature importance CSVs (top-N horizontal bar charts)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd


def _load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"feature", "importance_mean"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} missing required columns: {sorted(required - set(df.columns))}")
    return df


def plot_csv(path: Path, output_dir: Path, top_n: int) -> Path:
    df = _load_csv(path).sort_values("importance_mean", ascending=False).head(top_n)
    if df.empty:
        raise ValueError(f"No rows found in {path}")

    fig_h = max(4.0, 0.35 * len(df))
    plt.figure(figsize=(10, fig_h))
    plt.barh(df["feature"][::-1], df["importance_mean"][::-1])
    plt.xlabel("Permutation importance (mean decrease in R2)")
    plt.title(f"Top {len(df)} features: {path.stem}")
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{path.stem}_top{len(df)}.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def collect_inputs(paths: List[Path]) -> List[Path]:
    csvs: List[Path] = []
    for p in paths:
        if p.is_dir():
            csvs.extend(sorted(p.glob("**/*feature_importance*.csv")))
        elif p.is_file():
            csvs.append(p)
    return csvs


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot feature importance CSVs.")
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="CSV files or directories to search for feature importance CSVs.",
    )
    parser.add_argument("--top-n", type=int, default=20, help="Number of top features to plot.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to save plots (default: alongside each CSV).",
    )
    args = parser.parse_args()

    csvs = collect_inputs(args.inputs)
    if not csvs:
        raise SystemExit("No CSVs found.")

    for csv_path in csvs:
        out_dir = args.output_dir or csv_path.parent
        out = plot_csv(csv_path, out_dir, args.top_n)
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
