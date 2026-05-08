#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def top_percent(values: pd.Series, pct: float) -> list[str]:
    grouped = values.groupby(level=0).mean()
    k = max(1, int(len(grouped) * pct))
    return grouped.sort_values(ascending=False).head(k).index.tolist()


def parse_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    if not path.exists():
        return set()
    vals = [x.strip() for x in path.read_text().splitlines() if x.strip()]
    return set(vals)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Stage-wise top selection by head, tail_1, tail_2.')
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--pred-col', type=str, default='pred_log10')
    p.add_argument('--percent', type=float, default=0.14)
    p.add_argument('--exclude-heads-file', type=Path, default=None)
    p.add_argument('--exclude-tail2-file', type=Path, default=None)
    p.add_argument('--output-csv', type=Path, required=True)
    p.add_argument('--summary-json', type=Path, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions)
    req = {'head_group', 'tail_1', 'tail_2', args.pred_col}
    miss = req - set(df.columns)
    if miss:
        raise ValueError(f'Missing required columns: {sorted(miss)}')

    excl_heads = parse_list(args.exclude_heads_file)
    excl_tail2 = parse_list(args.exclude_tail2_file)

    if excl_heads:
        df = df[~df['head_group'].isin(excl_heads)].copy()
    if excl_tail2:
        df = df[~df['tail_2'].isin(excl_tail2)].copy()

    head_means = df.set_index('head_group')[args.pred_col]
    top_heads = top_percent(head_means, args.percent)
    df_head = df[df['head_group'].isin(top_heads)].copy()

    tail1_means = df_head.set_index('tail_1')[args.pred_col]
    top_tail1 = top_percent(tail1_means, args.percent)
    df_tail1 = df_head[df_head['tail_1'].isin(top_tail1)].copy()

    tail2_means = df_tail1.set_index('tail_2')[args.pred_col]
    top_tail2 = top_percent(tail2_means, args.percent)
    df_final = df_tail1[df_tail1['tail_2'].isin(top_tail2)].copy()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(args.output_csv, index=False)

    summary = {
        'input_rows': int(len(df)),
        'kept_rows': int(len(df_final)),
        'percent': float(args.percent),
        'pred_col': args.pred_col,
        'top_heads_count': int(len(top_heads)),
        'top_tail1_count': int(len(top_tail1)),
        'top_tail2_count': int(len(top_tail2)),
        'top_heads': top_heads,
        'top_tail1': top_tail1,
        'top_tail2': top_tail2,
        'excluded_heads_count': int(len(excl_heads)),
        'excluded_tail2_count': int(len(excl_tail2)),
    }
    args.summary_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
