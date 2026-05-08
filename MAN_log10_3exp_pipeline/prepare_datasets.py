#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Prepare AA+64 and normalized MAN vLib datasets.')
    p.add_argument('--aa-data', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/AA_lib_R3_log10.csv'))
    p.add_argument('--aa-vlib', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/AA-vLibrary_v4_canonical.csv'))
    p.add_argument('--verification-matched', type=Path, default=Path('/home/haowei/Lipid/New_attempt/log_compare/backbone_AA_log10/inference/verification_vs_prediction_matched_log10.csv'))
    p.add_argument('--man-vlib', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/Man-vLibrary_canonical.csv'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-aa-n', type=int, default=40)
    p.add_argument('--smoke-man-n', type=int, default=40)
    p.add_argument('--smoke-add64-n', type=int, default=8)
    p.add_argument('--smoke-vlib-n', type=int, default=1200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    aa = pd.read_csv(args.aa_data)
    vlib_aa = pd.read_csv(args.aa_vlib)
    matched = pd.read_csv(args.verification_matched)
    man_vlib = pd.read_csv(args.man_vlib)

    # Build AA + verified64 dataset (target Mean_Log10 <- observed)
    ids = matched['top_entry_ids'].astype(int).tolist()
    add64 = vlib_aa[vlib_aa['entry_id'].isin(ids)].copy()
    add64 = add64.merge(
        matched[['top_entry_ids', 'observed']].rename(columns={'top_entry_ids': 'entry_id'}),
        on='entry_id',
        how='left',
        validate='1:1',
    )
    add64 = add64.rename(columns={'observed': 'Mean_Log10'})

    # Align columns to AA training table schema.
    aa_cols = aa.columns.tolist()
    for c in aa_cols:
        if c not in add64.columns:
            add64[c] = pd.NA
    add64 = add64[aa_cols].copy()

    if args.smoke:
        aa = aa.head(args.smoke_aa_n).copy()
        add64 = add64.head(args.smoke_add64_n).copy()

    aa_plus64 = pd.concat([aa, add64], ignore_index=True)

    # Normalize MAN vLib columns for prediction scripts.
    man_norm = man_vlib.rename(
        columns={
            'Products': 'product',
            'ligand': 'ligand_group',
            'head': 'head_group',
            'Tail 1': 'tail_1',
            'Tail 2': 'tail_2',
        }
    ).copy()
    required = ['ligand_group', 'head_group', 'tail_1', 'tail_2', 'product']
    missing = [c for c in required if c not in man_norm.columns]
    if missing:
        raise ValueError(f'MAN vLib missing required columns after rename: {missing}')

    man_norm.insert(0, 'entry_id', range(1, len(man_norm) + 1))
    if args.smoke:
        man_norm = man_norm.head(args.smoke_vlib_n).copy()

    aa_plus64_path = out / 'AA_lib_R3_log10_plus_verified64.csv'
    man_norm_path = out / 'Man-vLibrary_canonical_normalized.csv'

    aa_plus64.to_csv(aa_plus64_path, index=False)
    man_norm.to_csv(man_norm_path, index=False)

    report = {
        'aa_rows': int(len(aa)),
        'added64_rows': int(len(add64)),
        'aa_plus64_rows': int(len(aa_plus64)),
        'man_vlib_rows': int(len(man_norm)),
        'smoke': bool(args.smoke),
        'outputs': {
            'aa_plus64': str(aa_plus64_path),
            'man_vlib_normalized': str(man_norm_path),
        },
    }
    (out / 'prepare_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
