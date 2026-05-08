#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def _pairwise_abs_diffs(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            out[f"abs_diff_{a}_vs_{b}"] = (out[a] - out[b]).abs()
    return out


def main() -> None:
    base = Path('/home/haowei/Lipid/New_attempt/log_compare/MAN_log10_3exp_pipeline/full_run_20260430_125930')
    out = base / 'analysis_substructure_change_across_models_20260504'
    out.mkdir(parents=True, exist_ok=True)

    files: Dict[str, Path] = {
        'exp1_man_only': base / 'exp1_man_only' / 'man_vlib_prediction' / 'man_vlib_predictions.csv',
        'exp2_aa_man_transfer': base / 'exp2_aa_man_transfer' / 'man_vlib_prediction' / 'man_vlib_predictions.csv',
        'exp3_aa64_man_transfer': base / 'exp3_aa64_man_transfer' / 'man_vlib_prediction' / 'man_vlib_predictions.csv',
    }

    key_cols = ['entry_id', 'product', 'ligand_group', 'head_group', 'tail_1', 'tail_2']

    merged = None
    for name, path in files.items():
        df = pd.read_csv(path)
        cols = key_cols + ['pred_log10']
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f'{path} missing columns: {missing}')
        part = df[cols].copy().rename(columns={'pred_log10': f'pred_{name}'})
        merged = part if merged is None else merged.merge(part, on=key_cols, how='inner')

    pred_cols = [c for c in merged.columns if c.startswith('pred_')]

    # Molecule-level change table
    mol = merged.copy()
    mol['pred_mean'] = mol[pred_cols].mean(axis=1)
    mol['pred_std'] = mol[pred_cols].std(axis=1)
    mol['pred_range_maxmin'] = mol[pred_cols].max(axis=1) - mol[pred_cols].min(axis=1)
    mol = _pairwise_abs_diffs(mol, pred_cols)
    mol = mol.sort_values('pred_range_maxmin', ascending=False)
    mol.to_csv(out / 'molecule_level_prediction_changes_ranked.csv', index=False)

    summary = {
        'n_rows_merged': int(len(merged)),
        'models': list(files.keys()),
        'components': {},
    }

    # Component-level ranking by change
    for comp in ['head_group', 'tail_1', 'tail_2']:
        grp = merged.groupby(comp)[pred_cols].agg(['mean', 'count'])
        mean_df = grp.xs('mean', axis=1, level=1).copy()
        count_df = grp.xs('count', axis=1, level=1).copy()

        # counts are same per model after inner-merge; keep first column as n_rows
        mean_df['n_rows'] = count_df.iloc[:, 0].astype(int)
        mean_df['mean_across_models'] = mean_df[pred_cols].mean(axis=1)
        mean_df['std_across_models'] = mean_df[pred_cols].std(axis=1)
        mean_df['change_range_maxmin'] = mean_df[pred_cols].max(axis=1) - mean_df[pred_cols].min(axis=1)

        # per-model rank by mean prediction (1=highest mean)
        for c in pred_cols:
            mean_df[f'rank_{c}'] = mean_df[c].rank(method='dense', ascending=False)
        rank_cols = [c for c in mean_df.columns if c.startswith('rank_')]
        mean_df['rank_range_maxmin'] = mean_df[rank_cols].max(axis=1) - mean_df[rank_cols].min(axis=1)
        mean_df['rank_std'] = mean_df[rank_cols].std(axis=1)

        # pairwise diffs among component means
        mean_df = _pairwise_abs_diffs(mean_df, pred_cols)

        ranked = mean_df.sort_values(['change_range_maxmin', 'std_across_models'], ascending=False).reset_index()
        ranked.to_csv(out / f'{comp}_changes_ranked.csv', index=False)

        top10 = ranked.head(10)
        top10.to_csv(out / f'{comp}_top10_biggest_changes.csv', index=False)

        summary['components'][comp] = {
            'n_unique_substructures': int(ranked[comp].nunique()),
            'top1_substructure': None if ranked.empty else str(ranked.iloc[0][comp]),
            'top1_change_range_maxmin': None if ranked.empty else float(ranked.iloc[0]['change_range_maxmin']),
            'top10_csv': str((out / f'{comp}_top10_biggest_changes.csv').resolve()),
            'ranked_csv': str((out / f'{comp}_changes_ranked.csv').resolve()),
        }

    # Compact combined top table
    rows = []
    for comp in ['head_group', 'tail_1', 'tail_2']:
        df = pd.read_csv(out / f'{comp}_top10_biggest_changes.csv')
        keep = [comp, 'n_rows', 'change_range_maxmin', 'std_across_models', 'mean_across_models'] + [c for c in df.columns if c.startswith('pred_')]
        take = [c for c in keep if c in df.columns]
        part = df[take].copy()
        part.insert(0, 'component', comp)
        rows.append(part)
    pd.concat(rows, ignore_index=True).to_csv(out / 'top10_changes_all_components.csv', index=False)

    with open(out / 'analysis_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print('Saved analysis to:', out)


if __name__ == '__main__':
    main()
