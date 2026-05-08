#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def run(cmd: list[str]) -> None:
    print('\n[RUN]', ' '.join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Run 3 MAN-log10 PFN experiments + MAN-vLib prediction/selection.')
    p.add_argument('--output-root', type=Path, required=True)

    p.add_argument('--aa-data', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/AA_lib_R3_log10.csv'))
    p.add_argument('--man-data', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/input_MAN_R1_log10_canonical.csv'))
    p.add_argument('--man-vlib', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/Man-vLibrary_canonical.csv'))
    p.add_argument('--aa-vlib', type=Path, default=Path('/home/haowei/Lipid/New_attempt/data/AA-vLibrary_v4_canonical.csv'))
    p.add_argument('--verification-matched', type=Path, default=Path('/home/haowei/Lipid/New_attempt/log_compare/backbone_AA_log10/inference/verification_vs_prediction_matched_log10.csv'))

    p.add_argument('--device', type=str, default='cuda', choices=['cpu', 'cuda'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-seeds', type=int, default=10, help='Number of consecutive seeds to run starting at --seed.')
    p.add_argument('--seeds', type=int, nargs='+', default=None, help='Explicit seed list (overrides --seed/--num-seeds).')
    p.add_argument('--estimators', type=int, default=48)
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--stratify-bins', type=int, default=10)
    p.add_argument('--topk', type=int, default=0)

    p.add_argument('--select-percent', type=float, default=0.14)
    p.add_argument('--prediction-limit', type=int, default=None, help='Optional vLib row limit for debugging/full control')

    p.add_argument('--smoke', action='store_true')
    return p.parse_args()


def _seed_list(args: argparse.Namespace) -> List[int]:
    if args.seeds:
        return [int(s) for s in args.seeds]
    return list(range(int(args.seed), int(args.seed) + int(args.num_seeds)))


def _read_cv_metrics(seed_out_dir: Path) -> Dict[str, float]:
    m = json.loads((seed_out_dir / 'result' / 'metrics.json').read_text())
    return {
        'cv_r2': float(m['cv_average']['r2']),
        'cv_rmse': float(m['cv_average']['rmse']),
        'cv_mae': float(m['cv_average']['mae']),
    }


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=True)

    py = sys.executable

    # 0) Prepare AA+64 and normalized MAN-vLib
    prep_out = out / 'data_prep'
    prep_cmd = [
        py,
        str(script_dir / 'prepare_datasets.py'),
        '--aa-data', str(args.aa_data),
        '--aa-vlib', str(args.aa_vlib),
        '--verification-matched', str(args.verification_matched),
        '--man-vlib', str(args.man_vlib),
        '--output-dir', str(prep_out),
    ]
    if args.smoke:
        prep_cmd.append('--smoke')
    run(prep_cmd)

    aa_plus64_path = prep_out / 'AA_lib_R3_log10_plus_verified64.csv'
    man_vlib_norm_path = prep_out / 'Man-vLibrary_canonical_normalized.csv'

    # If smoke: create reduced train files so full scripts run quickly.
    aa_train_path = args.aa_data.resolve()
    man_train_path = args.man_data.resolve()
    if args.smoke:
        smoke_dir = out / 'smoke_train_data'
        smoke_dir.mkdir(parents=True, exist_ok=True)
        aa_df = pd.read_csv(aa_train_path).head(40)
        man_df = pd.read_csv(man_train_path).head(40)
        aa_train_path = smoke_dir / 'AA_lib_R3_log10_smoke.csv'
        man_train_path = smoke_dir / 'input_MAN_R1_log10_canonical_smoke.csv'
        aa_df.to_csv(aa_train_path, index=False)
        man_df.to_csv(man_train_path, index=False)

    folds = 2 if args.smoke else args.folds
    strat_bins = 3 if args.smoke else args.stratify_bins
    estimators = 8 if args.smoke else args.estimators
    pred_limit = 1200 if args.smoke and args.prediction_limit is None else args.prediction_limit

    seeds = _seed_list(args)
    exps = {
        'exp1_man_only': out / 'exp1_man_only',
        'exp2_aa_man_transfer': out / 'exp2_aa_man_transfer',
        'exp3_aa64_man_transfer': out / 'exp3_aa64_man_transfer',
    }
    for exp_dir in exps.values():
        exp_dir.mkdir(parents=True, exist_ok=True)

    # 1-3) Train all experiments across all seeds and pick the best seed per experiment
    best_seed_map: Dict[str, int] = {}
    best_seed_dir_map: Dict[str, Path] = {}
    all_seed_rows: List[Dict[str, object]] = []

    for name, exp_dir in exps.items():
        seed_rows: List[Dict[str, object]] = []
        for seed in seeds:
            seed_out = exp_dir / 'seed_runs' / f'seed_{seed}'
            if name == 'exp1_man_only':
                cmd = [
                    py,
                    '/home/haowei/Lipid/New_attempt/log_compare/backbone/backbone_MAN/train_log10.py',
                    '--data', str(man_train_path),
                    '--target', 'log10',
                    '--output-dir', str(seed_out),
                    '--seed', str(seed),
                    '--estimators', str(estimators),
                    '--device', args.device,
                    '--folds', str(folds),
                    '--stratify-bins', str(strat_bins),
                    '--topk', str(args.topk),
                ]
            elif name == 'exp2_aa_man_transfer':
                cmd = [
                    py,
                    '/home/haowei/Lipid/New_attempt/log_compare/transfer_MAN/train_transfer.py',
                    '--canonical-data', str(aa_train_path),
                    '--canonical-target', 'Mean_Log10',
                    '--man-data', str(man_train_path),
                    '--man-target', 'log10',
                    '--output-dir', str(seed_out),
                    '--weights', '1.0', '2.0', '3.0',
                    '--weight-search', 'grid',
                    '--cv-on', 'man',
                    '--seed', str(seed),
                    '--estimators', str(estimators),
                    '--device', args.device,
                    '--folds', str(folds),
                    '--stratify-bins', str(strat_bins),
                    '--topk', str(args.topk),
                ]
            else:
                cmd = [
                    py,
                    '/home/haowei/Lipid/New_attempt/log_compare/transfer_MAN/train_transfer.py',
                    '--canonical-data', str(aa_plus64_path),
                    '--canonical-target', 'Mean_Log10',
                    '--man-data', str(man_train_path),
                    '--man-target', 'log10',
                    '--output-dir', str(seed_out),
                    '--weights', '1.0', '2.0', '3.0',
                    '--weight-search', 'grid',
                    '--cv-on', 'man',
                    '--seed', str(seed),
                    '--estimators', str(estimators),
                    '--device', args.device,
                    '--folds', str(folds),
                    '--stratify-bins', str(strat_bins),
                    '--topk', str(args.topk),
                ]
            run(cmd)

            mm = _read_cv_metrics(seed_out)
            row = {'experiment': name, 'seed': seed, **mm}
            seed_rows.append(row)
            all_seed_rows.append(row)

        seed_df = pd.DataFrame(seed_rows).sort_values('cv_r2', ascending=False)
        seed_df.to_csv(exp_dir / 'seed_training_metrics.csv', index=False)
        best = seed_df.iloc[0]
        best_seed = int(best['seed'])
        best_seed_dir = exp_dir / 'seed_runs' / f'seed_{best_seed}'
        best_seed_map[name] = best_seed
        best_seed_dir_map[name] = best_seed_dir

        best_meta = {
            'best_seed': best_seed,
            'best_cv_r2': float(best['cv_r2']),
            'best_cv_rmse': float(best['cv_rmse']),
            'best_cv_mae': float(best['cv_mae']),
            'seed_count': int(len(seed_df)),
            'all_seeds': seeds,
        }
        (exp_dir / 'best_seed_summary.json').write_text(json.dumps(best_meta, indent=2))

    # 4) Predict MAN-vLib + selection for each experiment
    for name, exp_dir in exps.items():
        pred_out = exp_dir / 'man_vlib_prediction'
        pipe_path = best_seed_dir_map[name] / 'models' / 'tabpfn_pipeline.pkl'

        pred_cmd = [
            py,
            str(script_dir / 'predict_with_pipeline.py'),
            '--data', str(man_vlib_norm_path),
            '--pipeline', str(pipe_path),
            '--output-dir', str(pred_out),
            '--pred-col', 'pred_log10',
            '--device', args.device,
        ]
        if pred_limit is not None:
            pred_cmd += ['--limit', str(pred_limit)]
        run(pred_cmd)

        sel_out_csv = pred_out / 'man_vlib_top_selection.csv'
        sel_sum_json = pred_out / 'man_vlib_top_selection_summary.json'
        run([
            py,
            str(script_dir / 'select_top_combinations_staged.py'),
            '--predictions', str(pred_out / 'man_vlib_predictions.csv'),
            '--pred-col', 'pred_log10',
            '--percent', str(args.select_percent),
            '--output-csv', str(sel_out_csv),
            '--summary-json', str(sel_sum_json),
        ])

    # 5) Aggregate summary table
    rows = []
    for name, exp_dir in exps.items():
        best_seed = best_seed_map[name]
        m = json.loads((best_seed_dir_map[name] / 'result' / 'metrics.json').read_text())
        sel = json.loads((exp_dir / 'man_vlib_prediction' / 'man_vlib_top_selection_summary.json').read_text())
        rows.append({
            'experiment': name,
            'best_seed': best_seed,
            'cv_r2': m['cv_average']['r2'],
            'cv_rmse': m['cv_average']['rmse'],
            'cv_mae': m['cv_average']['mae'],
            'selected_rows': sel['kept_rows'],
            'top_heads_count': sel['top_heads_count'],
            'top_tail1_count': sel['top_tail1_count'],
            'top_tail2_count': sel['top_tail2_count'],
        })

    comp = pd.DataFrame(rows).sort_values('cv_r2', ascending=False)
    comp_path = out / 'comparison_summary.csv'
    comp.to_csv(comp_path, index=False)
    pd.DataFrame(all_seed_rows).sort_values(['experiment', 'cv_r2'], ascending=[True, False]).to_csv(
        out / 'all_seed_training_metrics.csv', index=False
    )

    report = {
        'output_root': str(out),
        'comparison_csv': str(comp_path),
        'all_seed_training_metrics_csv': str(out / 'all_seed_training_metrics.csv'),
        'smoke': bool(args.smoke),
        'device': args.device,
        'prediction_limit': pred_limit,
        'seeds': seeds,
        'best_seed_map': best_seed_map,
    }
    (out / 'run_report.json').write_text(json.dumps(report, indent=2))

    print('\n=== DONE ===')
    print(comp.to_string(index=False))
    print('\nReport:', json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
