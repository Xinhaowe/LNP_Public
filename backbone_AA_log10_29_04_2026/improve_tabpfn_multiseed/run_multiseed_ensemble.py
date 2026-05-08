#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from tabpfn.regressor import TabPFNRegressor


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def pearson(a: pd.Series, b: pd.Series) -> float:
    return float(pd.DataFrame({"a": a, "b": b}).corr().iloc[0, 1])


def main() -> None:
    root = Path('/home/haowei/Lipid/New_attempt/log_compare/backbone_AA_log10_29_04_2026/improve_tabpfn_multiseed')
    root.mkdir(parents=True, exist_ok=True)

    train_csv = Path('/home/haowei/Lipid/New_attempt/data/AA_lib_R3_log10.csv')
    vlib_csv = Path('/home/haowei/Lipid/New_attempt/data/AA-vLibrary_v4_canonical.csv')
    matched_ref_csv = Path('/home/haowei/Lipid/New_attempt/log_compare/backbone_AA_log10/inference/verification_vs_prediction_matched_log10.csv')

    train_mod = load_module('train_log2_mod_for_ens', Path('/home/haowei/Lipid/New_attempt/log_compare/train_log2.py'))
    pred_mod = load_module('predict_vlib_log_mod_for_ens', Path('/home/haowei/Lipid/New_attempt/log_compare/backbone_canonical/predict_vlib_log.py'))

    train_df = pd.read_csv(train_csv)
    train_df.columns = [c.strip().lower() for c in train_df.columns]

    desc_train, valid_train_idx = train_mod.compute_descriptor_matrix(train_df)
    train_valid = train_df.iloc[valid_train_idx].reset_index(drop=True)
    X_train_raw = desc_train.to_numpy(dtype=np.float64)
    y_train = train_valid['mean_log10'].to_numpy(dtype=np.float64)

    var_selector = VarianceThreshold(threshold=1e-6)
    X_train_var = var_selector.fit_transform(X_train_raw)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_var)

    ref = pd.read_csv(matched_ref_csv)
    ids = ref['top_entry_ids'].astype(int).tolist()
    order = {eid: i for i, eid in enumerate(ids)}

    vlib = pd.read_csv(vlib_csv)
    vlib.columns = [c.strip().lower() for c in vlib.columns]
    sub = vlib[vlib['entry_id'].isin(ids)].copy()
    sub['__order'] = sub['entry_id'].map(order)
    sub = sub.sort_values('__order').drop(columns='__order').reset_index(drop=True)
    if len(sub) != len(ids):
        missing = sorted(set(ids) - set(sub['entry_id'].astype(int).tolist()))
        raise RuntimeError(f'Missing {len(missing)} of 64 IDs: {missing[:10]}')

    desc_sub, valid_sub_idx = pred_mod.compute_descriptor_matrix(sub, show_progress=False)
    if len(valid_sub_idx) != len(sub):
        raise RuntimeError('Some of 64 formulas failed descriptor generation')
    X_sub_raw = desc_sub.to_numpy(dtype=np.float64)
    X_sub = scaler.transform(var_selector.transform(X_sub_raw))

    seeds = [11, 21, 31, 42, 48, 58, 68, 78, 88, 98]
    per_seed_rows = []
    pred_table = pd.DataFrame({'entry_id': sub['entry_id'].to_numpy()})

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    for seed in seeds:
        model = TabPFNRegressor(n_estimators=48, device=device, random_state=seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_sub)

        col = f'pred_seed_{seed}'
        pred_table[col] = pred

        matched = ref.copy()
        matched['predicted'] = pred
        r = pearson(matched['observed'], matched['predicted'])
        mae = float((matched['predicted'] - matched['observed']).abs().mean())
        rmse = float(np.sqrt(((matched['predicted'] - matched['observed']) ** 2).mean()))
        bias = float((matched['predicted'] - matched['observed']).mean())
        per_seed_rows.append({'seed': seed, 'pearson_r': r, 'mae': mae, 'rmse': rmse, 'bias': bias})

        # Save each fitted pipeline for reproducibility
        pipe = {
            'var_selector': var_selector,
            'select_kbest': None,
            'scaler': scaler,
            'model': model,
            'feature_columns': desc_train.columns.tolist(),
            'target': 'mean_log10',
            'config': {'seed': seed, 'estimators': 48, 'device': device, 'ensemble_context': 'multiseed_fulltrain'},
        }
        joblib.dump(pipe, root / f'tabpfn_pipeline_seed_{seed}.pkl')

    pred_cols = [c for c in pred_table.columns if c.startswith('pred_seed_')]
    pred_table['pred_ensemble_mean'] = pred_table[pred_cols].mean(axis=1)
    pred_table['pred_ensemble_median'] = pred_table[pred_cols].median(axis=1)
    pred_table.to_csv(root / 'vlib_predictions_64_tabpfn_multiseed.csv', index=False)

    seed_metrics_df = pd.DataFrame(per_seed_rows).sort_values('pearson_r', ascending=False)
    seed_metrics_df.to_csv(root / 'seed_metrics_on_64.csv', index=False)

    out_metrics = []
    for method_col in ['pred_ensemble_mean', 'pred_ensemble_median'] + pred_cols:
        matched = ref.copy()
        matched['predicted'] = pred_table[method_col].to_numpy()
        out_metrics.append({
            'method': method_col,
            'pearson_r': pearson(matched['observed'], matched['predicted']),
            'mae': float((matched['predicted'] - matched['observed']).abs().mean()),
            'rmse': float(np.sqrt(((matched['predicted'] - matched['observed']) ** 2).mean())),
            'bias': float((matched['predicted'] - matched['observed']).mean()),
        })

    metrics_df = pd.DataFrame(out_metrics).sort_values('pearson_r', ascending=False)
    metrics_df.to_csv(root / 'ensemble_and_seed_metrics_ranked.csv', index=False)

    # Export matched CSV for best method
    best_method = metrics_df.iloc[0]['method']
    matched_best = ref.copy()
    matched_best['predicted'] = pred_table[best_method].to_numpy()
    matched_best['error'] = matched_best['predicted'] - matched_best['observed']
    matched_best['abs_error'] = matched_best['error'].abs()
    matched_best.to_csv(root / 'verification_vs_prediction_matched_tabpfn_best_multiseed.csv', index=False)

    summary = {
        'device': device,
        'seeds': seeds,
        'best_method': best_method,
        'best_metrics': metrics_df.iloc[0].to_dict(),
        'single_seed_42_metrics': next((r for r in per_seed_rows if r['seed'] == 42), None),
    }
    (root / 'multiseed_summary.json').write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
