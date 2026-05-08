#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from tqdm import tqdm

PRODUCT_DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]
PRODUCT_DESCRIPTOR_CALC = MolecularDescriptorCalculator(PRODUCT_DESCRIPTOR_NAMES)
BASIC_DESCRIPTOR_FUNCS = [
    ('MolWt', Descriptors.MolWt),
    ('MolLogP', Descriptors.MolLogP),
    ('TPSA', Descriptors.TPSA),
    ('NumHAcceptors', Descriptors.NumHAcceptors),
    ('NumHDonors', Descriptors.NumHDonors),
    ('NumRotatableBonds', Descriptors.NumRotatableBonds),
    ('RingCount', Descriptors.RingCount),
    ('FractionCSP3', Descriptors.FractionCSP3),
    ('HeavyAtomCount', Descriptors.HeavyAtomCount),
]
COMPONENT_COLUMNS = ['ligand_group', 'head_group', 'tail_1', 'tail_2']


def _product_descriptors(smiles: str) -> np.ndarray | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        values = PRODUCT_DESCRIPTOR_CALC.CalcDescriptors(mol)
    except Exception:
        return None
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def _basic_descriptors(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(len(BASIC_DESCRIPTOR_FUNCS), dtype=np.float64)
    vals = []
    for _, func in BASIC_DESCRIPTOR_FUNCS:
        try:
            vals.append(float(func(mol)))
        except Exception:
            vals.append(0.0)
    arr = np.asarray(vals, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def compute_descriptor_matrix(df: pd.DataFrame, show_progress: bool = False) -> Tuple[pd.DataFrame, List[int]]:
    records: List[np.ndarray] = []
    valid_indices: List[int] = []
    iterator = enumerate(df['product'].tolist())
    if show_progress:
        iterator = tqdm(iterator, total=len(df), desc='RDKit descriptors', leave=False)
    for idx, smi in iterator:
        prod = _product_descriptors(smi)
        if prod is None:
            continue
        comp = [_basic_descriptors(df.iloc[idx][col]) for col in COMPONENT_COLUMNS]
        records.append(np.concatenate([prod] + comp))
        valid_indices.append(idx)

    descriptor_names = [f'prod_desc_{name}' for name in PRODUCT_DESCRIPTOR_NAMES]
    component_names: List[str] = []
    for col in COMPONENT_COLUMNS:
        component_names.extend([f'{col}_{name}' for name, _ in BASIC_DESCRIPTOR_FUNCS])
    columns = descriptor_names + component_names

    out = pd.DataFrame(records, columns=columns, dtype=np.float64)
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out.fillna(out.mean(), inplace=True)
    out.fillna(0.0, inplace=True)
    return out, valid_indices


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Predict with saved TabPFN pipeline on normalized vLib CSV.')
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--pipeline', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--pred-col', type=str, default='pred_log10')
    p.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    p.add_argument('--chunk-size', type=int, default=5000)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--limit', type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    df.columns = [c.strip().lower() for c in df.columns]
    req = COMPONENT_COLUMNS + ['product']
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f'Missing columns in input: {miss}')

    if args.limit is not None:
        df = df.head(args.limit).copy()

    import torch

    original_torch_load = torch.load

    def cpu_load(*load_args, **load_kwargs):
        if 'map_location' not in load_kwargs:
            load_kwargs['map_location'] = torch.device('cpu')
        return original_torch_load(*load_args, **load_kwargs)

    torch.load = cpu_load
    try:
        pipeline: Dict[str, object] = joblib.load(args.pipeline)
    finally:
        torch.load = original_torch_load

    var_selector = pipeline['var_selector']
    skb = pipeline['select_kbest']
    scaler = pipeline['scaler']
    model = pipeline['model']
    feature_columns = pipeline['feature_columns']

    preferred_device = args.device
    if preferred_device == 'auto':
        preferred_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if preferred_device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but no GPU available.')

    torch_device = torch.device(preferred_device)
    model.device = preferred_device
    model.devices_ = (torch_device,)
    model.use_autocast_ = preferred_device == 'cuda'
    model.model_.to(torch_device)
    if getattr(model, 'executor_', None) is not None:
        model.executor_.model = model.executor_.model.to(torch_device)

    results: List[pd.DataFrame] = []
    invalid_total = 0

    for start in tqdm(range(0, len(df), args.chunk_size), desc='Inference', unit='chunk'):
        batch = df.iloc[start:start + args.chunk_size].reset_index(drop=True)
        desc, valid_idx = compute_descriptor_matrix(batch, show_progress=False)
        if not valid_idx:
            invalid_total += len(batch)
            continue
        invalid_total += len(batch) - len(valid_idx)

        batch_valid = batch.iloc[valid_idx].reset_index(drop=True)
        desc = desc.reindex(columns=feature_columns, fill_value=0.0)

        X_var = var_selector.transform(desc.to_numpy(dtype=np.float64))
        X_sel = skb.transform(X_var) if skb is not None else X_var
        X_scaled = scaler.transform(X_sel)

        pred_list: List[np.ndarray] = []
        for b0 in range(0, X_scaled.shape[0], args.batch_size):
            b1 = b0 + args.batch_size
            pred_list.append(model.predict(X_scaled[b0:b1]))
        preds = np.concatenate(pred_list, axis=0)

        chunk_out = batch_valid.copy()
        chunk_out[args.pred_col] = preds
        results.append(chunk_out)

    if not results:
        raise RuntimeError('No valid molecules were predicted.')

    pred_df = pd.concat(results, ignore_index=True)
    pred_path = out_dir / 'man_vlib_predictions.csv'
    pred_df.to_csv(pred_path, index=False)

    summary = {
        'n_input': int(len(df)),
        'n_predicted': int(len(pred_df)),
        'invalid_smiles_filtered': int(invalid_total),
        'pred_col': args.pred_col,
        'pred_min': float(pred_df[args.pred_col].min()),
        'pred_max': float(pred_df[args.pred_col].max()),
        'pred_mean': float(pred_df[args.pred_col].mean()),
        'device': preferred_device,
    }
    (out_dir / 'prediction_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
