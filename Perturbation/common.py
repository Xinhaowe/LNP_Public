#!/usr/bin/env python3
"""Shared utilities for PFN perturbation/transfer experiments."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from tabpfn.regressor import TabPFNRegressor

PRODUCT_DESCRIPTOR_NAMES = [name for name, _ in Descriptors._descList]
PRODUCT_DESCRIPTOR_CALC = MolecularDescriptorCalculator(PRODUCT_DESCRIPTOR_NAMES)
BASIC_DESCRIPTOR_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
]
COMPONENT_COLUMNS = ["ligand_group", "head_group", "tail_1", "tail_2"]


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"}:
        return "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def load_lipid_dataframe(path: Path, target_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = COMPONENT_COLUMNS + ["product", target_col.lower()]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df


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
    values = []
    for _, func in BASIC_DESCRIPTOR_FUNCS:
        try:
            values.append(float(func(mol)))
        except Exception:
            values.append(0.0)
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -1e6, 1e6)


def compute_descriptor_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[int]]:
    records: List[np.ndarray] = []
    valid_idx: List[int] = []

    for idx, smi in enumerate(df["product"].tolist()):
        prod = _product_descriptors(smi)
        if prod is None:
            continue
        comp_descs = [_basic_descriptors(df.iloc[idx][col]) for col in COMPONENT_COLUMNS]
        records.append(np.concatenate([prod] + comp_descs))
        valid_idx.append(idx)

    descriptor_names = [f"prod_desc_{name}" for name in PRODUCT_DESCRIPTOR_NAMES]
    component_names: List[str] = []
    for col in COMPONENT_COLUMNS:
        component_names.extend([f"{col}_{name}" for name, _ in BASIC_DESCRIPTOR_FUNCS])
    columns = descriptor_names + component_names

    descriptor_df = pd.DataFrame(records, columns=columns, dtype=np.float64)
    descriptor_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    descriptor_df.fillna(descriptor_df.mean(), inplace=True)
    descriptor_df.fillna(0.0, inplace=True)
    descriptor_df = descriptor_df.clip(lower=-1e6, upper=1e6)
    return descriptor_df, valid_idx


def prepare_xy(df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[str]]:
    target_col = target_col.lower()
    descriptor_df, valid_idx = compute_descriptor_matrix(df)
    if not valid_idx:
        raise RuntimeError("No valid rows after descriptor computation.")
    df_valid = df.iloc[valid_idx].reset_index(drop=True).copy()
    descriptor_df = descriptor_df.reset_index(drop=True)
    X = descriptor_df.to_numpy(dtype=np.float64)
    y = df_valid[target_col].to_numpy(dtype=np.float64)
    return X, y, df_valid, descriptor_df.columns.tolist()


def fit_tabpfn_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    estimators: int,
    device: str,
    random_state: int,
    topk: int = 0,
) -> Dict[str, object]:
    var_selector = VarianceThreshold(threshold=1e-6)
    X_train_var = var_selector.fit_transform(X_train)

    if topk > 0 and topk < X_train_var.shape[1]:
        skb = SelectKBest(f_regression, k=topk)
        X_train_sel = skb.fit_transform(X_train_var, y_train)
    else:
        skb = None
        X_train_sel = X_train_var

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel)

    model = TabPFNRegressor(
        n_estimators=estimators,
        device=resolve_device(device),
        random_state=random_state,
    )
    model.fit(X_train_scaled, y_train)

    return {
        "var_selector": var_selector,
        "select_kbest": skb,
        "scaler": scaler,
        "model": model,
    }


def predict_with_pipeline(pipeline: Dict[str, object], X: np.ndarray) -> np.ndarray:
    X_var = pipeline["var_selector"].transform(X)
    skb = pipeline["select_kbest"]
    X_sel = skb.transform(X_var) if skb is not None else X_var
    X_scaled = pipeline["scaler"].transform(X_sel)
    pred = pipeline["model"].predict(X_scaled)
    return np.asarray(pred, dtype=np.float64)


def pairwise_ordering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    n = len(y_true)
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dp = y_pred[i] - y_pred[j]
            dt = y_true[i] - y_true[j]
            if dp == 0 or dt == 0:
                continue
            if dp * dt > 0:
                conc += 1
            else:
                disc += 1
    total = conc + disc
    if total == 0:
        return float("nan")
    return float(100.0 * conc / total)


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(math.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    err = y_pred - y_true
    bias = float(np.mean(err))

    corr_df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    pearson = float(corr_df.corr(method="pearson").iloc[0, 1])
    spearman = float(corr_df.corr(method="spearman").iloc[0, 1])

    return {
        "mse": float(mse),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "bias_pred_minus_true": bias,
        "pearson": pearson,
        "spearman": spearman,
        "pairwise_ordering_accuracy_pct": pairwise_ordering_accuracy(y_true, y_pred),
    }
