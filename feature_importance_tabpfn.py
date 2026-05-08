#!/usr/bin/env python3
"""Permutation-based feature importance for a trained TabPFN pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.metrics import r2_score
from tqdm import tqdm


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


def canonicalize_smiles(smiles: str) -> str:
    smi = str(smiles).strip()
    if not smi:
        return smi
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    return Chem.MolToSmiles(mol, canonical=True)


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
    values: List[float] = []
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
    valid_indices: List[int] = []
    for idx, smi in enumerate(df["product"].tolist()):
        prod = _product_descriptors(smi)
        if prod is None:
            continue
        comp_descs = [_basic_descriptors(df.iloc[idx][col]) for col in COMPONENT_COLUMNS]
        records.append(np.concatenate([prod] + comp_descs))
        valid_indices.append(idx)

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
    return descriptor_df, valid_indices


def feature_names_after_selection(pipeline: Dict[str, object]) -> List[str]:
    feature_columns: List[str] = pipeline["feature_columns"]  # type: ignore[index]
    var_selector = pipeline["var_selector"]
    var_support = var_selector.get_support(indices=True)
    names_after_var = [feature_columns[i] for i in var_support]

    skb = pipeline["select_kbest"]
    if skb is not None:
        skb_support = skb.get_support(indices=True)
        return [names_after_var[i] for i in skb_support]

    return names_after_var


def plot_importances(df_imp: pd.DataFrame, path: Path, top_k: int) -> None:
    top = df_imp.head(top_k)
    plt.figure(figsize=(10, max(4, 0.4 * len(top))))
    plt.barh(top["feature"][::-1], top["importance_mean"][::-1], xerr=top["importance_std"][::-1])
    plt.xlabel("Permutation importance (mean decrease in R2)")
    plt.title(f"Top {top_k} TabPFN feature importances")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_head_group_bubble(
    importances: pd.DataFrame,
    X_scaled: np.ndarray,
    feature_names: List[str],
    head_groups: pd.Series,
    path: Path,
    *,
    top_k: int = 30,
    x_spacing: float = 1.0,
    y_spacing: float = 1.0,
) -> None:
    if head_groups.empty or X_scaled.size == 0:
        return

    top_features = importances.head(top_k)["feature"].tolist()
    if not top_features:
        return

    features_df = pd.DataFrame(X_scaled, columns=feature_names)
    features_df["head_group"] = head_groups.astype(str).to_numpy()
    group_means = features_df.groupby("head_group")[top_features].mean()
    if group_means.empty:
        return

    head_order = features_df["head_group"].value_counts().index.tolist()
    group_means = group_means.reindex(head_order).dropna(how="all")
    if group_means.empty:
        return

    values = group_means.to_numpy()
    abs_values = np.abs(values)
    max_abs = float(np.nanmax(abs_values)) if np.isfinite(abs_values).any() else 0.0
    if max_abs == 0.0:
        max_abs = 1.0

    xs: List[float] = []
    ys: List[float] = []
    sizes: List[float] = []
    colors: List[float] = []

    # Vertical layout to match manuscript style:
    # x-axis is head groups, y-axis is top features.
    for y_idx, _ in enumerate(top_features):
        for x_idx, _ in enumerate(group_means.index):
            val = abs_values[x_idx, y_idx]
            xs.append(float(x_idx) * x_spacing)
            ys.append(float(y_idx) * y_spacing)
            norm_val = val / max_abs
            base_size = 8.0 + 980.0 * (norm_val**1.8)
            sizes.append(base_size * 0.55)
            colors.append(val)

    fig_w = max(8.0, 0.35 * len(group_means.index))
    fig_h = max(6.0, 0.35 * len(top_features))
    plt.figure(figsize=(fig_w, fig_h))
    norm = plt.Normalize(vmin=0.0, vmax=max_abs)
    plt.scatter(
        xs,
        ys,
        s=sizes,
        c=colors,
        cmap="Blues",
        norm=norm,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.3,
    )
    plt.xticks(
        [float(i) * x_spacing for i in range(len(group_means.index))],
        group_means.index,
        rotation=60,
        ha="right",
    )
    plt.yticks([float(i) * y_spacing for i in range(len(top_features))], top_features)
    plt.xlabel("Head group")
    plt.ylabel("Top features")
    plt.title(f"Top {len(top_features)} feature means (scaled) by head group")
    plt.margins(x=0.06, y=0.02)
    plt.colorbar(
        label="Mean absolute scaled feature value",
        fraction=0.075,
        pad=0.04,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def permutation_importance_custom(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_indices: np.ndarray,
    *,
    n_repeats: int,
    rng: np.random.Generator,
) -> Tuple[float, np.ndarray]:
    baseline_pred = model.predict(X)
    baseline_score = r2_score(y, baseline_pred)
    deviations: List[np.ndarray] = []
    for idx in tqdm(feature_indices, desc="Permutation importance", leave=False):
        scores: List[float] = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            shuffled = rng.permutation(X.shape[0])
            X_perm[:, idx] = X_perm[shuffled, idx]
            perturbed = model.predict(X_perm)
            score = r2_score(y, perturbed)
            scores.append(baseline_score - score)
        deviations.append(np.asarray(scores, dtype=np.float64))
    return baseline_score, np.vstack(deviations)


def load_head_group_label_map(path: Path) -> Dict[str, str]:
    df_map = pd.read_csv(path, header=None, encoding="utf-8-sig")
    if df_map.shape[1] < 2:
        raise ValueError(f"Head-group mapping file must have at least 2 columns: {path}")
    mapping: Dict[str, str] = {}
    for _, row in df_map.iloc[:, :2].dropna().iterrows():
        label = str(row.iloc[0]).strip()
        key = canonicalize_smiles(str(row.iloc[1]).strip())
        if key:
            mapping.setdefault(key, label)
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="Permutation feature importance for TabPFN pipeline")
    parser.add_argument("--data", type=Path, default=Path("../data/inputR3_no_to8_Box_Cox.csv"))
    parser.add_argument("--pipeline", type=Path, default=Path("models/tabpfn_pipeline_no_to8.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("result"))
    parser.add_argument("--target-column", type=str, default="Box_Cox_mean")
    parser.add_argument("--device", type=str, choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--n-repeats", type=int, default=30, help="Number of permutation repeats")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top features to plot")
    parser.add_argument("--bubble-top-k", type=int, default=30, help="Top features to include in bubble plot")
    parser.add_argument(
        "--importances-csv",
        type=Path,
        default=None,
        help="Optional precomputed importance CSV (feature,importance_mean[,importance_std]) to skip permutation.",
    )
    parser.add_argument(
        "--head-label-map",
        type=Path,
        default=None,
        help="Optional mapping CSV (col0=sub_id, col1=head_group smiles) for bubble x-axis labels.",
    )
    parser.add_argument(
        "--bubble-x-spacing",
        type=float,
        default=1.0,
        help="Horizontal spacing multiplier between head-group columns in the bubble plot.",
    )
    parser.add_argument(
        "--bubble-y-spacing",
        type=float,
        default=1.0,
        help="Vertical spacing multiplier between feature rows in the bubble plot.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional number of samples to subsample for the permutation importance",
    )
    parser.add_argument(
        "--feature-limit",
        type=int,
        default=None,
        help="Optional maximum number of features (after pipeline selection) to evaluate",
    )
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_path = args.data
    if not data_path.exists():
        candidates = [
            script_dir / data_path,
            script_dir.parent / data_path,
            script_dir.parent / "data" / data_path.name,
        ]
        data_path = next((cand for cand in candidates if cand.exists()), data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Could not locate data file at {args.data}")

    pipeline_path = args.pipeline
    if not pipeline_path.exists():
        candidates = [
            script_dir / pipeline_path,
            script_dir.parent / pipeline_path,
            script_dir / "models" / pipeline_path.name,
        ]
        pipeline_path = next((cand for cand in candidates if cand.exists()), pipeline_path)
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Could not locate pipeline file at {args.pipeline}")

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = COMPONENT_COLUMNS + ["product", args.target_column.lower()]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    descriptor_df, valid_idx = compute_descriptor_matrix(df)
    if not valid_idx:
        raise RuntimeError("No valid molecules after descriptor computation.")

    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    y = df_valid[args.target_column.lower()].to_numpy(dtype=np.float64)
    head_groups = df_valid["head_group"].copy()

    # Map weights to CPU unless CUDA explicitly requested and available
    import torch

    if args.device in {"auto", "cuda"}:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    original_torch_load = torch.load

    def cpu_load(*load_args, **load_kwargs):
        if "map_location" not in load_kwargs:
            load_kwargs["map_location"] = torch.device("cpu")
        return original_torch_load(*load_args, **load_kwargs)

    torch.load = cpu_load
    try:
        pipeline: Dict[str, object] = joblib.load(pipeline_path)
    finally:
        torch.load = original_torch_load

    var_selector = pipeline["var_selector"]
    skb = pipeline["select_kbest"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]

    preferred_device = args.device
    if preferred_device == "auto":
        preferred_device = "cuda" if torch.cuda.is_available() else "cpu"
    if preferred_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available.")

    torch_device = torch.device(preferred_device)
    model.device = preferred_device
    model.devices_ = (torch_device,)
    model.use_autocast_ = preferred_device == "cuda"
    model.model_.to(torch_device)
    if getattr(model, "executor_", None) is not None:
        model.executor_.model = model.executor_.model.to(torch_device)

    descriptor_df = descriptor_df[pipeline["feature_columns"]]  # type: ignore[index]
    X_all = descriptor_df.to_numpy(dtype=np.float64)

    X_var = var_selector.transform(X_all)
    if skb is not None:
        X_sel = skb.transform(X_var)
    else:
        X_sel = X_var
    X_scaled = scaler.transform(X_sel)

    all_feature_names = feature_names_after_selection(pipeline)
    feature_indices = np.arange(len(all_feature_names))
    if args.feature_limit is not None and 0 < args.feature_limit < len(all_feature_names):
        feature_indices = feature_indices[: args.feature_limit]
    feature_names = [all_feature_names[i] for i in feature_indices]

    if args.sample_size is not None and 0 < args.sample_size < X_scaled.shape[0]:
        rng = np.random.default_rng(args.random_state)
        sample_idx = np.sort(rng.choice(X_scaled.shape[0], size=args.sample_size, replace=False))
        X_scaled = X_scaled[sample_idx]
        y = y[sample_idx]
        head_groups = head_groups.iloc[sample_idx].reset_index(drop=True)

    baseline_score = None
    if args.importances_csv is not None:
        imp_path = args.importances_csv
        if not imp_path.exists():
            imp_path = script_dir / imp_path
        if not imp_path.exists():
            raise FileNotFoundError(f"Could not locate importances CSV at {args.importances_csv}")
        importances = pd.read_csv(imp_path)
        required_imp_cols = {"feature", "importance_mean"}
        missing_imp = required_imp_cols - set(importances.columns)
        if missing_imp:
            raise ValueError(f"Importances CSV missing columns: {sorted(missing_imp)}")
        if "importance_std" not in importances.columns:
            importances["importance_std"] = 0.0
        importances = importances.copy()
        known_features = set(feature_names)
        importances = importances[importances["feature"].isin(known_features)]
        importances = importances.sort_values(by="importance_mean", ascending=False)
        if importances.empty:
            raise RuntimeError("No overlapping features found between importances CSV and pipeline features.")
    else:
        rng = np.random.default_rng(args.random_state)
        baseline_score, deviations = permutation_importance_custom(
            model,
            X_scaled,
            y,
            feature_indices,
            n_repeats=args.n_repeats,
            rng=rng,
        )

        importances = pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": deviations.mean(axis=1),
                "importance_std": deviations.std(axis=1),
            }
        ).sort_values(by="importance_mean", ascending=False)

    head_groups_display = head_groups.copy()
    head_map_match_count = None
    if args.head_label_map is not None:
        label_map_path = args.head_label_map
        if not label_map_path.exists():
            label_map_path = script_dir / label_map_path
        if not label_map_path.exists():
            raise FileNotFoundError(f"Could not locate head-label map CSV at {args.head_label_map}")
        label_map = load_head_group_label_map(label_map_path)
        canonical_heads = head_groups.astype(str).map(canonicalize_smiles)
        head_groups_display = canonical_heads.map(lambda x: label_map.get(x, x))
        head_map_match_count = int(canonical_heads.isin(set(label_map.keys())).sum())

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "tabpfn_feature_importance2.csv"
    importances.to_csv(csv_path, index=False)

    plot_importances(importances, output_dir / "tabpfn_feature_importance_top2.png", args.top_k)
    plot_head_group_bubble(
        importances,
        X_scaled,
        feature_names,
        head_groups_display,
        output_dir / "tabpfn_feature_importance_bubble_top30.png",
        top_k=args.bubble_top_k,
        x_spacing=args.bubble_x_spacing,
        y_spacing=args.bubble_y_spacing,
    )

    summary = {
        "data": str(data_path),
        "pipeline": str(pipeline_path),
        "importances_csv": str(args.importances_csv) if args.importances_csv is not None else None,
        "head_label_map": str(args.head_label_map) if args.head_label_map is not None else None,
        "head_label_map_match_count": head_map_match_count,
        "bubble_x_spacing": args.bubble_x_spacing,
        "bubble_y_spacing": args.bubble_y_spacing,
        "device": preferred_device,
        "n_samples": int(len(y)),
        "n_features": int(len(feature_names)),
        "n_repeats": args.n_repeats,
        "top_k_plot": args.top_k,
        "random_state": args.random_state,
        "baseline_r2": baseline_score,
    }
    (output_dir / "tabpfn_feature_importance_summary2.json").write_text(json.dumps(summary, indent=2))

    print(f"Saved feature importance to {csv_path}")


if __name__ == "__main__":
    main()
