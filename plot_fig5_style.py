#!/usr/bin/env python3
"""Generate Fig.5-style plots (feature importance, bubble, network, violins).

This script is designed to mirror the plot types in the reference PDF:
  - Top-20 feature importance bar plot
  - Feature-importance bubble plot (feature x head group)
  - Head-group similarity network (top N candidates)
  - Violin plots of predicted values vs tail length (tail_1/tail_2)

It computes descriptors the same way as TabPFN training and uses the pipeline
to generate predictions (and permutation importance if a target column is given).
"""

from __future__ import annotations

import os
import sys


def configure_runtime_env() -> None:
    """Reduce OpenMP shared-memory usage to avoid SHM permission issues."""
    os.environ["KMP_USE_SHM"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("BLIS_NUM_THREADS", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def ensure_env_then_exec() -> None:
    """Re-exec once so env vars are set before any native libs initialize."""
    if os.environ.get("PLOT_FIG5_ENV_READY") == "1":
        return
    configure_runtime_env()
    os.environ["PLOT_FIG5_ENV_READY"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)


ensure_env_then_exec()

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.metrics import r2_score

try:
    import shap
except Exception:  # pragma: no cover - optional dependency
    shap = None  # type: ignore[assignment]

try:
    import networkx as nx
except Exception:  # pragma: no cover - optional dependency
    nx = None  # type: ignore[assignment]
try:
    from tqdm import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None  # type: ignore[assignment]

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


def descriptor_feature_columns() -> List[str]:
    descriptor_names = [f"prod_desc_{name}" for name in PRODUCT_DESCRIPTOR_NAMES]
    component_names: List[str] = []
    for col in COMPONENT_COLUMNS:
        component_names.extend([f"{col}_{name}" for name, _ in BASIC_DESCRIPTOR_FUNCS])
    return descriptor_names + component_names


def compute_descriptor_matrix(
    df: pd.DataFrame, show_progress: bool, dtype: np.dtype
) -> Tuple[pd.DataFrame, List[int]]:
    records: List[np.ndarray] = []
    valid_indices: List[int] = []
    iterator = enumerate(df["product"].tolist())
    if show_progress and tqdm is not None:
        iterator = tqdm(iterator, total=len(df), desc="RDKit descriptors", leave=False)
    for idx, smi in iterator:
        prod = _product_descriptors(smi)
        if prod is None:
            continue
        comp_descs = [_basic_descriptors(df.iloc[idx][col]) for col in COMPONENT_COLUMNS]
        records.append(np.concatenate([prod] + comp_descs))
        valid_indices.append(idx)

    columns = descriptor_feature_columns()

    descriptor_df = pd.DataFrame(records, columns=columns, dtype=dtype)
    descriptor_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    descriptor_df.fillna(descriptor_df.mean(), inplace=True)
    descriptor_df.fillna(0.0, inplace=True)
    descriptor_df = descriptor_df.clip(lower=-1e6, upper=1e6)
    return descriptor_df, valid_indices


def load_feature_cache(
    cache_path: Path,
    expected_columns: List[str],
    *,
    data_path: Path,
    max_rows: int,
    float_dtype: str,
) -> Tuple[pd.DataFrame, List[int]] | None:
    try:
        payload = np.load(cache_path, allow_pickle=True)
    except Exception as exc:
        print(f"Failed to load cache {cache_path}: {exc}")
        return None

    meta_data_path = str(payload.get("data_path", ""))
    meta_max_rows = int(payload.get("max_rows", -1))
    meta_dtype = str(payload.get("float_dtype", ""))
    if meta_data_path != str(data_path) or meta_max_rows != max_rows:
        print("Cache metadata mismatch (data path or max_rows); recomputing features.")
        return None
    if meta_dtype and meta_dtype != float_dtype:
        print(f"Cache dtype {meta_dtype} differs from requested {float_dtype}; using cached dtype.")

    columns = payload["columns"].tolist()
    if columns != expected_columns:
        print("Cache feature columns mismatch; recomputing features.")
        return None

    X = payload["X"]
    valid_idx = payload["valid_idx"].tolist()
    descriptor_df = pd.DataFrame(X, columns=columns)
    return descriptor_df, valid_idx


def save_feature_cache(
    cache_path: Path,
    descriptor_df: pd.DataFrame,
    valid_idx: List[int],
    *,
    data_path: Path,
    max_rows: int,
    float_dtype: str,
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X=descriptor_df.to_numpy(copy=False),
        columns=np.asarray(descriptor_df.columns.tolist(), dtype=object),
        valid_idx=np.asarray(valid_idx, dtype=np.int64),
        data_path=str(data_path),
        max_rows=int(max_rows),
        float_dtype=str(float_dtype),
    )
    print(f"Saved descriptor cache to {cache_path}")


def load_pipeline(pipeline_path: Path) -> Dict[str, object]:
    import torch  # noqa: WPS433
    import sys  # noqa: WPS433

    # Compatibility shim for older TabPFN pickles expecting
    # tabpfn.architectures.base.encoders
    try:  # pragma: no cover - best-effort import
        import tabpfn.architectures.encoders as current_encoders  # noqa: WPS433
        sys.modules.setdefault("tabpfn.architectures.base.encoders", current_encoders)
        if not hasattr(current_encoders, "SequentialEncoder"):
            try:
                from tabpfn.architectures.encoders.pipeline_interfaces import (  # noqa: WPS433
                    TorchPreprocessingPipeline,
                )

                current_encoders.SequentialEncoder = TorchPreprocessingPipeline  # type: ignore[attr-defined]
            except Exception:
                pass
    except Exception:
        pass

    original_torch_load = torch.load

    def cpu_load(*args, **kwargs):
        if "map_location" not in kwargs:
            kwargs["map_location"] = torch.device("cpu")
        return original_torch_load(*args, **kwargs)

    torch.load = cpu_load
    try:
        return joblib.load(pipeline_path)
    finally:
        torch.load = original_torch_load


def prepare_model_device(model, device: str) -> str:
    import torch  # noqa: WPS433

    preferred_device = device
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
    return preferred_device


def batched_predict(model, X: np.ndarray, batch_size: int) -> np.ndarray:
    if batch_size <= 0 or batch_size >= X.shape[0]:
        return model.predict(X)
    preds: List[np.ndarray] = []
    for start in range(0, X.shape[0], batch_size):
        preds.append(model.predict(X[start:start + batch_size]))
    return np.concatenate(preds, axis=0)


def count_carbons(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0
    return sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6)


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


def permutation_importance_custom(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_indices: Iterable[int],
    *,
    n_repeats: int,
    rng: np.random.Generator,
) -> Tuple[float, np.ndarray]:
    baseline_pred = model.predict(X)
    baseline_score = r2_score(y, baseline_pred)
    deviations: List[np.ndarray] = []
    for idx in feature_indices:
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


def shap_importance(
    model,
    X: np.ndarray,
    feature_names: List[str],
    *,
    sample_size: int | None,
    background_size: int,
    random_state: int,
    predict_fn,
    nsamples: int | None,
) -> Tuple[np.ndarray, np.ndarray]:
    if shap is None:
        raise RuntimeError("shap is not available; cannot compute SHAP.")
    if sample_size is not None and 0 < sample_size < X.shape[0]:
        rng = np.random.default_rng(random_state)
        sample_idx = np.sort(rng.choice(X.shape[0], size=sample_size, replace=False))
        X = X[sample_idx]

    rng = np.random.default_rng(random_state)
    bg_size = min(background_size, X.shape[0])
    bg_idx = np.sort(rng.choice(X.shape[0], size=bg_size, replace=False))
    background = X[bg_idx]

    # KernelExplainer is model-agnostic and works with TabPFN predictions.
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X, nsamples=nsamples)
    shap_values = np.asarray(shap_values)
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    return shap_values, mean_abs


def plot_feature_bar(importances: pd.DataFrame, out_path: Path, top_k: int) -> None:
    top = importances.head(top_k)
    plt.figure(figsize=(9, max(4, 0.35 * len(top))))
    plt.barh(top["feature"][::-1], top["importance_mean"][::-1], xerr=top["importance_std"][::-1])
    plt.xlabel("Permutation importance (mean decrease in R2)")
    plt.title(f"Top {top_k} features")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_feature_bubble(heads: pd.Series, X: np.ndarray, feat_names: List[str], out_path: Path, top_n: int) -> None:
    if top_n <= 0:
        return
    df = pd.DataFrame(X[:, :top_n], columns=feat_names[:top_n])
    df["head_group"] = heads.values
    melted = df.melt(id_vars="head_group", var_name="feature", value_name="value")
    pivot = melted.groupby(["feature", "head_group"])["value"].mean().reset_index()
    pivot["norm"] = (pivot["value"] - pivot["value"].min()) / (pivot["value"].max() - pivot["value"].min() + 1e-9)

    plt.figure(figsize=(10, 6))
    for _, row in pivot.iterrows():
        plt.scatter(row["head_group"], row["feature"], s=200 * (row["norm"] + 0.1), c=row["norm"], cmap="Blues", alpha=0.7)
    plt.xticks(rotation=45, ha="right")
    plt.title("Feature bubble plot (mean descriptor by head)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_violin_by_group(df: pd.DataFrame, group_col: str, value_col: str, out_path: Path, title: str) -> None:
    order = df.groupby(group_col)[value_col].mean().sort_values(ascending=False).index
    plt.figure(figsize=(max(8, len(order) * 0.35), 5))
    plt.violinplot([df[df[group_col] == g][value_col] for g in order], showmeans=True)
    plt.xticks(range(1, len(order) + 1), order, rotation=45, ha="right")
    plt.ylabel(value_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_network(X: np.ndarray, labels: List[str], scores: np.ndarray, out_path: Path, neighbors: int) -> None:
    if nx is None:
        print("networkx not installed; skipping network plot.")
        return

    # cosine distance
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    Xn = X / norms
    sim = Xn @ Xn.T
    np.fill_diagonal(sim, -1.0)
    G = nx.Graph()
    for idx, label in enumerate(labels):
        G.add_node(label, weight=float(scores[idx]))
    for i in range(sim.shape[0]):
        nn = np.argsort(sim[i])[::-1][:neighbors]
        for j in nn:
            G.add_edge(labels[i], labels[j], weight=float(sim[i, j]))
    pos = nx.spring_layout(G, k=0.8, seed=42, weight="weight")
    plt.figure(figsize=(8, 6))
    node_colors = [G.nodes[n]["weight"] for n in G.nodes]
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_size=300,
        node_color=node_colors,
        cmap="coolwarm",
        edge_color="#999999",
        alpha=0.85,
        font_size=7,
    )
    plt.title("Similarity network (top candidates)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fig.5-style plots for a dataset and TabPFN pipeline.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-column", type=str, default=None)
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="cuda",
        help="Execution device for TabPFN (default: cuda to align with training).",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--bubble-top", type=int, default=2)
    parser.add_argument("--feature-limit", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=None, help="Subsample rows for permutation importance.")
    parser.add_argument("--importance-method", type=str, choices=["permutation", "shap"], default="permutation")
    parser.add_argument(
        "--importance-device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for importance computation (SHAP/permutation).",
    )
    parser.add_argument("--shap-sample-size", type=int, default=100, help="Subsample rows for SHAP (speed).")
    parser.add_argument("--shap-background-size", type=int, default=50, help="Background samples for SHAP.")
    parser.add_argument("--shap-batch-size", type=int, default=64, help="Batch size for SHAP model calls.")
    parser.add_argument("--shap-nsamples", type=int, default=None, help="Kernel SHAP nsamples (None=auto).")
    parser.add_argument("--progress", action="store_true", help="Show progress bars if tqdm is available.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=20000,
        help="Downsample rows to this many for memory safety (0 to disable).",
    )
    parser.add_argument("--float32", action="store_true", help="Use float32 for descriptors to reduce memory.")
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=None,
        help="Path to .npz cache for RDKit descriptors. If present, will load to skip recompute.",
    )
    parser.add_argument(
        "--cache-read-only",
        action="store_true",
        help="Only read cache; do not write if missing.",
    )
    parser.add_argument("--top-n-network", type=int, default=15)
    parser.add_argument("--neighbors", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    data_path = args.data
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]

    required = COMPONENT_COLUMNS + ["product"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    original_rows = len(df)
    if args.max_rows and args.max_rows > 0 and len(df) > args.max_rows:
        df = df.sample(n=args.max_rows, random_state=args.random_state).reset_index(drop=True)
        print(f"Downsampled rows: {original_rows} -> {len(df)}")

    dtype = np.float32 if args.float32 else np.float64
    float_dtype = "float32" if args.float32 else "float64"
    expected_columns = descriptor_feature_columns()
    descriptor_df = None
    valid_idx: List[int] = []
    cache_path = args.feature_cache.resolve() if args.feature_cache else None
    if cache_path and cache_path.exists():
        cached = load_feature_cache(
            cache_path,
            expected_columns,
            data_path=data_path.resolve(),
            max_rows=args.max_rows or 0,
            float_dtype=float_dtype,
        )
        if cached is not None:
            descriptor_df, valid_idx = cached
            print(f"Loaded descriptor cache from {cache_path}")

    if descriptor_df is None:
        descriptor_df, valid_idx = compute_descriptor_matrix(df, args.progress, dtype)
        if cache_path and not args.cache_read_only:
            save_feature_cache(
                cache_path,
                descriptor_df,
                valid_idx,
                data_path=data_path.resolve(),
                max_rows=args.max_rows or 0,
                float_dtype=float_dtype,
            )
    if not valid_idx:
        raise RuntimeError("No valid molecules after descriptor computation.")

    df_valid = df.iloc[valid_idx].reset_index(drop=True)

    pipeline = load_pipeline(args.pipeline)
    var_selector = pipeline["var_selector"]
    skb = pipeline["select_kbest"]
    scaler = pipeline["scaler"]
    model = pipeline["model"]

    preferred_device = prepare_model_device(model, args.device)

    # Align to pipeline feature order then transform
    feature_cols = pipeline["feature_columns"]
    descriptor_df = descriptor_df.reindex(columns=feature_cols, fill_value=0.0)
    X_all = descriptor_df.to_numpy(dtype=dtype)

    X_var = var_selector.transform(X_all)
    if skb is not None:
        X_sel = skb.transform(X_var)
    else:
        X_sel = X_var
    X_scaled = scaler.transform(X_sel)

    y_pred = batched_predict(model, X_scaled, args.batch_size)
    df_valid["y_pred"] = y_pred

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Feature importance
    importances = None
    baseline_score = None
    feat_names = feature_names_after_selection(pipeline)
    feature_indices = np.arange(len(feat_names))
    if args.feature_limit is not None and 0 < args.feature_limit < len(feature_indices):
        feature_indices = feature_indices[: args.feature_limit]
        feat_names = feat_names[: args.feature_limit]

    if args.importance_method == "permutation":
        if args.target_column is None or args.target_column.lower() not in df_valid.columns:
            print("Target column not provided or missing; skipping permutation importance.")
        else:
            y_true = df_valid[args.target_column.lower()].to_numpy(dtype=np.float64)
            X_imp = X_scaled
            y_imp = y_true
            if args.sample_size is not None and 0 < args.sample_size < X_scaled.shape[0]:
                rng = np.random.default_rng(args.random_state)
                sample_idx = np.sort(rng.choice(X_scaled.shape[0], size=args.sample_size, replace=False))
                X_imp = X_scaled[sample_idx]
                y_imp = y_true[sample_idx]

            rng = np.random.default_rng(args.random_state)
            baseline_score, deviations = permutation_importance_custom(
                model,
                X_imp,
                y_imp,
                feature_indices,
                n_repeats=args.n_repeats,
                rng=rng,
            )
            importances = pd.DataFrame(
                {
                    "feature": [feat_names[i] for i in feature_indices],
                    "importance_mean": deviations.mean(axis=1),
                    "importance_std": deviations.std(axis=1),
                }
            ).sort_values(by="importance_mean", ascending=False)

            importances.to_csv(output_dir / "feature_importance.csv", index=False)
            plot_feature_bar(importances, output_dir / "feature_importance_top20.png", args.top_k)
    else:
        if args.progress:
            print("Computing SHAP values...")
        importance_device = args.importance_device
        if importance_device == "auto":
            importance_device = preferred_device
        if importance_device != preferred_device:
            prepare_model_device(model, importance_device)

        def predict_fn(data: np.ndarray) -> np.ndarray:
            return batched_predict(model, np.asarray(data), args.shap_batch_size)

        try:
            shap_values, mean_abs = shap_importance(
                model,
                X_scaled[:, feature_indices],
                feat_names,
                sample_size=args.shap_sample_size,
                background_size=args.shap_background_size,
                random_state=args.random_state,
                predict_fn=predict_fn,
                nsamples=args.shap_nsamples,
            )
        except Exception as exc:  # pragma: no cover - best-effort fallback
            try:
                import torch  # noqa: WPS433

                if isinstance(exc, torch.OutOfMemoryError) and importance_device != "cpu":
                    print("CUDA OOM during SHAP; retrying on CPU.")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    prepare_model_device(model, "cpu")

                    def cpu_predict_fn(data: np.ndarray) -> np.ndarray:
                        return batched_predict(model, np.asarray(data), args.shap_batch_size)

                    shap_values, mean_abs = shap_importance(
                        model,
                        X_scaled[:, feature_indices],
                        feat_names,
                        sample_size=args.shap_sample_size,
                        background_size=args.shap_background_size,
                        random_state=args.random_state,
                        predict_fn=cpu_predict_fn,
                        nsamples=args.shap_nsamples,
                    )
                else:
                    raise
            except Exception:
                raise
        importances = (
            pd.DataFrame({"feature": feat_names, "mean_abs_shap": mean_abs})
            .sort_values(by="mean_abs_shap", ascending=False)
        )
        np.save(output_dir / "shap_values.npy", shap_values)
        importances.to_csv(output_dir / "shap_feature_importance.csv", index=False)
        top = importances.head(args.top_k)
        plt.figure(figsize=(9, max(4, 0.35 * len(top))))
        plt.barh(top["feature"][::-1], top["mean_abs_shap"][::-1])
        plt.xlabel("Mean |SHAP|")
        plt.title(f"Top {args.top_k} SHAP feature importances")
        plt.tight_layout()
        plt.savefig(output_dir / "shap_feature_importance_top.png", dpi=200)
        plt.close()

    # Bubble plot for top features by importance (or skip if none)
    if importances is not None and len(importances) > 0:
        top_feats = importances["feature"].head(args.bubble_top).tolist()
        feat_names = feature_names_after_selection(pipeline)
        # indices of top features in selected feature space
        feat_idx = [feat_names.index(f) for f in top_feats if f in feat_names]
        if feat_idx:
            X_bubble = X_scaled[:, feat_idx]
            plot_feature_bubble(
                df_valid["head_group"],
                X_bubble,
                top_feats,
                output_dir / "feature_importance_bubble_top.png",
                top_n=len(feat_idx),
            )
    else:
        print("No importances available; skipping bubble plot.")

    # Violin plots by tail length
    df_valid["tail1_carbons"] = df_valid["tail_1"].apply(count_carbons)
    df_valid["tail2_carbons"] = df_valid["tail_2"].apply(count_carbons)
    top_head = df_valid.groupby("head_group")["y_pred"].mean().sort_values(ascending=False).index[0]
    df_top_head = df_valid[df_valid["head_group"] == top_head]
    plot_violin_by_group(
        df_top_head,
        "tail1_carbons",
        "y_pred",
        output_dir / "violin_tail1_top_head.png",
        f"Predicted values by Tail 1 length (top head group: {top_head})",
    )
    plot_violin_by_group(
        df_valid,
        "tail1_carbons",
        "y_pred",
        output_dir / "violin_tail1_all.png",
        "Predicted values by Tail 1 length (all)",
    )
    plot_violin_by_group(
        df_valid,
        "tail2_carbons",
        "y_pred",
        output_dir / "violin_tail2_all.png",
        "Predicted values by Tail 2 length (all)",
    )

    # Similarity network on top candidates
    top_n = min(args.top_n_network, len(df_valid))
    top_idx = np.argsort(df_valid["y_pred"].to_numpy())[::-1][:top_n]
    labels = [f"lipid_{i+1}" for i in range(top_n)]
    plot_network(
        X_scaled[top_idx],
        labels,
        df_valid["y_pred"].to_numpy()[top_idx],
        output_dir / "headgroup_similarity_network.png",
        args.neighbors,
    )

    summary = {
        "data": str(data_path),
        "pipeline": str(args.pipeline),
        "device": preferred_device,
        "n_rows": int(len(df_valid)),
        "n_rows_original": int(original_rows),
        "max_rows": int(args.max_rows) if args.max_rows else 0,
        "float_dtype": "float32" if args.float32 else "float64",
        "top_head_group": str(top_head),
        "baseline_r2": None if baseline_score is None else float(baseline_score),
        "importance_method": args.importance_method,
    }
    (output_dir / "fig5_style_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
