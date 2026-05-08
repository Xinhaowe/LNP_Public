#!/usr/bin/env python3
"""UMAP visualization for TabPFN outputs (Figure 4A/B style)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

try:
    import umap
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "umap-learn is required. Install with: pip install umap-learn"
    ) from exc

from common import COMPONENT_COLUMNS, compute_descriptor_matrix


def _compute_umap_embedding(
    X: np.ndarray,
    *,
    backend: str,
    n_neighbors: int,
    min_dist: float,
    metric: str,
    seed: int,
) -> tuple[np.ndarray, str]:
    """Compute UMAP embedding with CPU (umap-learn) or GPU (RAPIDS cuML)."""
    requested = backend.lower()

    if requested in {"cuda", "auto"}:
        try:
            from cuml import UMAP as cuUMAP  # type: ignore
        except Exception as exc:
            if requested == "cuda":
                raise ImportError(
                    "CUDA UMAP requested but RAPIDS cuML is unavailable in this environment. "
                    "Install RAPIDS (cuml) in the active conda env."
                ) from exc
        else:
            reducer = cuUMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                metric=metric,
                random_state=seed,
            )
            # cuML works best with float32 inputs.
            X_gpu = np.asarray(X, dtype=np.float32)
            emb = reducer.fit_transform(X_gpu)
            if hasattr(emb, "get"):
                emb = emb.get()
            emb = np.asarray(emb, dtype=np.float64)
            return emb, "cuda"

    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported --umap-backend: {backend}")

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
    )
    emb = reducer.fit_transform(X)
    emb = np.asarray(emb, dtype=np.float64)
    return emb, "cpu"


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]
    return out


def _resolve_column(df: pd.DataFrame, col: str) -> str:
    if col in df.columns:
        return col
    lowered = col.lower()
    for c in df.columns:
        if c.lower() == lowered:
            return c
    raise ValueError(f"Column '{col}' not found.")


def _sanitize_numeric(feat_df: pd.DataFrame) -> np.ndarray:
    f = feat_df.copy()
    f.replace([np.inf, -np.inf], np.nan, inplace=True)
    f.fillna(f.mean(numeric_only=True), inplace=True)
    f.fillna(0.0, inplace=True)
    arr = f.to_numpy(dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _load_matrix(
    path: Path,
    feature_cols: Optional[list[str]],
    *,
    add_subgroup_onehot: bool,
    subgroup_onehot_weight: float,
) -> tuple[np.ndarray, np.ndarray, int, pd.DataFrame, int]:
    """Return X, valid_idx, raw_full_len, subgroup_meta(valid-aligned if available)."""
    if path.suffix.lower() == ".npy":
        x = np.load(path)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D matrix from {path}, got shape={x.shape}")
        x = np.asarray(x, dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        n = x.shape[0]
        return x, np.arange(n, dtype=int), n, pd.DataFrame(index=np.arange(n)), 0

    df = pd.read_csv(path)
    df_norm = _normalize_columns(df)
    full_len = len(df_norm)

    lipid_schema = set(COMPONENT_COLUMNS + ["product"]).issubset(set(df_norm.columns))

    if lipid_schema and feature_cols is None:
        # Match PFN training scripts: product descriptors + component basic descriptors.
        desc_df, valid_idx = compute_descriptor_matrix(df_norm)
        if len(valid_idx) == 0:
            raise ValueError(f"No valid rows after descriptor computation in {path}")

        # Keep all formulas: back-fill rows that failed product parsing with zero vectors.
        # This avoids dropping formulas from the UMAP input when prediction files cover full libraries.
        if len(valid_idx) < full_len:
            full_desc = pd.DataFrame(
                0.0,
                index=np.arange(full_len),
                columns=desc_df.columns,
                dtype=np.float64,
            )
            full_desc.iloc[np.asarray(valid_idx, dtype=int), :] = desc_df.to_numpy(dtype=np.float64)
            model_df = full_desc.reset_index(drop=True)
            subgroup_meta = df_norm[COMPONENT_COLUMNS].reset_index(drop=True)
            valid_idx = np.arange(full_len, dtype=int)
            print(
                f"[UMAP] {path.name}: filled {full_len - len(desc_df)} rows with zero descriptors "
                f"(invalid product SMILES) to keep all formulas."
            )
        else:
            subgroup_meta = df_norm.iloc[valid_idx][COMPONENT_COLUMNS].reset_index(drop=True)
            model_df = desc_df.reset_index(drop=True)

        n_subgroup_onehot_cols = 0
        if add_subgroup_onehot:
            dummies = pd.get_dummies(
                subgroup_meta.astype(str),
                columns=COMPONENT_COLUMNS,
                prefix=[f"sg_{c}" for c in COMPONENT_COLUMNS],
                dtype=float,
            )
            n_subgroup_onehot_cols = int(dummies.shape[1])
            if subgroup_onehot_weight != 1.0:
                dummies = dummies * float(subgroup_onehot_weight)
            model_df = pd.concat([model_df, dummies], axis=1)

        x = _sanitize_numeric(model_df)
        return x, np.asarray(valid_idx, dtype=int), full_len, subgroup_meta, n_subgroup_onehot_cols

    if feature_cols:
        resolved = [_resolve_column(df_norm, c) for c in feature_cols]
        feat_df = df_norm[resolved]
    else:
        feat_df = df_norm.select_dtypes(include=[np.number])

    if feat_df.shape[1] == 0:
        raise ValueError(
            "No numeric feature columns found. Use --feature-cols or provide lipid schema columns."
        )

    subgroup_meta = pd.DataFrame(index=np.arange(full_len))
    for c in COMPONENT_COLUMNS:
        if c in df_norm.columns:
            subgroup_meta[c] = df_norm[c].astype(str)

    x = _sanitize_numeric(feat_df)
    return x, np.arange(len(x), dtype=int), full_len, subgroup_meta, 0


def _apply_scaling(X: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return X
    scaler = StandardScaler()
    return scaler.fit_transform(X)


def _load_vector(path: Path, col: str) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        y = np.load(path).reshape(-1)
        return np.asarray(y, dtype=np.float64)

    df = pd.read_csv(path)
    df_norm = _normalize_columns(df)
    col_resolved = _resolve_column(df_norm, col)
    y = df_norm[col_resolved].to_numpy(dtype=np.float64)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)


def _load_category(path: Path, cat_col: str, *, smiles_col: Optional[str]) -> pd.Series:
    df = pd.read_csv(path)
    df_norm = _normalize_columns(df)

    if cat_col.lower() in df_norm.columns:
        return df_norm[cat_col.lower()].astype(str)

    if smiles_col and smiles_col.lower() in df_norm.columns:
        has_br = df_norm[smiles_col.lower()].astype(str).str.contains("Br", regex=False, na=False)
        return has_br.map({True: "With Br", False: "Without Br"})

    available = ", ".join(df_norm.columns[:25])
    raise ValueError(
        f"Categorical column '{cat_col}' not found in {path}. "
        f"Provide --meta with that column, or set --smiles-col to derive Br presence. "
        f"Available columns (first 25): {available}"
    )


def _align_to_valid_indices(values: np.ndarray | pd.Series | pd.DataFrame, valid_idx: np.ndarray, full_len: int, name: str):
    n_valid = len(valid_idx)
    n = len(values)
    if n == n_valid:
        return values
    if n == full_len:
        if isinstance(values, pd.Series):
            return values.iloc[valid_idx].reset_index(drop=True)
        if isinstance(values, pd.DataFrame):
            return values.iloc[valid_idx].reset_index(drop=True)
        arr = np.asarray(values)
        return arr[valid_idx]
    raise ValueError(
        f"Length mismatch for {name}: got {n}, expected either {n_valid} (valid rows) or {full_len} (raw rows)."
    )


def _apply_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="talk",
        font="Helvetica",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
        },
    )


def _make_compact_labels(values: pd.Series, prefix: str) -> tuple[pd.Series, pd.DataFrame]:
    unique_vals = list(pd.Series(values.astype(str)).drop_duplicates())
    mapping = {v: f"{prefix}_{i+1}" for i, v in enumerate(unique_vals)}
    encoded = values.astype(str).map(mapping)
    key_df = pd.DataFrame(
        {
            "label_id": [mapping[v] for v in unique_vals],
            "original_value": unique_vals,
        }
    )
    return encoded, key_df


def _plot_continuous(emb_df: pd.DataFrame, out_path: Path, *, dpi: int, point_size: float, alpha: float) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    sns.scatterplot(
        data=emb_df,
        x="UMAP1",
        y="UMAP2",
        hue="y_pred",
        palette="viridis",
        s=point_size,
        alpha=alpha,
        linewidth=0.0,
        legend=False,
        ax=ax,
    )

    norm = plt.Normalize(vmin=float(emb_df["y_pred"].min()), vmax=float(emb_df["y_pred"].max()))
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label("Predicted value")

    ax.set_title("A  UMAP Colored by Predicted Values")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    sns.despine(ax=ax, top=True, right=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_categorical(
    emb_df: pd.DataFrame,
    out_path: Path,
    *,
    hue_col: str,
    title: str,
    dpi: int,
    point_size: float,
    alpha: float,
    legend_title: Optional[str] = None,
    footnote: Optional[str] = None,
) -> None:
    _apply_style()
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    sns.scatterplot(
        data=emb_df,
        x="UMAP1",
        y="UMAP2",
        hue=hue_col,
        s=point_size,
        alpha=alpha,
        linewidth=0.0,
        palette="tab10",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        n_items = max(0, len(labels) - 1)  # first label is often the title proxy
        ncol = 2 if n_items >= 8 else 1
        ax.legend(
            handles=handles[1:],
            labels=labels[1:],
            title=legend_title or hue_col,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            frameon=True,
            fontsize=9,
            title_fontsize=10,
            markerscale=0.8,
            handletextpad=0.4,
            borderpad=0.5,
            labelspacing=0.35,
            ncol=ncol,
            columnspacing=0.8,
        )
    sns.despine(ax=ax, top=True, right=True)
    if footnote:
        fig.text(0.01, 0.01, footnote, fontsize=8, color="dimgray")
        fig.tight_layout(rect=[0.0, 0.03, 0.84, 1.0])
    else:
        fig.tight_layout(rect=[0.0, 0.0, 0.84, 1.0])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _plot_combined(emb_df: pd.DataFrame, out_path: Path, *, dpi: int, point_size: float, alpha: float) -> None:
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.0))

    sns.scatterplot(
        data=emb_df,
        x="UMAP1",
        y="UMAP2",
        hue="y_pred",
        palette="viridis",
        s=point_size,
        alpha=alpha,
        linewidth=0.0,
        legend=False,
        ax=axes[0],
    )
    norm = plt.Normalize(vmin=float(emb_df["y_pred"].min()), vmax=float(emb_df["y_pred"].max()))
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[0], pad=0.02)
    cbar.set_label("Predicted value")
    axes[0].set_title("A  UMAP Colored by Predicted Values")
    axes[0].set_xlabel("UMAP 1")
    axes[0].set_ylabel("UMAP 2")
    sns.despine(ax=axes[0], top=True, right=True)

    sns.scatterplot(
        data=emb_df,
        x="UMAP1",
        y="UMAP2",
        hue="category",
        s=point_size,
        alpha=alpha,
        linewidth=0.0,
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("B  UMAP Colored by Structural Category")
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    axes[1].legend(title="category", loc="best", frameon=True)
    sns.despine(ax=axes[1], top=True, right=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def _load_single_input(
    *,
    features_path: Path,
    pred_path: Path,
    pred_col: str,
    meta_path: Optional[Path],
    cat_col: str,
    smiles_col: str,
    feature_cols: Optional[list[str]],
    add_subgroup_onehot: bool,
    subgroup_onehot_weight: float,
    dataset_label: str,
) -> tuple[np.ndarray, pd.DataFrame, int]:
    X, valid_idx, full_len, subgroup_meta, n_subgroup_onehot_cols = _load_matrix(
        features_path,
        feature_cols,
        add_subgroup_onehot=add_subgroup_onehot,
        subgroup_onehot_weight=subgroup_onehot_weight,
    )

    y_pred = _load_vector(pred_path, pred_col)
    y_pred = _align_to_valid_indices(y_pred, valid_idx, full_len, f"y_pred[{dataset_label}]")

    resolved_meta_path = meta_path if meta_path is not None else features_path
    if resolved_meta_path.suffix.lower() != ".csv":
        raise ValueError("--meta must be csv (or omit it and use csv --features) for categorical coloring.")
    category = _load_category(resolved_meta_path, cat_col, smiles_col=smiles_col)
    category = _align_to_valid_indices(category, valid_idx, full_len, f"category[{dataset_label}]")

    subgroup_meta = _align_to_valid_indices(
        subgroup_meta, valid_idx, full_len, f"subgroup_meta[{dataset_label}]"
    )

    if len(X) != len(y_pred):
        raise ValueError(
            f"[{dataset_label}] Length mismatch after alignment: len(X)={len(X)} vs len(y_pred)={len(y_pred)}"
        )
    if len(category) != len(X):
        raise ValueError(
            f"[{dataset_label}] Length mismatch after alignment: len(category)={len(category)} vs len(X)={len(X)}"
        )

    meta_df = pd.DataFrame(
        {
            "y_pred": np.asarray(y_pred, dtype=np.float64),
            "category": pd.Series(category).astype(str).values,
            "dataset": dataset_label,
        }
    )

    if isinstance(subgroup_meta, pd.DataFrame) and not subgroup_meta.empty:
        for c in COMPONENT_COLUMNS:
            if c in subgroup_meta.columns:
                meta_df[c] = subgroup_meta[c].astype(str).values

    return X, meta_df, n_subgroup_onehot_cols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UMAP + seaborn visualization for TabPFN features and predictions.")
    parser.add_argument("--features", type=Path, required=True, help="Path to X matrix (.csv or .npy).")
    parser.add_argument("--pred", type=Path, required=True, help="Path to predictions (.csv with --pred-col, or .npy).")
    parser.add_argument("--features-2", type=Path, default=None, help="Optional second dataset features path (e.g., MAN).")
    parser.add_argument("--pred-2", type=Path, default=None, help="Optional second dataset predictions path.")
    parser.add_argument("--pred-col", type=str, default="y_pred", help="Prediction column if --pred is csv.")
    parser.add_argument("--meta", type=Path, default=None, help="Optional metadata csv for dataset 1. Defaults to --features if csv.")
    parser.add_argument("--meta-2", type=Path, default=None, help="Optional metadata csv for dataset 2. Defaults to --features-2 if csv.")
    parser.add_argument("--cat-col", type=str, default="Presence_of_Br", help="Categorical column for Plot B.")
    parser.add_argument("--smiles-col", type=str, default="product", help="Used to derive Br presence if --cat-col missing.")
    parser.add_argument("--smiles-col-2", type=str, default=None, help="Second dataset smiles column. Defaults to --smiles-col.")
    parser.add_argument("--feature-cols", type=str, nargs="+", default=None, help="Optional explicit feature columns when --features is csv.")
    parser.add_argument("--label-1", type=str, default="AA", help="Dataset label for first input.")
    parser.add_argument("--label-2", type=str, default="MAN", help="Dataset label for second input.")
    parser.add_argument("--add-subgroup-onehot", action="store_true", help="Append one-hot subgroup features when lipid schema is detected.")
    parser.add_argument(
        "--subgroup-onehot-weight",
        type=float,
        default=1.0,
        help="Scale factor applied to subgroup one-hot columns (only when --add-subgroup-onehot is used).",
    )
    parser.add_argument("--scale", type=str, default="standard", choices=["standard", "none"], help="Feature scaling before UMAP.")
    parser.add_argument("--n-neighbors", type=int, default=12)
    parser.add_argument("--min-dist", type=float, default=0.08)
    parser.add_argument("--metric", type=str, default="cosine")
    parser.add_argument(
        "--umap-backend",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="UMAP backend: auto (prefer CUDA), cpu (umap-learn), cuda (RAPIDS cuML).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--point-size", type=float, default=5.0)
    parser.add_argument("--alpha", type=float, default=0.6)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--plot-subgroups", action="store_true", help="Also save plots colored by head_group/tail_1/tail_2 when available.")
    parser.add_argument("--output-dir", type=Path, default=Path("./umap_outputs"))
    parser.add_argument("--prefix", type=str, default="tabpfn_umap")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if (args.features_2 is None) ^ (args.pred_2 is None):
        raise ValueError("Provide both --features-2 and --pred-2, or neither.")

    X1, meta1, n_sub1 = _load_single_input(
        features_path=args.features,
        pred_path=args.pred,
        pred_col=args.pred_col,
        meta_path=args.meta,
        cat_col=args.cat_col,
        smiles_col=args.smiles_col,
        feature_cols=args.feature_cols,
        add_subgroup_onehot=args.add_subgroup_onehot,
        subgroup_onehot_weight=args.subgroup_onehot_weight,
        dataset_label=args.label_1,
    )

    combined_mode = args.features_2 is not None and args.pred_2 is not None
    n_subgroup_cols = n_sub1
    if combined_mode:
        smiles_col_2 = args.smiles_col_2 if args.smiles_col_2 is not None else args.smiles_col
        X2, meta2, n_sub2 = _load_single_input(
            features_path=args.features_2,
            pred_path=args.pred_2,
            pred_col=args.pred_col,
            meta_path=args.meta_2,
            cat_col=args.cat_col,
            smiles_col=smiles_col_2,
            feature_cols=args.feature_cols,
            add_subgroup_onehot=args.add_subgroup_onehot,
            subgroup_onehot_weight=args.subgroup_onehot_weight,
            dataset_label=args.label_2,
        )
        if X1.shape[1] != X2.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: X1 has {X1.shape[1]} cols vs X2 has {X2.shape[1]} cols."
            )
        if n_sub1 != n_sub2:
            raise ValueError(
                f"Subgroup one-hot column mismatch between datasets: {n_sub1} vs {n_sub2}."
            )
        X = np.concatenate([X1, X2], axis=0)
        meta_df = pd.concat([meta1, meta2], axis=0, ignore_index=True)
        n_subgroup_cols = n_sub1
    else:
        X = X1
        meta_df = meta1.copy()

    X_proc = _apply_scaling(X, args.scale)
    if (
        args.scale == "standard"
        and args.subgroup_onehot_weight != 1.0
        and args.add_subgroup_onehot
        and n_subgroup_cols > 0
    ):
        # StandardScaler removes pre-scaling magnitude differences, so apply subgroup
        # weighting again on standardized features to preserve intended influence.
        X_proc[:, -n_subgroup_cols:] *= float(args.subgroup_onehot_weight)

    if not np.all(np.isfinite(X_proc)):
        bad = int(np.size(X_proc) - np.isfinite(X_proc).sum())
        raise ValueError(f"Input feature matrix still contains non-finite values after sanitization: {bad}")

    embedding, backend_used = _compute_umap_embedding(
        X_proc,
        backend=args.umap_backend,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric=args.metric,
        seed=args.seed,
    )

    emb_df = pd.DataFrame(
        {
            "UMAP1": embedding[:, 0],
            "UMAP2": embedding[:, 1],
            "y_pred": np.asarray(meta_df["y_pred"], dtype=np.float64),
            "category": meta_df["category"].astype(str).values,
            "dataset": meta_df["dataset"].astype(str).values,
        }
    )

    for c in COMPONENT_COLUMNS:
        if c in meta_df.columns:
            emb_df[c] = meta_df[c].astype(str).values

    emb_csv = out_dir / f"{args.prefix}_embedding.csv"
    emb_df.to_csv(emb_csv, index=False)

    plot_a = out_dir / f"{args.prefix}_A_pred_continuous.png"
    plot_b = out_dir / f"{args.prefix}_B_category.png"
    plot_ab = out_dir / f"{args.prefix}_AB_combined.png"

    _plot_continuous(emb_df, plot_a, dpi=args.dpi, point_size=args.point_size, alpha=args.alpha)
    _plot_categorical(
        emb_df,
        plot_b,
        hue_col="category",
        title="B  UMAP Colored by Structural Category",
        dpi=args.dpi,
        point_size=args.point_size,
        alpha=args.alpha,
        legend_title="Category",
    )
    _plot_combined(emb_df, plot_ab, dpi=args.dpi, point_size=args.point_size, alpha=args.alpha)
    if combined_mode:
        _plot_categorical(
            emb_df,
            out_dir / f"{args.prefix}_C_dataset.png",
            hue_col="dataset",
            title="C  UMAP Colored by Dataset",
            dpi=args.dpi,
            point_size=args.point_size,
            alpha=args.alpha,
            legend_title="Dataset",
        )

    if args.plot_subgroups:
        prefix_map = {"head_group": "h", "tail_1": "t1", "tail_2": "t2"}
        for c in ["head_group", "tail_1", "tail_2"]:
            if c in emb_df.columns:
                alias_col = f"{c}_id"
                aliases, key_df = _make_compact_labels(emb_df[c], prefix=prefix_map[c])
                emb_df[alias_col] = aliases
                key_df.to_csv(out_dir / f"{args.prefix}_legend_key_{c}.csv", index=False)
                _plot_categorical(
                    emb_df,
                    out_dir / f"{args.prefix}_group_{c}.png",
                    hue_col=alias_col,
                    title=f"UMAP Colored by {c}",
                    dpi=args.dpi,
                    point_size=args.point_size,
                    alpha=args.alpha,
                    legend_title=f"{prefix_map[c]} ID",
                    footnote=f"ID map: {args.prefix}_legend_key_{c}.csv",
                )

    print(f"Saved embedding CSV: {emb_csv}")
    print(f"Saved Plot A: {plot_a}")
    print(f"Saved Plot B: {plot_b}")
    print(f"Saved Combined: {plot_ab}")
    if combined_mode:
        print(f"Saved Plot C: {out_dir / f'{args.prefix}_C_dataset.png'}")
    print(f"UMAP backend used: {backend_used}")


if __name__ == "__main__":
    main()
