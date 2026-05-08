#!/usr/bin/env python3
"""Train TabPFN on merged canonical + MAN data (log10 target) with MAN upweighting."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors.MoleculeDescriptors import MolecularDescriptorCalculator
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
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


@dataclass
class Metrics:
    mse: float
    rmse: float
    mae: float
    r2: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "mse": self.mse,
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
        }


def evaluate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    mse = mean_squared_error(y_true, y_pred)
    return Metrics(
        mse=float(mse),
        rmse=float(math.sqrt(mse)),
        mae=float(mean_absolute_error(y_true, y_pred)),
        r2=float(r2_score(y_true, y_pred)),
    )


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    order = np.argsort(y_true)
    y_sorted = y_true[order]
    yhat_sorted = y_pred[order]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(y_sorted, label="y (sorted)", lw=2)
    plt.plot(yhat_sorted, label="ŷ (sorted)", lw=2)
    plt.xlabel("Sample (sorted by y)")
    plt.ylabel("Target value")
    plt.title(f"{title}: Sorted y vs ŷ")
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(y_true, y_pred, alpha=0.7, edgecolor="k")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", linewidth=2)
    plt.xlabel("y (true)")
    plt.ylabel("ŷ (predicted)")
    plt.title(f"{title}: Scatter y vs ŷ")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def load_dataset(path: Path, target_col: str, source_name: str, *, convert_log10_to_log2: bool = False):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    required = COMPONENT_COLUMNS + ["product", target_col]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")

    df = df.copy()
    if convert_log10_to_log2:
        df["target_log2"] = df[target_col].astype(np.float64) * math.log2(10.0)
    else:
        df["target_log2"] = df[target_col]
    df["source"] = source_name
    df["source_row"] = np.arange(len(df))

    descriptor_df, valid_idx = compute_descriptor_matrix(df)
    if not valid_idx:
        raise RuntimeError(f"No valid molecules after descriptor computation for {source_name}.")
    df_valid = df.iloc[valid_idx].reset_index(drop=True)
    descriptor_df = descriptor_df.reset_index(drop=True)

    meta = df_valid[["source", "source_row"]].reset_index(drop=True)
    y = df_valid["target_log2"].to_numpy(dtype=np.float64)
    return descriptor_df, y, meta


def augment_man(
    X: np.ndarray,
    y: np.ndarray,
    is_man: np.ndarray,
    weight: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if weight <= 1.0 or not is_man.any():
        return X, y

    blocks = [X]
    y_blocks = [y]

    X_man = X[is_man]
    y_man = y[is_man]

    full_reps = max(0, int(math.floor(weight)) - 1)
    for _ in range(full_reps):
        blocks.append(X_man)
        y_blocks.append(y_man)

    frac = weight - math.floor(weight)
    if frac > 1e-8:
        k = max(1, int(round(frac * len(X_man))))
        idx = rng.integers(0, len(X_man), size=k)
        blocks.append(X_man[idx])
        y_blocks.append(y_man[idx])

    return np.concatenate(blocks, axis=0), np.concatenate(y_blocks, axis=0)


def stratify_bins(y: np.ndarray, bins: int, folds: int) -> np.ndarray | None:
    if bins <= 1:
        return None
    labels = pd.qcut(y, q=bins, labels=False, duplicates="drop")
    n_bins = int(pd.Series(labels).nunique(dropna=True))
    if n_bins < folds:
        return None
    return pd.Series(labels).to_numpy()


def run_training_for_weight(
    X: np.ndarray,
    y: np.ndarray,
    is_man: np.ndarray,
    feature_names: List[str],
    args: argparse.Namespace,
    weight: float,
) -> Tuple[Dict[str, object], Dict[str, object], pd.DataFrame]:
    if args.cv_on == "man":
        man_idx = np.where(is_man)[0]
        y_man = y[man_idx]
        strat_labels = stratify_bins(y_man, args.stratify_bins, args.folds)
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        ) if strat_labels is not None else KFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        )
        split_iter = splitter.split(y_man, strat_labels) if strat_labels is not None else splitter.split(y_man)
        non_man_idx = np.where(~is_man)[0]
        split_indices = [
            (np.concatenate([non_man_idx, man_idx[train_idx]]), man_idx[val_idx])
            for train_idx, val_idx in split_iter
        ]
    else:
        strat_labels = stratify_bins(y, args.stratify_bins, args.folds)
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        ) if strat_labels is not None else KFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        )
        split_iter = splitter.split(X, strat_labels) if strat_labels is not None else splitter.split(X)
        split_indices = list(split_iter)

    all_metrics: List[Metrics] = []
    y_pred_oof = np.full(y.shape, np.nan, dtype=np.float64)

    selection_enabled = args.topk > 0

    for fold, (train_idx, val_idx) in enumerate(split_indices, start=1):
        rng = np.random.default_rng(args.seed + fold)
        X_train_raw, X_val_raw = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        is_man_train = is_man[train_idx]

        X_train_aug, y_train_aug = augment_man(X_train_raw, y_train, is_man_train, weight, rng)

        var_selector = VarianceThreshold(threshold=1e-6)
        X_train_var = var_selector.fit_transform(X_train_aug)
        X_val_var = var_selector.transform(X_val_raw)
        current_feature_names = [feature_names[i] for i in var_selector.get_support(indices=True)]

        if selection_enabled and args.topk < X_train_var.shape[1]:
            skb = SelectKBest(f_regression, k=args.topk)
            X_train_sel = skb.fit_transform(X_train_var, y_train_aug)
            X_val_sel = skb.transform(X_val_var)
        else:
            skb = None
            X_train_sel = X_train_var
            X_val_sel = X_val_var

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_sel)
        X_val_scaled = scaler.transform(X_val_sel)

        device = args.device if args.device in {"cpu", "cuda"} else "cpu"
        model = TabPFNRegressor(
            n_estimators=args.estimators,
            device=device,
            random_state=args.seed + fold,
        )
        model.fit(X_train_scaled, y_train_aug)
        val_pred = model.predict(X_val_scaled)

        metrics = evaluate_metrics(y_val, val_pred)
        all_metrics.append(metrics)
        y_pred_oof[val_idx] = val_pred
        print(
            f"Weight {weight} | Fold {fold}: R2={metrics.r2:.4f} | RMSE={metrics.rmse:.4f} | MAE={metrics.mae:.4f}"
        )

    avg_metrics = {
        key: float(np.mean([getattr(m, key) for m in all_metrics]))
        for key in ["mse", "rmse", "mae", "r2"]
    }
    print(f"Weight {weight} | Average metrics: {avg_metrics}")

    # Fit full model on augmented training data
    rng_full = np.random.default_rng(args.seed + 999)
    X_full_aug, y_full_aug = augment_man(X, y, is_man, weight, rng_full)

    var_selector_full = VarianceThreshold(threshold=1e-6)
    X_full_var = var_selector_full.fit_transform(X_full_aug)
    feature_after_var = [feature_names[i] for i in var_selector_full.get_support(indices=True)]

    if selection_enabled and args.topk < X_full_var.shape[1]:
        skb_full = SelectKBest(f_regression, k=args.topk)
        X_full_sel = skb_full.fit_transform(X_full_var, y_full_aug)
    else:
        skb_full = None
        X_full_sel = X_full_var

    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full_sel)

    device = args.device if args.device in {"cpu", "cuda"} else "cpu"
    model_full = TabPFNRegressor(
        n_estimators=args.estimators,
        device=device,
        random_state=args.seed,
    )
    model_full.fit(X_full_scaled, y_full_aug)

    # Evaluate on base (non-augmented) training data
    X_base_var = var_selector_full.transform(X)
    if skb_full is not None:
        X_base_sel = skb_full.transform(X_base_var)
    else:
        X_base_sel = X_base_var
    X_base_scaled = scaler_full.transform(X_base_sel)

    train_pred = model_full.predict(X_base_scaled)
    train_metrics = evaluate_metrics(y, train_pred).to_dict()

    pipeline = {
        "var_selector": var_selector_full,
        "select_kbest": skb_full,
        "scaler": scaler_full,
        "model": model_full,
        "feature_columns": feature_names,
        "target": "target_log2",
        "config": {
            "estimators": args.estimators,
            "topk": args.topk,
            "device": args.device,
            "seed": args.seed,
            "folds": args.folds,
            "stratify_bins": args.stratify_bins,
            "man_weight": weight,
        },
    }

    metrics_payload = {
        "cv_metrics": [m.to_dict() for m in all_metrics],
        "cv_average": avg_metrics,
        "train_metrics": train_metrics,
    }

    predictions_df = pd.DataFrame(
        {
            "y_true": y,
            "y_pred_full": train_pred,
            "y_pred_oof": y_pred_oof,
        }
    )

    return pipeline, metrics_payload, predictions_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TabPFN transfer training with MAN upweighting (log10 target)")
    parser.add_argument("--canonical-data", type=Path, default=Path("../../data/AA_lib_R3_log10.csv"))
    parser.add_argument("--canonical-target", type=str, default="Mean_Log10")
    parser.add_argument("--man-data", type=Path, default=Path("../../data/input_MAN_R1_log10_canonical.csv"))
    parser.add_argument("--man-target", type=str, default="log10")
    parser.add_argument("--output-dir", type=Path, default=Path("./transfer_all"))
    parser.add_argument("--weights", type=float, nargs="+", default=[1.0, 2.0, 3.0], help="MAN weight multipliers to try")
    parser.add_argument(
        "--weight-search",
        type=str,
        choices=["grid", "optuna"],
        default="optuna",
        help="Search strategy for MAN weight selection.",
    )
    parser.add_argument("--weight-min", type=float, default=0.5, help="Minimum MAN weight for Optuna search")
    parser.add_argument("--weight-max", type=float, default=5.0, help="Maximum MAN weight for Optuna search")
    parser.add_argument("--optuna-trials", type=int, default=20, help="Number of Optuna trials to run")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--stratify-bins", type=int, default=10)
    parser.add_argument(
        "--cv-on",
        type=str,
        choices=["man", "all"],
        default="man",
        help="Cross-validate on MAN only (train sees all AA), or on all data.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--estimators", type=int, default=48)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--topk", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    script_dir = Path(__file__).resolve().parent

    canon_path = (script_dir / args.canonical_data).resolve()
    if not canon_path.exists():
        canon_candidates = [
            script_dir / args.canonical_data,
            script_dir.parent / args.canonical_data,
            script_dir.parent / "data" / args.canonical_data.name,
        ]
        canon_path = next((c for c in canon_candidates if c.exists()), canon_path)
    if not canon_path.exists():
        raise FileNotFoundError(f"Could not find canonical data at {args.canonical_data}")

    man_path = (script_dir / args.man_data).resolve()
    if not man_path.exists():
        man_candidates = [
            script_dir / args.man_data,
            script_dir.parent / args.man_data,
            script_dir.parent / "data" / args.man_data.name,
        ]
        man_path = next((c for c in man_candidates if c.exists()), man_path)
    if not man_path.exists():
        raise FileNotFoundError(f"Could not find MAN data at {args.man_data}")

    desc_canon, y_canon, meta_canon = load_dataset(
        canon_path, args.canonical_target.lower(), "canonical", convert_log10_to_log2=False
    )
    desc_man, y_man, meta_man = load_dataset(
        man_path, args.man_target.lower(), "man", convert_log10_to_log2=False
    )

    # Align columns and merge
    desc_man = desc_man.reindex(columns=desc_canon.columns, fill_value=0.0)
    descriptor_df = pd.concat([desc_canon, desc_man], ignore_index=True)
    y_all = np.concatenate([y_canon, y_man])
    meta = pd.concat([meta_canon, meta_man], ignore_index=True).reset_index(drop=True)
    is_man = meta["source"].to_numpy() == "man"

    feature_names = descriptor_df.columns.to_list()
    X = descriptor_df.to_numpy(dtype=np.float64)

    output_dir = (script_dir / args.output_dir).resolve()
    models_dir = output_dir / "models"
    result_dir = output_dir / "result"
    models_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    weight_results: List[Dict[str, object]] = []
    best_weight = None
    best_r2 = -np.inf
    best_payload = None
    best_pipeline = None
    best_preds = None

    if args.weight_search == "optuna":
        try:
            import optuna
        except ImportError as exc:
            raise ImportError("Optuna is required for --weight-search optuna. Install it in the lipid env.") from exc

        def objective(trial: "optuna.Trial") -> float:
            weight = trial.suggest_float("man_weight", args.weight_min, args.weight_max)
            pipeline, metrics_payload, predictions_df = run_training_for_weight(
                X, y_all, is_man, feature_names, args, weight
            )
            weight_results.append(
                {
                    "weight": float(weight),
                    "cv_average": metrics_payload["cv_average"],
                    "train_metrics": metrics_payload["train_metrics"],
                }
            )
            nonlocal best_weight, best_r2, best_payload, best_pipeline, best_preds
            if metrics_payload["cv_average"]["r2"] > best_r2:
                best_r2 = metrics_payload["cv_average"]["r2"]
                best_weight = weight
                best_payload = metrics_payload
                best_pipeline = pipeline
                best_preds = predictions_df.copy()
            return metrics_payload["cv_average"]["r2"]

        sampler = optuna.samplers.TPESampler(seed=args.seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=args.optuna_trials)
    else:
        for weight in args.weights:
            pipeline, metrics_payload, predictions_df = run_training_for_weight(
                X, y_all, is_man, feature_names, args, weight
            )
            weight_results.append(
                {
                    "weight": float(weight),
                    "cv_average": metrics_payload["cv_average"],
                    "train_metrics": metrics_payload["train_metrics"],
                }
            )
            if metrics_payload["cv_average"]["r2"] > best_r2:
                best_r2 = metrics_payload["cv_average"]["r2"]
                best_weight = weight
                best_payload = metrics_payload
                best_pipeline = pipeline
                best_preds = predictions_df.copy()

    if best_weight is None or best_pipeline is None or best_payload is None or best_preds is None:
        raise RuntimeError("No successful training runs.")

    joblib.dump(best_pipeline, models_dir / "tabpfn_pipeline.pkl")

    (result_dir / "metrics.json").write_text(json.dumps(best_payload, indent=2))
    summary = {
        "weight_search": args.weight_search,
        "weights_tested": [float(w) for w in args.weights],
        "weight_results": weight_results,
        "best_weight": float(best_weight),
        "best_cv_r2": float(best_r2),
        "canonical_rows": int(len(desc_canon)),
        "man_rows": int(len(desc_man)),
        "total_rows": int(len(descriptor_df)),
        "canonical_target": args.canonical_target,
        "man_target": args.man_target,
        "cv_on": args.cv_on,
    }
    if args.weight_search == "optuna":
        summary.update(
            {
                "weight_min": float(args.weight_min),
                "weight_max": float(args.weight_max),
                "optuna_trials": int(args.optuna_trials),
            }
        )
    (result_dir / "weight_search_summary.json").write_text(json.dumps(summary, indent=2))

    best_preds = best_preds.reset_index(drop=True)
    best_preds.insert(0, "source", meta["source"])
    best_preds.insert(1, "source_row", meta["source_row"])
    best_preds.to_csv(result_dir / "training_predictions.csv", index=False)

    if args.cv_on == "man":
        eval_mask = is_man
    else:
        eval_mask = np.ones(len(y_all), dtype=bool)
    plot_predictions(
        y_all[eval_mask],
        best_preds.loc[eval_mask, "y_pred_oof"].to_numpy(),
        result_dir / "y_vs_yhat.png",
        f"TabPFN transfer best_weight={best_weight}",
    )

    print(f"Best weight: {best_weight} (CV R2={best_r2:.4f})")
    print(f"Artifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
