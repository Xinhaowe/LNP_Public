#!/usr/bin/env python3
"""Utility to log2-transform training predictions and evaluate metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert predictions to/from log2 scale.")
    parser.add_argument("--input", type=Path, required=True, help="CSV with y_true / y_pred columns.")
    parser.add_argument("--mode", choices=["to_log2", "from_log2"], default="to_log2")
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV.")
    parser.add_argument("--metrics", type=Path, required=True, help="Destination metrics JSON.")
    parser.add_argument("--plot", type=Path, default=None, help="Optional path to save diagnostic plot.")
    parser.add_argument("--column-prefix", type=str, default="", help="Optional prefix for column names.")
    return parser.parse_args()


def to_log2(df: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    cols = [f"{prefix}y_true", f"{prefix}y_pred_full", f"{prefix}y_pred_oof"]
    if not all(col in df.columns for col in cols):
        raise ValueError(f"Missing required columns: {cols}")
    log_df = pd.DataFrame(
        {
            "entry_id": df.get("entry_id", pd.Series(range(len(df)))),
            "y_true_log2": np.log2(df[cols[0]].to_numpy(dtype=np.float64)),
            "y_pred_log2_full": np.log2(df[cols[1]].to_numpy(dtype=np.float64)),
            "y_pred_log2_oof": np.log2(df[cols[2]].to_numpy(dtype=np.float64)),
        }
    )
    metrics = compute_metrics(log_df["y_true_log2"], log_df["y_pred_log2_full"], log_df["y_pred_log2_oof"])
    return log_df, metrics


def from_log2(df: pd.DataFrame, prefix: str) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    cols = [f"{prefix}y_true", f"{prefix}y_pred_full", f"{prefix}y_pred_oof"]
    if not all(col in df.columns for col in cols):
        raise ValueError(f"Missing required columns: {cols}")
    exp_df = pd.DataFrame(
        {
            "entry_id": df.get("entry_id", pd.Series(range(len(df)))),
            "y_true_exp": np.power(2.0, df[cols[0]].to_numpy(dtype=np.float64)),
            "y_pred_full_exp": np.power(2.0, df[cols[1]].to_numpy(dtype=np.float64)),
            "y_pred_oof_exp": np.power(2.0, df[cols[2]].to_numpy(dtype=np.float64)),
        }
    )
    metrics = compute_metrics(exp_df["y_true_exp"], exp_df["y_pred_full_exp"], exp_df["y_pred_oof_exp"])
    return exp_df, metrics


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred_full: pd.Series | np.ndarray, y_pred_oof: pd.Series | np.ndarray) -> dict[str, dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred_full = np.asarray(y_pred_full, dtype=np.float64)
    y_pred_oof = np.asarray(y_pred_oof, dtype=np.float64)
    metrics_full = {
        "mse": float(mean_squared_error(y_true, y_pred_full)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred_full))),
        "mae": float(mean_absolute_error(y_true, y_pred_full)),
        "r2": float(r2_score(y_true, y_pred_full)),
    }
    metrics_oof = {
        "mse": float(mean_squared_error(y_true, y_pred_oof)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred_oof))),
        "mae": float(mean_absolute_error(y_true, y_pred_oof)),
        "r2": float(r2_score(y_true, y_pred_oof)),
    }
    return {"metrics_full": metrics_full, "metrics_oof": metrics_oof, "n_samples": int(len(y_true))}


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    prefix = args.column_prefix

    if args.mode == "to_log2":
        transformed_df, metrics = to_log2(df, prefix)
        metrics["transform"] = "log2"
    else:
        transformed_df, metrics = from_log2(df, prefix)
        metrics["transform"] = "inverse_log2"

    transformed_df.to_csv(args.output, index=False)
    args.metrics.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
