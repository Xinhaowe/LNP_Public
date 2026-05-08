#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chemprop worker for LiON baseline train+predict.")
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--test-csv", type=Path, required=True)
    p.add_argument("--preds-csv", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    done_flag = args.work_dir / "DONE.ok"

    # Chemprop 1.7 compatibility with numpy>=2.
    if not hasattr(np, "VisibleDeprecationWarning"):
        np.VisibleDeprecationWarning = DeprecationWarning

    import torch
    from chemprop.args import PredictArgs, TrainArgs
    from chemprop.train.cross_validate import cross_validate as chemprop_cross_validate
    from chemprop.train.make_predictions import make_predictions as chemprop_make_predictions
    from chemprop.train.run_training import run_training as chemprop_run_training

    _orig_torch_load = torch.load

    def _compat_torch_load(*a, **kw):
        kw.setdefault("weights_only", False)
        return _orig_torch_load(*a, **kw)

    torch.load = _compat_torch_load
    try:
        if not done_flag.exists():
            cp_args = TrainArgs().parse_args(
                [
                    "--data_path",
                    str(args.train_csv),
                    "--dataset_type",
                    "regression",
                    "--target_columns",
                    "quantified_delivery",
                    "--save_dir",
                    str(args.work_dir),
                    "--split_type",
                    "random",
                    "--split_sizes",
                    "0.9",
                    "0.1",
                    "0.0",
                    "--metric",
                    "r2",
                    "--extra_metrics",
                    "rmse",
                    "mae",
                    "--epochs",
                    str(args.epochs),
                    "--num_folds",
                    "1",
                    "--features_generator",
                    "morgan_count",
                    "--seed",
                    str(args.seed),
                    "--quiet",
                ]
                + (["--gpu", str(args.gpu)] if args.gpu >= 0 else [])
            )
            chemprop_cross_validate(cp_args, chemprop_run_training)
            done_flag.write_text("ok\n", encoding="utf-8")

        pred_args = PredictArgs().parse_args(
            [
                "--test_path",
                str(args.test_csv),
                "--preds_path",
                str(args.preds_csv),
                "--checkpoint_dir",
                str(args.work_dir / "fold_0"),
                "--features_generator",
                "morgan_count",
            ]
        )
        preds = chemprop_make_predictions(pred_args)
        if preds is not None:
            y_pred = np.array(
                [
                    float(v[0]) if isinstance(v, (list, tuple)) and len(v) > 0 else float("nan")
                    for v in preds
                ],
                dtype=np.float64,
            )
            out = pd.read_csv(args.test_csv)[["smiles"]].copy()
            out["quantified_delivery"] = y_pred
            out.to_csv(args.preds_csv, index=False)
    finally:
        torch.load = _orig_torch_load


if __name__ == "__main__":
    main()

