#!/usr/bin/env python3
"""Run perturbation (AA+MAN) and MAN transfer experiments together."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all PFN perturbation + transfer experiments.")
    parser.add_argument("--estimators", type=int, default=48)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--support-sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--stratify-bins", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    out_root = (script_dir / args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    perturb_out = out_root / "perturbation"
    transfer_out = out_root / "transfer"

    perturb_cmd = [
        sys.executable,
        str(script_dir / "run_perturbation.py"),
        "--output-dir",
        str(perturb_out),
        "--estimators",
        str(args.estimators),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--topk",
        str(args.topk),
        "--folds",
        str(args.folds),
        "--stratify-bins",
        str(args.stratify_bins),
    ]
    transfer_cmd = [
        sys.executable,
        str(script_dir / "run_man_transfer.py"),
        "--output-dir",
        str(transfer_out),
        "--estimators",
        str(args.estimators),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--topk",
        str(args.topk),
        "--repeats",
        str(args.repeats),
        "--folds",
        str(args.folds),
        "--stratify-bins",
        str(args.stratify_bins),
        "--support-sizes",
        *[str(x) for x in args.support_sizes],
    ]

    print("Running perturbation experiment...")
    subprocess.run(perturb_cmd, check=True)
    print("Running MAN transfer experiment...")
    subprocess.run(transfer_cmd, check=True)
    print(f"All outputs written under: {out_root}")


if __name__ == "__main__":
    main()
