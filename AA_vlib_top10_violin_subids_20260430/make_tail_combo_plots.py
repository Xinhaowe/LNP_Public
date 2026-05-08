#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from rdkit import Chem
from scipy.stats import gaussian_kde


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build tail1+tail2 combination plots from AA vlib predictions.")
    p.add_argument(
        "--pred-csv",
        type=Path,
        default=Path("/home/haowei/Lipid/New_attempt/log_compare/backbone_AA_log10/inference/vlib_predictions_log10_canonical_v4.csv"),
    )
    p.add_argument(
        "--mapping-csv",
        type=Path,
        default=Path("/home/haowei/Lipid/New_attempt/log_compare/AA_vlib_top10_violin_subids_20260430/outputs/subids_canonical_mapping.csv"),
    )
    p.add_argument(
        "--pred-col",
        type=str,
        default="pred_log10_normalization",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/haowei/Lipid/New_attempt/log_compare/AA_vlib_top10_violin_subids_20260430/outputs"),
    )
    p.add_argument("--ridge-topn", type=int, default=10)
    p.add_argument("--violin-topn", type=int, default=20)
    return p.parse_args()


def canon_smiles(smi: str) -> Optional[str]:
    if not isinstance(smi, str):
        return None
    s = smi.strip()
    if not s:
        return None
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def apply_style() -> None:
    sns.set_theme(
        style="whitegrid",
        context="talk",
        font="Helvetica",
        rc={
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "axes.titleweight": "bold",
            "axes.labelweight": "semibold",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        },
    )


def make_ridge(df_long: pd.DataFrame, out_png: Path, title: str) -> None:
    order = (
        df_long.groupby("combo_id", as_index=False)["pred_value"]
        .mean()
        .sort_values("pred_value", ascending=False)["combo_id"]
        .tolist()
    )

    x = df_long["pred_value"].to_numpy(dtype=float)
    xmin = float(np.min(x))
    xmax = float(np.max(x))
    pad = 0.04 * (xmax - xmin if xmax > xmin else 1.0)
    xmin -= pad
    xmax += pad
    xgrid = np.linspace(xmin, xmax, 500)

    fig, ax = plt.subplots(figsize=(14, 8))
    cmap = plt.get_cmap("coolwarm")

    n = len(order)
    overlap = 0.30
    ridge_h = 1.0
    step = ridge_h * (1.0 - overlap)

    for i, cid in enumerate(order):
        vals = df_long.loc[df_long["combo_id"] == cid, "pred_value"].to_numpy(dtype=float)
        if len(vals) < 2:
            continue

        kde = gaussian_kde(vals)
        dens = kde(xgrid)
        dmax = float(np.max(dens)) if np.max(dens) > 0 else 1.0
        dens = dens / dmax

        y0 = (n - 1 - i) * step
        ycurve = y0 + dens * ridge_h

        ny = 160
        ygrid = np.linspace(y0, y0 + ridge_h, ny)
        X, Y = np.meshgrid(xgrid, ygrid)
        Ytop = ycurve[np.newaxis, :]
        C = np.tile(xgrid, (ny, 1))
        Cmask = np.ma.array(C, mask=(Y > Ytop))

        ax.pcolormesh(
            X,
            Y,
            Cmask,
            shading="auto",
            cmap=cmap,
            vmin=xmin,
            vmax=xmax,
            alpha=0.95,
            linewidth=0,
            rasterized=True,
        )
        ax.plot(xgrid, ycurve, color="#333333", linewidth=1.0, alpha=0.95)

        ax.text(
            xmin + 0.005 * (xmax - xmin),
            y0 + ridge_h * 0.08,
            cid,
            fontsize=11,
            ha="left",
            va="bottom",
            color="#222222",
        )

    ax.set_title(title, pad=12)
    ax.set_xlabel("Predicted log10 normalization")
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color="#D9D9D9", linewidth=0.9, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-0.2, (n - 1) * step + ridge_h + 0.15)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def make_violin(df_long: pd.DataFrame, out_png: Path, title: str) -> None:
    order = (
        df_long.groupby("combo_id", as_index=False)["pred_value"]
        .mean()
        .sort_values("pred_value", ascending=False)["combo_id"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(16, 6.8))
    sns.violinplot(
        data=df_long,
        x="combo_id",
        y="pred_value",
        order=order,
        inner="box",
        cut=0,
        linewidth=0.9,
        color="#8FB7DD",
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Tail combination (tail_1 sub_id + tail_2 sub_id)")
    ax.set_ylabel("Predicted log10 normalization")
    ax.tick_params(axis="x", rotation=55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    apply_style()

    pred = pd.read_csv(args.pred_csv)
    req = ["tail_1", "tail_2", args.pred_col]
    miss = [c for c in req if c not in pred.columns]
    if miss:
        raise ValueError(f"Missing columns in prediction CSV: {miss}")

    mp = pd.read_csv(args.mapping_csv)
    mp = mp[["sub_id", "component_col", "canonical_smiles"]].dropna().drop_duplicates()

    tail1_map = (
        mp[mp["component_col"] == "tail_1"][["sub_id", "canonical_smiles"]]
        .rename(columns={"sub_id": "tail1_sub_id", "canonical_smiles": "tail1_can"})
    )
    tail2_map = (
        mp[mp["component_col"] == "tail_2"][["sub_id", "canonical_smiles"]]
        .rename(columns={"sub_id": "tail2_sub_id", "canonical_smiles": "tail2_can"})
    )

    df = pred[["tail_1", "tail_2", args.pred_col]].copy()
    df = df.rename(columns={args.pred_col: "pred_value"})
    df["tail1_can"] = df["tail_1"].map(canon_smiles)
    df["tail2_can"] = df["tail_2"].map(canon_smiles)

    df = df.merge(tail1_map, on="tail1_can", how="left")
    df = df.merge(tail2_map, on="tail2_can", how="left")

    matched = df.dropna(subset=["tail1_sub_id", "tail2_sub_id"]).copy()
    matched["combo_id"] = matched["tail1_sub_id"] + "+" + matched["tail2_sub_id"]

    # Save unmatched report
    unmatched = df[df[["tail1_sub_id", "tail2_sub_id"]].isna().any(axis=1)].copy()
    unmatched.to_csv(out / "tail_combo_unmatched_rows.csv", index=False)

    combo_summary = (
        matched.groupby(["combo_id", "tail1_sub_id", "tail2_sub_id"], as_index=False)
        .agg(
            mean_pred=("pred_value", "mean"),
            median_pred=("pred_value", "median"),
            std_pred=("pred_value", "std"),
            n=("pred_value", "size"),
        )
        .sort_values("mean_pred", ascending=False)
        .reset_index(drop=True)
    )
    combo_summary["rank_by_mean_pred"] = combo_summary.index + 1
    combo_summary.to_csv(out / "tail_combo_all_summary.csv", index=False)

    top10 = combo_summary.head(args.ridge_topn).copy()
    top20 = combo_summary.head(args.violin_topn).copy()

    top10.to_csv(out / "tail_combo_top10_summary.csv", index=False)
    top20.to_csv(out / "tail_combo_top20_summary.csv", index=False)

    long_top10 = matched[matched["combo_id"].isin(top10["combo_id"])].copy()
    long_top20 = matched[matched["combo_id"].isin(top20["combo_id"])].copy()

    long_top10.to_csv(out / "tail_combo_top10_long.csv", index=False)
    long_top20.to_csv(out / "tail_combo_top20_long.csv", index=False)

    make_ridge(
        long_top10,
        out / "ridge_top10_tail_combinations.png",
        "AA vLibrary: Top 10 Tail Combinations (tail_1 + tail_2)",
    )
    make_violin(
        long_top20,
        out / "violin_top20_tail_combinations.png",
        "AA vLibrary: Top 20 Tail Combinations (tail_1 + tail_2)",
    )

    report = {
        "pred_csv": str(args.pred_csv.resolve()),
        "mapping_csv": str(args.mapping_csv.resolve()),
        "pred_col": args.pred_col,
        "ridge_topn": int(args.ridge_topn),
        "violin_topn": int(args.violin_topn),
        "rows_total": int(len(df)),
        "rows_matched": int(len(matched)),
        "rows_unmatched": int(len(unmatched)),
        "unique_combinations": int(matched["combo_id"].nunique()),
        "outputs": {
            "combo_summary_all": str((out / "tail_combo_all_summary.csv").resolve()),
            "combo_top10_summary": str((out / "tail_combo_top10_summary.csv").resolve()),
            "combo_top20_summary": str((out / "tail_combo_top20_summary.csv").resolve()),
            "combo_top10_long": str((out / "tail_combo_top10_long.csv").resolve()),
            "combo_top20_long": str((out / "tail_combo_top20_long.csv").resolve()),
            "ridge_top10": str((out / "ridge_top10_tail_combinations.png").resolve()),
            "violin_top20": str((out / "violin_top20_tail_combinations.png").resolve()),
        },
    }
    (out / "tail_combo_plots_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Done. Tail combination outputs saved to: {out}")


if __name__ == "__main__":
    main()
