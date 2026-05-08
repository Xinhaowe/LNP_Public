#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from rdkit import Chem


COMPONENT_COLS = {
    "head_group": "vH",
    "tail_1": "vTa",
    "tail_2": "vTb",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Make top-10 violin plots for head/tail1/tail2 from AA vLibrary predictions using sub_ids mapping."
    )
    p.add_argument(
        "--pred-csv",
        type=Path,
        default=Path(
            "/home/haowei/Lipid/New_attempt/log_compare/backbone_AA_log10/inference/vlib_predictions_log10_canonical_v4.csv"
        ),
    )
    p.add_argument(
        "--subids-csv",
        type=Path,
        default=Path("/home/haowei/Lipid/New_attempt/data/subids.csv"),
    )
    p.add_argument(
        "--pred-col",
        type=str,
        default="pred_log10_normalization",
    )
    p.add_argument("--topn", type=int, default=10)
    p.add_argument("--output-dir", type=Path, required=True)
    return p.parse_args()


def canon_smiles(smi: str) -> Optional[str]:
    if not isinstance(smi, str):
        return None
    smi = smi.strip()
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def apply_plot_style() -> None:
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


def load_subids(subids_path: Path) -> pd.DataFrame:
    # No header in file; first col is sub_id, second is smiles
    sub = pd.read_csv(subids_path, header=None, names=["sub_id", "sub_smiles"], encoding="utf-8-sig")
    sub["sub_id"] = sub["sub_id"].astype(str).str.strip()
    sub["sub_smiles"] = sub["sub_smiles"].astype(str).str.strip()

    sub["component_prefix"] = sub["sub_id"].str.extract(r"^(vH|vTa|vTb)", expand=False)
    sub["component_col"] = sub["component_prefix"].map({"vH": "head_group", "vTa": "tail_1", "vTb": "tail_2"})
    sub["canonical_smiles"] = sub["sub_smiles"].map(canon_smiles)

    # Keep rows that are usable for matching.
    sub = sub.dropna(subset=["component_col", "canonical_smiles"]).copy()

    # Resolve duplicates on (component_col, canonical_smiles) by first occurrence.
    sub = sub.drop_duplicates(subset=["component_col", "canonical_smiles"], keep="first")
    return sub


def plot_component_violin(
    df_component: pd.DataFrame,
    component_col: str,
    output_path: Path,
    title: str,
) -> None:
    order = (
        df_component.groupby("sub_id", as_index=False)["pred_value"]
        .mean()
        .sort_values("pred_value", ascending=False)["sub_id"]
        .tolist()
    )

    plt.figure(figsize=(12.5, 6.2))
    ax = sns.violinplot(
        data=df_component,
        x="sub_id",
        y="pred_value",
        order=order,
        inner="box",
        cut=0,
        linewidth=1.0,
        color="#6BAED6",
    )
    ax.set_title(title)
    ax.set_xlabel(f"{component_col} sub_id")
    ax.set_ylabel("Predicted log10 normalization")
    ax.tick_params(axis="x", rotation=35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=260)
    plt.close()


def main() -> None:
    args = parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    apply_plot_style()

    pred = pd.read_csv(args.pred_csv)
    if args.pred_col not in pred.columns:
        raise ValueError(f"Prediction column not found: {args.pred_col}")

    need_cols = list(COMPONENT_COLS.keys()) + [args.pred_col]
    missing = [c for c in need_cols if c not in pred.columns]
    if missing:
        raise ValueError(f"Missing columns in prediction file: {missing}")

    sub = load_subids(args.subids_csv)
    sub.to_csv(out / "subids_canonical_mapping.csv", index=False)

    all_component_frames = []
    top_summary_rows = []
    unmatched_rows = []

    for comp_col, prefix in COMPONENT_COLS.items():
        part = pred[[comp_col, args.pred_col]].copy()
        part = part.rename(columns={comp_col: "component_smiles", args.pred_col: "pred_value"})
        part["component_col"] = comp_col
        part["canonical_smiles"] = part["component_smiles"].map(canon_smiles)

        sub_part = sub[sub["component_prefix"] == prefix][
            ["sub_id", "component_col", "canonical_smiles", "sub_smiles"]
        ].copy()

        merged = part.merge(
            sub_part,
            how="left",
            on=["component_col", "canonical_smiles"],
            validate="many_to_one",
        )

        unmatched = merged[merged["sub_id"].isna()].copy()
        if len(unmatched) > 0:
            unmatched = unmatched[["component_col", "component_smiles", "canonical_smiles"]].drop_duplicates()
            unmatched_rows.append(unmatched)

        matched = merged[~merged["sub_id"].isna()].copy()

        # top N by mean prediction
        comp_mean = (
            matched.groupby(["sub_id", "sub_smiles"], as_index=False)
            .agg(
                mean_pred=("pred_value", "mean"),
                median_pred=("pred_value", "median"),
                std_pred=("pred_value", "std"),
                n=("pred_value", "size"),
            )
            .sort_values("mean_pred", ascending=False)
            .reset_index(drop=True)
        )
        comp_mean["rank_by_mean_pred"] = comp_mean.index + 1

        top = comp_mean.head(args.topn).copy()
        top["component_col"] = comp_col
        top_summary_rows.append(top)

        keep_ids = top["sub_id"].tolist()
        top_long = matched[matched["sub_id"].isin(keep_ids)].copy()
        top_long["component_col"] = comp_col

        top.to_csv(out / f"top{args.topn}_{comp_col}_summary.csv", index=False)
        top_long.to_csv(out / f"top{args.topn}_{comp_col}_long.csv", index=False)

        plot_component_violin(
            top_long,
            component_col=comp_col,
            output_path=out / f"violin_top{args.topn}_{comp_col}.png",
            title=f"AA vLibrary: Top {args.topn} {comp_col} by Mean Prediction",
        )

        all_component_frames.append(top_long)

    all_long = pd.concat(all_component_frames, ignore_index=True)
    all_long.to_csv(out / f"top{args.topn}_all_components_long.csv", index=False)

    summary_all = pd.concat(top_summary_rows, ignore_index=True)
    summary_all.to_csv(out / f"top{args.topn}_all_components_summary.csv", index=False)

    if unmatched_rows:
        unmatched_all = pd.concat(unmatched_rows, ignore_index=True).drop_duplicates()
        unmatched_all.to_csv(out / "unmatched_components_after_subid_mapping.csv", index=False)
        unmatched_count = int(len(unmatched_all))
    else:
        unmatched_count = 0

    run_summary: Dict[str, object] = {
        "pred_csv": str(args.pred_csv.resolve()),
        "subids_csv": str(args.subids_csv.resolve()),
        "pred_col": args.pred_col,
        "topn": int(args.topn),
        "rows_in_prediction": int(len(pred)),
        "unmatched_unique_components": unmatched_count,
        "outputs": {
            "mapping_csv": str((out / "subids_canonical_mapping.csv").resolve()),
            "summary_csv": str((out / f"top{args.topn}_all_components_summary.csv").resolve()),
            "long_csv": str((out / f"top{args.topn}_all_components_long.csv").resolve()),
            "plot_head": str((out / f"violin_top{args.topn}_head_group.png").resolve()),
            "plot_tail1": str((out / f"violin_top{args.topn}_tail_1.png").resolve()),
            "plot_tail2": str((out / f"violin_top{args.topn}_tail_2.png").resolve()),
        },
    }
    (out / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    print(f"Done. Outputs saved to: {out}")


if __name__ == "__main__":
    main()
