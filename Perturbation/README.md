# PFN Perturbation And MAN Transfer Experiments

This folder contains paper-ready experiments for:

- Perturbation analysis on **AA** and **MAN** (one-factor-at-a-time comparisons from real matched formulations).
- Transfer analysis from **AA -> MAN** with few-shot MAN support and calibration.

All plots are generated with **seaborn**.

## Files

- `common.py`: shared PFN + descriptor + metric utilities.
- `run_perturbation.py`: perturbation experiment for AA and MAN.
- `run_man_transfer.py`: AA->MAN transfer experiment (zero-shot + few-shot + calibration).
- `run_all.py`: convenience runner for both experiments.

## Environment

```bash
source /home/haowei/miniconda3/etc/profile.d/conda.sh
conda activate lipid
```

## Quick Start

Run both experiments:

```bash
cd /home/haowei/Lipid/New_attempt/log_compare/Perturbation
python run_all.py --device auto --repeats 5
```

Outputs will be saved in:

- `./outputs/perturbation/`
- `./outputs/transfer/`

## Full Run (paper)

```bash
cd /home/haowei/Lipid/New_attempt/log_compare/Perturbation
python run_all.py --device auto --repeats 10 --support-sizes 8 16 32 64
```

## Key Outputs

### Perturbation

- `AA/summary.json`, `MAN/summary.json`
- `AA/perturbation_pairs.csv`, `MAN/perturbation_pairs.csv`
- `AA/perturbation_summary_by_factor.csv`, `MAN/perturbation_summary_by_factor.csv`
- `AA/abs_delta_by_factor.png`, `MAN/abs_delta_by_factor.png`
- `AA/delta_scatter_by_factor.png`, `MAN/delta_scatter_by_factor.png`

### Transfer

- `transfer_detail_metrics.csv` (all runs)
- `transfer_aggregate_metrics.csv` (mean/std by support size + method)
- `transfer_summary.json`
- `transfer_curve_r2.png`, `transfer_curve_mae.png`, `transfer_curve_spearman.png`, etc.

