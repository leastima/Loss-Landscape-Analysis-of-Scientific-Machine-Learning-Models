#!/bin/bash
# Phase heatmaps for RD LBFGS icexp2 sweep (mean over 3 seeds).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
ROOT_OUT="${ROOT_OUT:-output_rd_lbfgs_icexp2_rho1to30_nf1to10000_3seeds}"

"$PY" scripts/plot_rd_lbfgs_phaseplots.py \
  --results_root "$ROOT_OUT" \
  --hc lbfgs \
  --rho 1 2 3 5 7 10 15 20 25 30 \
  --nf 1 5 10 50 100 500 1000 2000 5000 10000 \
  --set_idx 0 1 2 \
  --out_dir "$ROOT_OUT/phase_plot" \
  --run_label 'LBFGS, IC=exp(-2(x-pi)^2); mean seeds 0-2'
