#!/bin/bash
# RD+ALM phase plots: drop min/max train-loss seed per cell, mean the other 3.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
ROOT_OUT="${ROOT_OUT:-output_rd_alm_rho5_10_15_20_nf5_almL100_b105_i200_5seeds}"
OUT_DIR="${OUT_DIR:-$ROOT_OUT/phase_plot_trim_loss}"
LABEL='L=1, alm_L=100, β=1.05, iter=200; trim min/max loss seed (3 of 5 seeds)'

"$PY" scripts/plot_rd_alm_L1_phaseplots.py \
  --results_root "$ROOT_OUT" \
  --rho 5 10 15 20 --nf 50 100 1000 2000 5000 --set_idx 0 1 2 3 4 \
  --plots alm pinn test \
  --seed_aggregate trim_by_loss \
  --out_dir "$OUT_DIR" \
  --run_label "$LABEL"

"$PY" scripts/plot_rd_phaseplot_dashboard.py \
  --results_root "$ROOT_OUT" \
  --rho 5 10 15 20 --nf 50 100 1000 2000 5000 --set_idx 0 1 2 3 4 \
  --seed_aggregate trim_by_loss \
  --out "$OUT_DIR/dashboard_all_losses.png" \
  --run_label "$LABEL"
