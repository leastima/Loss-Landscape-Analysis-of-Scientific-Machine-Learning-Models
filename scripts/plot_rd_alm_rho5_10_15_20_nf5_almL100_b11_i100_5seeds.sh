#!/bin/bash
# Regenerate phase_plot for alm_L=100 sweep (run after sweep_nohup.log shows [done]).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
ROOT_OUT="${ROOT_OUT:-output_rd_alm_rho5_10_15_20_nf5_almL100_b11_i100_5seeds}"
"$PY" scripts/plot_rd_alm_L1_phaseplots.py \
  --results_root "$ROOT_OUT" \
  --rho 5 10 15 20 --nf 50 100 1000 2000 5000 --set_idx 0 1 2 3 4 \
  --plots alm pinn test \
  --out_dir "$ROOT_OUT/phase_plot" \
  --run_label 'L=1, alm_L=100, β=1.1, iter=100; mean seeds 0–4'
"$PY" scripts/plot_rd_phaseplot_dashboard.py \
  --results_root "$ROOT_OUT" \
  --rho 5 10 15 20 --nf 50 100 1000 2000 5000 --set_idx 0 1 2 3 4 \
  --out "$ROOT_OUT/phase_plot/dashboard_all_losses.png" \
  --run_label 'L=1, alm_L=100, β=1.1, iter=100; mean seeds 0–4'
