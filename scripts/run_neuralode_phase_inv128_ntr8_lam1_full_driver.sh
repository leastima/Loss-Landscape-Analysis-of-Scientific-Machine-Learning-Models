#!/bin/bash
# Full pipeline on one allocation: Adam → NNCG → ALM → phase PNG (8×8 grid, λ=1).
# Resumable: each wave skips cells that already have output json (see wave.sh).
#
# Env:
#   SKIP_FINAL_PLOT=1 — run only the three waves (for loop_salloc: plot on login after each chunk).
set -euo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
WAVE_SH="$REPO/scripts/run_neuralode_phase_inv128_ntr8_lam1_wave.sh"
PLOT_PY="${PLOT_PY:-$REPO/scripts/make_phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.py}"
PY="${PY:-/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python}"

ROOT_DEFAULT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_phase_inv128_ntr8_lam1_euler
export NEURALODE_PHASE_ADAM="${NEURALODE_PHASE_ADAM:-${ROOT_DEFAULT}_adam_n10k_bt10_phys64}"
export NEURALODE_PHASE_NNCG="${NEURALODE_PHASE_NNCG:-${ROOT_DEFAULT}_nncg50}"
export NEURALODE_PHASE_ALM="${NEURALODE_PHASE_ALM:-${ROOT_DEFAULT}_alm_cdata_mw1000_rho1024}"
export COMPARE_PLOT="${COMPARE_PLOT:-/global/homes/w/wyx345/pscratch/phase_plots/phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.png}"

echo "=== [1/3] Adam 192 cells -> $NEURALODE_PHASE_ADAM ==="
bash "$WAVE_SH" adam

echo "=== [2/3] NNCG -> $NEURALODE_PHASE_NNCG ==="
bash "$WAVE_SH" nncg

echo "=== [3/3] ALM -> $NEURALODE_PHASE_ALM ==="
bash "$WAVE_SH" alm

if [ "${SKIP_FINAL_PLOT:-0}" = "1" ]; then
  echo "=== [plot] skipped (SKIP_FINAL_PLOT=1) ==="
else
  echo "=== [plot] $COMPARE_PLOT ==="
  ADAM_BASE="$NEURALODE_PHASE_ADAM" \
  NNCG_OUT="$NEURALODE_PHASE_NNCG" \
  ALM_OUT="$NEURALODE_PHASE_ALM" \
  COMPARE_PLOT="$COMPARE_PLOT" \
  "$PY" "$PLOT_PY"
fi

echo "=== pipeline done ==="
