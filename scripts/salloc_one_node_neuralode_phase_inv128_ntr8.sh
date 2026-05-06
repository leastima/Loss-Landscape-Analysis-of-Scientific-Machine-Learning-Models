#!/bin/bash
# One interactive allocation, 4h wall: same waves as loop_salloc_neuralode_phase_inv128_ntr8.sh
# (Adam → NNCG → ALM, optional plot). For automated 4h loop + resume, use the loop script instead.
#
# Env: NEURALODE_PHASE_* , COMPARE_PLOT , PY
#   SKIP_FINAL_PLOT=1 — waves only (loop uses this; default here is full run with plot)
set -euo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
DRIVER="$REPO/scripts/run_neuralode_phase_inv128_ntr8_lam1_full_driver.sh"
ROOT_DEFAULT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_phase_inv128_ntr8_lam1_euler
LOG="${NEURALODE_PHASE_SALLOC_LOG:-${ROOT_DEFAULT}_salloc_driver.log}"
mkdir -p "$(dirname "$LOG")"

{
  echo "=== $(date -Is) salloc_one_node_neuralode_phase_inv128_ntr8 (4h) ==="
  echo "DRIVER=$DRIVER"
  echo "For 4h loop: scripts/loop_salloc_neuralode_phase_inv128_ntr8.sh"
} | tee -a "$LOG"

salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
  --job-name=nd_ph128_1shot \
  srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
  bash -lc "export PY='${PY:-/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python}' NEURALODE_PHASE_ADAM='${NEURALODE_PHASE_ADAM:-}' NEURALODE_PHASE_NNCG='${NEURALODE_PHASE_NNCG:-}' NEURALODE_PHASE_ALM='${NEURALODE_PHASE_ALM:-}' COMPARE_PLOT='${COMPARE_PLOT:-}' SKIP_FINAL_PLOT='${SKIP_FINAL_PLOT:-0}' && bash '$DRIVER'" \
  2>&1 | tee -a "$LOG"

echo "=== $(date -Is) salloc returned ===" | tee -a "$LOG"
