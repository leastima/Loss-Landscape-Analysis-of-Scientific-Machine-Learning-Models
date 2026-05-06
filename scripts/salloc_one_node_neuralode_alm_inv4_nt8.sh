#!/bin/bash
# One 4-GPU node: NeuralODE ALM canonical run (constraint=data, merit×1000, ρ₀=1024), invb=4, n_traj=8.
set -euo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
RUN="$REPO/scripts/run_neuralode_alm_inv4_nt8_constraint_compare.sh"
OUT="${NEURALODE_ALM_INV4_NT8_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_alm_inv4_nt8_constraint_cmp_mw1000_rho1024}"
mkdir -p "$OUT/logs"
LOG="$OUT/logs/salloc_neuralode_alm_inv4_nt8.log"

{
  echo "=== $(date -Is) salloc_one_node_neuralode_alm_inv4_nt8 ==="
  echo "RUN=$RUN OUT=$OUT"
} | tee -a "$LOG"

salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
  --job-name=nd_alm_i4n8 \
  srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
  bash -lc "export NEURALODE_ALM_INV4_NT8_OUT='$OUT' PY='${PY:-/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python}' && bash '$RUN'" \
  2>&1 | tee -a "$LOG"

echo "=== $(date -Is) salloc returned ===" | tee -a "$LOG"
