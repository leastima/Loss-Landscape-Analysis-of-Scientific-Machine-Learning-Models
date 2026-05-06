#!/bin/bash
# Adam-10k λ=1 small-grid solver ablation: same config as
#   euler_bs128_lam1_hor5_smallgrid_n10000  but with --solver in {rk4, dopri5}.
# Each solver lives in its own OUT dir (auto-skip done cells on rerun).
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PI_REPO=/global/homes/w/wyx345/physics_informed
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

run_sweep () {
  local SOLVER="$1"
  local OUT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/${SOLVER}_bs128_lam1_hor5_smallgrid_n10000
  mkdir -p "$OUT/logs"
  echo "[$(date)] === sweep solver=${SOLVER}  OUT=${OUT} ==="
  OUT="$OUT" \
  NITERS=10000 \
  BT=10 \
  T=5 \
  TEST_HORIZON=20 \
  DEVICE=cuda \
  NUM_GPUS="${NUM_GPUS:-4}" \
  MAX_JOBS="${MAX_JOBS:-4}" \
  TRAJ_SEEDS=0 \
  MODEL_SEEDS="0 1 2" \
  TS_MS_PAIRS="0:0 0:1 0:2" \
  INV_LIST="8 4 2 1" \
  NTR_LIST="8 4 2 1" \
  NTRAJ1_THETA=1.7 \
  PHYS_WEIGHT=1 \
  PHYS_COLLOCATION=trajectory_sample \
  PHYS_POINTS=64 \
  ODE_TRAIN_LOG_EVERY=200 \
  SOLVER="$SOLVER" \
  PY="$PY" \
  bash "$PI_REPO/scripts/run_phase_invb_ntraj_phys_nested.sh"
  local n
  n=$(find "$OUT" -maxdepth 1 -name '*.json' | wc -l)
  echo "[$(date)] === solver=${SOLVER} done, json=${n}/48 ==="
}

SOLVERS_ARG="${SOLVERS_TO_RUN:-rk4 dopri5}"
for s in $SOLVERS_ARG; do
  run_sweep "$s"
done
echo "[$(date)] solver sweeps finished: ${SOLVERS_ARG}"
