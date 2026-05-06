#!/bin/bash
# Adam-10k small-grid lambda ablation: sequential sweeps for λ ∈ {0.1, 1}.
# (λ=10 already exists in: euler_bs128_lam10_hor5_smallgrid_n10000;
#  λ=0  already exists in: euler_bs128_lam0_hor5_smallgrid_n10000_dataonly)
# Phys collocation count = 64 * n_traj (driver default).
# Single salloc; each sweep is its own OUT dir, both auto-skip done cells.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PI_REPO=/global/homes/w/wyx345/physics_informed
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

run_sweep () {
  local LAM="$1" LAMTAG="$2"
  local OUT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/euler_bs128_lam${LAMTAG}_hor5_smallgrid_n10000
  mkdir -p "$OUT/logs"
  echo "[$(date)] === sweep λ=${LAM}  OUT=${OUT} ==="
  OUT="$OUT" \
  NITERS=10000 \
  BT=10 \
  T=5 \
  TEST_HORIZON=20 \
  DEVICE=cuda \
  NUM_GPUS=4 \
  MAX_JOBS=4 \
  TRAJ_SEEDS=0 \
  MODEL_SEEDS="0 1 2" \
  TS_MS_PAIRS="0:0 0:1 0:2" \
  INV_LIST="8 4 2 1" \
  NTR_LIST="8 4 2 1" \
  NTRAJ1_THETA=1.7 \
  PHYS_WEIGHT="$LAM" \
  PHYS_COLLOCATION=trajectory_sample \
  PHYS_POINTS=64 \
  ODE_TRAIN_LOG_EVERY=200 \
  PY="$PY" \
  bash "$PI_REPO/scripts/run_phase_invb_ntraj_phys_nested.sh"
  local n=$(find "$OUT" -maxdepth 1 -name '*.json' | wc -l)
  echo "[$(date)] === λ=${LAM} done, json=${n}/48 ==="
}

run_sweep 0.1 "0p1"
run_sweep 1   "1"
echo "[$(date)] all sweeps finished"
