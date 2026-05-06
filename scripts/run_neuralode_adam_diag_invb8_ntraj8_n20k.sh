#!/bin/bash
# Single-cell Adam diagnostic: invb=8, n_traj=8, niters=20000, seed=0.
# Settings: bs=128, solver=euler, bt=10, lam=10, phys_collocation=trajectory_sample.
# Logs L_data / L_tot every 100 iters and saves train_loss_history in the JSON.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PI_REPO=/global/homes/w/wyx345/physics_informed
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

OUT=/pscratch/sd/w/wyx345/odepinn_v11/adam_diag
mkdir -p "$OUT/logs"
cd "$REPO"

OUT="$OUT" \
NITERS=20000 \
BT=10 \
T=5 \
TEST_HORIZON=20 \
DEVICE=cuda \
NUM_GPUS=1 \
MAX_JOBS=1 \
TRAJ_SEEDS=0 \
MODEL_SEEDS=0 \
TS_MS_PAIRS="0:0" \
INV_LIST="8" \
NTR_LIST="8" \
NTRAJ1_THETA=1.7 \
PHYS_WEIGHT=10 \
PHYS_COLLOCATION=trajectory_sample \
PHYS_POINTS=64 \
ODE_TRAIN_LOG_EVERY=100 \
PY="$PY" \
bash "$PI_REPO/scripts/run_phase_invb_ntraj_phys_nested.sh"
