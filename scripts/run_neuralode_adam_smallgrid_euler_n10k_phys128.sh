#!/bin/bash
# Adam-10k small-grid ablation: fix phys_total_samples=128 across all n_traj cells.
# Same other settings as run_neuralode_adam_smallgrid_euler_n10k.sh
# (euler, bs=128, bt=10, lam=10, hor=5, niters=10000) so only "phys collocation
# count per iter" differs (was 64*n_traj; now fixed at 128).
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PI_REPO=/global/homes/w/wyx345/physics_informed
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

OUT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/euler_bs128_lam10_hor5_smallgrid_n10000_phys128
mkdir -p "$OUT/logs"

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
PHYS_WEIGHT=10 \
PHYS_COLLOCATION=trajectory_sample \
PHYS_POINTS=64 \
PHYS_TOTAL_SAMPLES=128 \
ODE_TRAIN_LOG_EVERY=200 \
PY="$PY" \
bash "$PI_REPO/scripts/run_phase_invb_ntraj_phys_nested.sh"

ndone=$(find "$OUT" -maxdepth 1 -name '*.json' | wc -l)
echo "[$(date)] done, json=$ndone/48 in $OUT"
