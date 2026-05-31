#!/bin/bash
# (Single-seed only: set_idx = initial_seed = 5.)
# For 5 seeds + mean phase plots, use: scripts/run_reaction_diffusion_alm_L1_rho151020_nf10to5000_5seeds.sh
#
# RD + ALM: rho ∈ {1,5,10,15,20}, num_res ∈ {10,50,100,500,1000,2000,5000}, set_idx=initial_seed=5.
# Same setup as run_reaction_diffusion_alm_L1_rho51015_nf4.sh:
#   --L 1  --alm_L 100  --alm_beta 1.2  --alm_iter 50
#   --alm_hc 30 (0b11110): PDE soft, BC/IC hard in ALM
#
# Checkpoints (under .../set_5/alm/):
#   model_pre_alm.pt  — PINN weights after LBFGS pretrain, saved in train() immediately before ALM.
#   seed_5.pt         — final weights after ALM (--save_model).
#
# Plot (after finish):
#   python scripts/plot_rd_alm_L1_phaseplots.py \
#     --results_root output_rd_alm_L1_rho151020_nf10to5000_seed5 \
#     --rho 1 5 10 15 20 --nf 10 50 100 500 1000 2000 5000 --set_idx 5 \
#     --plots pinn test alm --run_label 'L=1, alm_L=100, β=1.2, iter=50; seed=5'
#   python scripts/plot_rd_phaseplot_dashboard.py \
#     --results_root output_rd_alm_L1_rho151020_nf10to5000_seed5 \
#     --rho 1 5 10 15 20 --nf 10 50 100 500 1000 2000 5000 --set_idx 5 \
#     --run_label 'L=1, alm_L=100, β=1.2, iter=50; seed=5'

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Default to a conda env that has PyTorch (override with PYTHON=...).
PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  echo "[error] $PYTHON cannot import torch; set PYTHON= to your env's python." >&2
  exit 1
fi
MAX_JOBS="${MAX_JOBS:-6}"
EPOCHS="${EPOCHS:-1}"

NU="${NU:-2}"
L_WEIGHT="${L_WEIGHT:-1}"
ALM_L="${ALM_L:-100}"
ALM_BETA="${ALM_BETA:-1.2}"
ALM_ITER="${ALM_ITER:-50}"
ALM_WD="${ALM_WD:-0}"
ALM_HC="${ALM_HC:-30}"

LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

SAVE_PATH="${SAVE_PATH:-output_rd_alm_L1_rho151020_nf10to5000_seed5}"
LOG_DIR="logs/reaction_diffusion_alm_L1_rho151020_nf10to5000_seed5"

RHO_LIST=(1 5 10 15 20)
NUMRES_LIST=(10 50 100 500 1000 2000 5000)
SEED="${SEED:-5}"

mkdir -p "$LOG_DIR"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_one() {
  local rho="$1"; local nf="$2"
  local nuf rhof
  nuf=$("$PYTHON" -c "print(float($NU))")
  rhof=$("$PYTHON" -c "print(float($rho))")
  local cell="${SAVE_PATH}/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_${SEED}/alm"
  local marker="${cell}/.done_seed${SEED}"
  if [[ -f "$marker" ]]; then
    echo "[skip] seed=$SEED rho=$rho nf=$nf"
    return 0
  fi
  local log="${LOG_DIR}/seed${SEED}_rho${rho}_nf${nf}.log"
  local pp="{\"nu\":${NU}, \"rho\":${rho}}"
  echo "[run ] seed=$SEED rho=$rho nf=$nf -> $log"
  "$PYTHON" run_experiment.py \
      --save_path "$SAVE_PATH" \
      --pde reaction_diffusion \
      --pde_params "$pp" \
      --new_data \
      --save_model \
      --initial_seed "$SEED" \
      --set_idx "$SEED" \
      --hc alm \
      --L "$L_WEIGHT" \
      --alm_L "$ALM_L" \
      --alm_beta "$ALM_BETA" \
      --alm_iter "$ALM_ITER" \
      --alm_hc "$ALM_HC" \
      --alm_weight_decay "$ALM_WD" \
      --device 0 \
      --num_res "$nf" \
      --epochs "$EPOCHS" \
      --opt lbfgs \
      --opt_params "$OPT_PARAMS" \
      >"$log" 2>&1
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[FAIL] seed=$SEED rho=$rho nf=$nf rc=$rc  (see $log)"
    return $rc
  fi
  mkdir -p "$cell"
  touch "$marker"
  return 0
}
export -f run_one
export PYTHON EPOCHS NU L_WEIGHT ALM_L ALM_BETA ALM_ITER ALM_WD ALM_HC LOG_DIR
export OPT_PARAMS LBFGS_MAX_ITER SAVE_PATH SEED

JOB_LIST=$(for r in "${RHO_LIST[@]}"; do
  for nf in "${NUMRES_LIST[@]}"; do
    printf '%s %s\n' "$r" "$nf"
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] SAVE_PATH=$SAVE_PATH  MAX_JOBS=$MAX_JOBS  SEED=$SEED"
echo "[setup] L=$L_WEIGHT  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER  ALM_HC=$ALM_HC"
echo "[setup] rho_list=(${RHO_LIST[*]})  nf_list=(${NUMRES_LIST[*]})"
echo "[setup] jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | xargs -n 2 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1"'

echo "[done] L=1 wide rho×nf sweep (seed=$SEED) finished."
