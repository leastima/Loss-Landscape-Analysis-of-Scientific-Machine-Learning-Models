#!/bin/bash
# Reaction–diffusion + ALM sweep (CPU, 6 workers).
#   rho ∈ {1,5,10,15,20}, num_res ∈ {100,500,1000,2000,10000}, seeds {0,1,2}
#   --L 1  --alm_L 100  --alm_beta 1.2  --alm_iter 50
#   Each seed -> own --set_idx $seed so all three checkpoints are kept.
#   Output: SAVE_PATH (default output_rd_alm_L1_sweep)
#
# Usage:
#   MAX_JOBS=6 PYTHON=/path/python bash scripts/run_reaction_diffusion_alm_L1_sweep.sh

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
MAX_JOBS="${MAX_JOBS:-6}"
EPOCHS="${EPOCHS:-1}"

NU="${NU:-2}"
L_WEIGHT="${L_WEIGHT:-1}"
ALM_L="${ALM_L:-100}"
ALM_BETA="${ALM_BETA:-1.2}"
ALM_ITER="${ALM_ITER:-50}"
ALM_WD="${ALM_WD:-0}"

LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

SAVE_PATH="${SAVE_PATH:-output_rd_alm_L1_sweep}"
LOG_DIR="logs/reaction_diffusion_alm_L1_sweep"

RHO_LIST=(1 5 10 15 20)
NUMRES_LIST=(100 500 1000 2000 10000)
SEEDS=(0 1 2)

mkdir -p "$LOG_DIR"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_one() {
  local seed="$1"; local rho="$2"; local nf="$3"
  local nuf rhof
  nuf=$("$PYTHON" -c "print(float($NU))")
  rhof=$("$PYTHON" -c "print(float($rho))")
  local cell="${SAVE_PATH}/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_${seed}/alm"
  local marker="${cell}/.done_seed${seed}"
  if [[ -f "$marker" ]]; then
    echo "[skip] seed=$seed rho=$rho nf=$nf  (marker: $marker)"
    return 0
  fi
  local log="${LOG_DIR}/seed${seed}_rho${rho}_nf${nf}.log"
  local pp="{\"nu\":${NU}, \"rho\":${rho}}"
  echo "[run ] seed=$seed rho=$rho nf=$nf set_idx=$seed -> $log"
  "$PYTHON" run_experiment.py \
      --save_path "$SAVE_PATH" \
      --pde reaction_diffusion \
      --pde_params "$pp" \
      --new_data \
      --save_model \
      --initial_seed "$seed" \
      --set_idx "$seed" \
      --hc alm \
      --L "$L_WEIGHT" \
      --alm_L "$ALM_L" \
      --alm_beta "$ALM_BETA" \
      --alm_iter "$ALM_ITER" \
      --alm_weight_decay "$ALM_WD" \
      --device 0 \
      --num_res "$nf" \
      --epochs "$EPOCHS" \
      --opt lbfgs \
      --opt_params "$OPT_PARAMS" \
      >"$log" 2>&1
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[FAIL] seed=$seed rho=$rho nf=$nf rc=$rc  (see $log)"
    return $rc
  fi
  mkdir -p "$cell"
  touch "$marker"
  return 0
}
export -f run_one
export PYTHON EPOCHS NU L_WEIGHT ALM_L ALM_BETA ALM_ITER ALM_WD LOG_DIR
export OPT_PARAMS LBFGS_MAX_ITER SAVE_PATH

JOB_LIST=$(for s in "${SEEDS[@]}"; do
  for r in "${RHO_LIST[@]}"; do
    for nf in "${NUMRES_LIST[@]}"; do
      printf '%s %s %s\n' "$s" "$r" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] MAX_JOBS=$MAX_JOBS  PYTHON=$PYTHON  SAVE_PATH=$SAVE_PATH"
echo "[setup] NU=$NU  L=$L_WEIGHT  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER"
echo "[setup] rho_list=(${RHO_LIST[*]})  nf_list=(${NUMRES_LIST[*]})  seeds=(${SEEDS[*]})"
echo "[setup] total jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | \
  xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] reaction_diffusion ALM L=1 sweep finished."
