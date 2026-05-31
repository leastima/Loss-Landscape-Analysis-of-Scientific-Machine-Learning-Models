#!/bin/bash
# RD + plain LBFGS on modified IC: u(x,0) = exp(-2*(x-pi)^2)
# Grid (same as phase-plot figure):
#   rho ∈ {1,2,3,5,7,10,15,20,25,30}
#   num_res ∈ {1,5,10,50,100,500,1000,2000,5000,10000}
#   seeds 0–2 (3 seeds)
#
# Optimizer: LBFGS max_iter=10000, epochs=1, L=1, hc=lbfgs (no ALM).
# Hessian max eigenvalue saved in base_metrics.npy -> metrics['after']['hessian_max_eigenvalue']
#
# SAVE_PATH default (does not touch output_rd_alm_*):
#   output_rd_lbfgs_icexp2_rho1to30_nf1to10000_3seeds

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  echo "[error] $PYTHON cannot import torch; set PYTHON= to your env's python." >&2
  exit 1
fi

MAX_JOBS="${MAX_JOBS:-5}"
EPOCHS="${EPOCHS:-1}"
NU="${NU:-2}"
L_WEIGHT="${L_WEIGHT:-1}"
LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"
HC="${HC:-lbfgs}"

SAVE_PATH="${SAVE_PATH:-output_rd_lbfgs_icexp2_rho1to30_nf1to10000_3seeds}"
_SAVE_TAG="${SAVE_PATH##*/}"
LOG_DIR="${LOG_DIR:-logs/reaction_diffusion_${_SAVE_TAG}}"

SEEDS_STR="${SEEDS:-0 1 2}"
read -r -a SEED_ARRAY <<< "$SEEDS_STR"
RHO_LIST=(1 2 3 5 7 10 15 20 25 30)
NF_LIST=(1 5 10 50 100 500 1000 2000 5000 10000)

mkdir -p "$LOG_DIR" "$SAVE_PATH"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cell_marker() {
  local root="$1" seed="$2" rho="$3" nf="$4"
  local nuf rhof
  nuf=$("$PYTHON" -c "print(float($NU))")
  rhof=$("$PYTHON" -c "print(float($rho))")
  echo "${root}/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_${seed}/${HC}/.done_seed${seed}"
}

run_one() {
  local seed="$1" rho="$2" nf="$3"
  local marker
  marker="$(cell_marker "$SAVE_PATH" "$seed" "$rho" "$nf")"
  if [[ -f "$marker" ]]; then
    echo "[skip] seed=$seed rho=$rho nf=$nf"
    return 0
  fi

  local log="${LOG_DIR}/seed${seed}_rho${rho}_nf${nf}.log"
  local pp="{\"nu\":${NU}, \"rho\":${rho}}"
  echo "[run ] seed=$seed rho=$rho nf=$nf -> $log"
  "$PYTHON" run_experiment.py \
      --save_path "$SAVE_PATH" \
      --pde reaction_diffusion \
      --pde_params "$pp" \
      --new_data \
      --save_model \
      --initial_seed "$seed" \
      --set_idx "$seed" \
      --hc "$HC" \
      --L "$L_WEIGHT" \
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
  mkdir -p "$(dirname "$marker")"
  touch "$marker"
  return 0
}
export -f run_one cell_marker
export PYTHON EPOCHS NU L_WEIGHT OPT_PARAMS HC SAVE_PATH LOG_DIR

JOB_LIST=$(for seed in "${SEED_ARRAY[@]}"; do
  for rho in "${RHO_LIST[@]}"; do
    for nf in "${NF_LIST[@]}"; do
      printf '%s %s %s\n' "$seed" "$rho" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] SAVE_PATH=$SAVE_PATH  HC=$HC  MAX_JOBS=$MAX_JOBS"
echo "[setup] IC: exp(-2*(x-pi)^2)  nu=$NU  L=$L_WEIGHT  LBFGS max_iter=$LBFGS_MAX_ITER"
echo "[setup] rho=(${RHO_LIST[*]})  nf=(${NF_LIST[*]})  seeds=(${SEED_ARRAY[*]})"
echo "[setup] jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] RD LBFGS icexp2 sweep finished."

if [[ "${RUN_PLOT_AT_END:-1}" == "1" ]]; then
  echo "[plot] phase plots (train loss + log Hessian max eig) ..."
  bash "$ROOT/scripts/plot_rd_lbfgs_icexp2_phaseplots.sh" || true
fi
