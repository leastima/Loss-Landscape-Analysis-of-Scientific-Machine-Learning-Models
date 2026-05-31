#!/bin/bash
# RD + ALM full grid (same ALM as tuned b105 sweep):
#   rho ∈ {1,2,3,5,7,10,15,20,25,30}
#   num_res ∈ {1,5,10,50,100,500,1000,2000,5000,10000}
#   seeds 0–4 (set_idx = initial_seed)
#
# ALM: --L 1  --alm_L 100  --alm_beta 1.05  --alm_iter 200  --alm_hc 30  --alm_mu 2  (nu=2, LBFGS)
# Jobs: 10 × 10 × 5 = 500
#
# Skips cells already finished under SAVE_PATH. Also reuses (symlink) completed cells from
# LEGACY_SAVE when rho/nf overlap the prior rho5–20 × nf50–5000 b105 sweep.
#
# SAVE_PATH default: output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds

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
ALM_L="${ALM_L:-100}"
ALM_BETA="${ALM_BETA:-1.05}"
ALM_ITER="${ALM_ITER:-200}"
ALM_WD="${ALM_WD:-0}"
ALM_HC="${ALM_HC:-30}"
ALM_MU="${ALM_MU:-2}"

LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

SAVE_PATH="${SAVE_PATH:-output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds}"
LEGACY_SAVE="${LEGACY_SAVE:-output_rd_alm_rho5_10_15_20_nf5_almL100_b105_i200_5seeds}"
_SAVE_TAG="${SAVE_PATH##*/}"
LOG_DIR="${LOG_DIR:-logs/reaction_diffusion_${_SAVE_TAG}}"

SEEDS_STR="${SEEDS:-0 1 2 3 4}"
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
  echo "${root}/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_${seed}/alm/.done_seed${seed}"
}

try_link_legacy() {
  local seed="$1" rho="$2" nf="$3"
  local legacy_alm new_alm legacy_marker
  legacy_alm="$(cell_marker "$LEGACY_SAVE" "$seed" "$rho" "$nf")"
  legacy_alm="${legacy_alm%/.done_seed${seed}}"
  legacy_marker="${legacy_alm}/.done_seed${seed}"
  new_alm="$(cell_marker "$SAVE_PATH" "$seed" "$rho" "$nf")"
  new_alm="${new_alm%/.done_seed${seed}}"

  if [[ ! -f "$legacy_marker" ]]; then
    return 1
  fi
  if [[ -e "$new_alm" ]]; then
    return 0
  fi
  mkdir -p "$(dirname "$new_alm")"
  ln -sfn "$(cd "$legacy_alm" && pwd)" "$new_alm"
  echo "[link] seed=$seed rho=$rho nf=$nf  <- $LEGACY_SAVE"
  return 0
}

run_one() {
  local seed="$1" rho="$2" nf="$3"
  local marker
  marker="$(cell_marker "$SAVE_PATH" "$seed" "$rho" "$nf")"
  if [[ -f "$marker" ]]; then
    echo "[skip] seed=$seed rho=$rho nf=$nf"
    return 0
  fi
  if try_link_legacy "$seed" "$rho" "$nf"; then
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
      --hc alm \
      --L "$L_WEIGHT" \
      --alm_mu "$ALM_MU" \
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
    echo "[FAIL] seed=$seed rho=$rho nf=$nf rc=$rc  (see $log)"
    return $rc
  fi
  mkdir -p "$(dirname "$marker")"
  touch "$marker"
  return 0
}
export -f run_one try_link_legacy cell_marker
export PYTHON EPOCHS NU L_WEIGHT ALM_MU ALM_L ALM_BETA ALM_ITER ALM_WD ALM_HC
export OPT_PARAMS LBFGS_MAX_ITER SAVE_PATH LEGACY_SAVE LOG_DIR

JOB_LIST=$(for seed in "${SEED_ARRAY[@]}"; do
  for rho in "${RHO_LIST[@]}"; do
    for nf in "${NF_LIST[@]}"; do
      printf '%s %s %s\n' "$seed" "$rho" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] SAVE_PATH=$SAVE_PATH  LEGACY_SAVE=$LEGACY_SAVE  MAX_JOBS=$MAX_JOBS"
echo "[setup] rho=(${RHO_LIST[*]})  nf=(${NF_LIST[*]})  seeds=(${SEED_ARRAY[*]})"
echo "[setup] L=$L_WEIGHT  alm_mu=$ALM_MU  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER  ALM_HC=$ALM_HC"
echo "[setup] jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] alm_L=${ALM_L} beta=${ALM_BETA} iter=${ALM_ITER} sweep finished."

if [[ "${RUN_PLOT_AT_END:-1}" == "1" ]]; then
  echo "[plot] trim-by-loss phase plots ..."
  bash "$ROOT/scripts/plot_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds_trim_loss.sh" || true
  echo "[plot] done."
fi
