#!/bin/bash
# Supplement same setup as run_reaction_diffusion_alm_L1_rho2481215_L1b105i50_5seeds.sh
# into the SAME SAVE_PATH so phase plots can use one results_root with expanded grid:
#
#   (A) rho ∈ {2,4,8,12,15} × num_res ∈ {2000,10000}  — 5×2×5 = 50 jobs
#   (B) rho ∈ {20,25} × num_res ∈ {50,100,500,1000,5000,2000,10000}  — 2×7×5 = 70 jobs
#
# ALM: --L 1  --alm_L 1  --alm_beta 1.05  --alm_iter 50  --alm_hc 30
# Seeds: 0–4, set_idx = initial_seed
# Total new jobs: 120 (skips if .done_seed* already present)
#
# After finish, plot with e.g.:
#   --rho 2 4 8 12 15 20 25 --nf 50 100 500 1000 2000 5000 10000 --set_idx 0 1 2 3 4
# For rho=30 only (merge into same SAVE_PATH): scripts/run_reaction_diffusion_alm_L1_rho30_L1b105i50_5seeds.sh
#   then add 30 to --rho in plot commands.

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  echo "[error] $PYTHON cannot import torch; set PYTHON= to your env's python." >&2
  exit 1
fi
MAX_JOBS="${MAX_JOBS:-6}"
EPOCHS="${EPOCHS:-1}"

NU="${NU:-2}"
L_WEIGHT="${L_WEIGHT:-1}"
ALM_L="${ALM_L:-1}"
ALM_BETA="${ALM_BETA:-1.05}"
ALM_ITER="${ALM_ITER:-50}"
ALM_WD="${ALM_WD:-0}"
ALM_HC="${ALM_HC:-30}"

LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

SAVE_PATH="${SAVE_PATH:-output_rd_alm_L1_rho2481215_L1b105i50_5seeds}"
_SAVE_TAG="${SAVE_PATH##*/}"
LOG_DIR="${LOG_DIR:-logs/reaction_diffusion_${_SAVE_TAG}}"

SEEDS_STR="${SEEDS:-0 1 2 3 4}"
read -r -a SEED_ARRAY <<< "$SEEDS_STR"

RHO_A=(2 4 8 12 15)
NF_A=(2000 10000)
RHO_B=(20 25)
NF_B=(50 100 500 1000 5000 2000 10000)

mkdir -p "$LOG_DIR"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_one() {
  local seed="$1" rho="$2" nf="$3"
  local nuf rhof
  nuf=$("$PYTHON" -c "print(float($NU))")
  rhof=$("$PYTHON" -c "print(float($rho))")
  local cell="${SAVE_PATH}/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_${seed}/alm"
  local marker="${cell}/.done_seed${seed}"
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
    echo "[FAIL] seed=$seed rho=$rho nf=$nf rc=$rc  (see $log)"
    return $rc
  fi
  mkdir -p "$cell"
  touch "$marker"
  return 0
}
export -f run_one
export PYTHON EPOCHS NU L_WEIGHT ALM_L ALM_BETA ALM_ITER ALM_WD ALM_HC LOG_DIR
export OPT_PARAMS LBFGS_MAX_ITER SAVE_PATH

JOB_LIST=$(for seed in "${SEED_ARRAY[@]}"; do
  for r in "${RHO_A[@]}"; do
    for nf in "${NF_A[@]}"; do
      printf '%s %s %s\n' "$seed" "$r" "$nf"
    done
  done
done
for seed in "${SEED_ARRAY[@]}"; do
  for r in "${RHO_B[@]}"; do
    for nf in "${NF_B[@]}"; do
      printf '%s %s %s\n' "$seed" "$r" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] SAVE_PATH=$SAVE_PATH  MAX_JOBS=$MAX_JOBS  supplement grid (rho 20,25 + nf 2000,10000 + cross)"
echo "[setup] SEEDS=(${SEED_ARRAY[*]})  L=$L_WEIGHT  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER  ALM_HC=$ALM_HC"
echo "[setup] jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] supplement sweep finished."
