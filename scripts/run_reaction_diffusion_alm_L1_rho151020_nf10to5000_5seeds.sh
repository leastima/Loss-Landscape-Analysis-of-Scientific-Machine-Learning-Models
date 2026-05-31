#!/bin/bash
# RD + ALM: rho ∈ {1,5,10,15,20}, num_res ∈ {10,50,100,500,1000,2000,5000},
#   multiple seeds: same --set_idx and --initial_seed per run (default 0–4).
# Same training setup as rho51015_nf4:
#   --L 1  --alm_L 100  --alm_beta 1.2  --alm_iter 50  --alm_hc 30
#
# Default: SAVE_PATH=output_rd_alm_L1_rho151020_nf10to5000_5seeds  (175 jobs = 5×5×7)
# To reuse the old tree that already has set_5 for all cells, run:
#   SAVE_PATH=output_rd_alm_L1_rho151020_nf10to5000_seed5 SEEDS="0 1 2 3 5" bash scripts/run_..._5seeds.sh
#   (then phase plots use --set_idx 0 1 2 3 5)
#
# Checkpoints per cell: .../set_<seed>/alm/model_pre_alm.pt , seed_<seed>.pt
#
# Phase plot (mean over all listed seeds):
#   python scripts/plot_rd_alm_L1_phaseplots.py \
#     --results_root output_rd_alm_L1_rho151020_nf10to5000_5seeds \
#     --rho 1 5 10 15 20 --nf 10 50 100 500 1000 2000 5000 --set_idx 0 1 2 3 4 \
#     --plots pinn test alm --run_label 'L=1, alm_L=100, β=1.2, iter=50; mean seeds 0–4'
#   python scripts/plot_rd_phaseplot_dashboard.py \
#     --results_root output_rd_alm_L1_rho151020_nf10to5000_5seeds \
#     --rho 1 5 10 15 20 --nf 10 50 100 500 1000 2000 5000 --set_idx 0 1 2 3 4 \
#     --run_label 'L=1, alm_L=100, β=1.2, iter=50; mean seeds 0–4'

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
ALM_L="${ALM_L:-100}"
ALM_BETA="${ALM_BETA:-1.2}"
ALM_ITER="${ALM_ITER:-50}"
ALM_WD="${ALM_WD:-0}"
ALM_HC="${ALM_HC:-30}"

LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

SAVE_PATH="${SAVE_PATH:-output_rd_alm_L1_rho151020_nf10to5000_5seeds}"
_SAVE_TAG="${SAVE_PATH##*/}"
LOG_DIR="${LOG_DIR:-logs/reaction_diffusion_${_SAVE_TAG}}"

RHO_LIST=(1 5 10 15 20)
NUMRES_LIST=(10 50 100 500 1000 2000 5000)
# Space-separated list (override: SEEDS="0 1 2 3 5")
SEEDS_STR="${SEEDS:-0 1 2 3 4}"
read -r -a SEED_ARRAY <<< "$SEEDS_STR"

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
  for r in "${RHO_LIST[@]}"; do
    for nf in "${NUMRES_LIST[@]}"; do
      printf '%s %s %s\n' "$seed" "$r" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] SAVE_PATH=$SAVE_PATH  MAX_JOBS=$MAX_JOBS"
echo "[setup] SEEDS=(${SEED_ARRAY[*]})"
echo "[setup] L=$L_WEIGHT  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER  ALM_HC=$ALM_HC"
echo "[setup] rho_list=(${RHO_LIST[*]})  nf_list=(${NUMRES_LIST[*]})"
echo "[setup] jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] L=1 rho×nf sweep seeds=(${SEED_ARRAY[*]}) finished."
