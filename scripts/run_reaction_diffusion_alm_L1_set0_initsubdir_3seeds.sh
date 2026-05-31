#!/bin/bash
# RD + ALM: rho ∈ {1,5,10,15,20}, num_res ∈ {100,500,1000,2000,5000},
#   fixed --set_idx 0 (same train_0.pt), three weight inits --initial_seed 0 1 2,
#   each run saves under .../set_0/alm/init_<initial_seed>/  (--alm_init_subdir).
# ALM: --L 1  --alm_L 100  --alm_beta 1.2  --alm_iter 50  --alm_hc 30
#
# Jobs: 3 inits × 5 rho × 5 nf = 75
# SAVE_PATH default: output_rd_alm_L1_set0_init012_nf5_rho5
#
# Phase plot (mean over init_0, init_1, init_2):
#   python scripts/plot_rd_alm_L1_phaseplots.py \
#     --results_root output_rd_alm_L1_set0_init012_nf5_rho5 \
#     --rho 1 5 10 15 20 --nf 100 500 1000 2000 5000 --set_idx 0 --init_seeds 0 1 2 \
#     --plots pinn test alm --run_label 'L=1, alm_L=100, β=1.2, iter=50; set_idx=0; mean init 0–2'
#   python scripts/plot_rd_phaseplot_dashboard.py \
#     --results_root output_rd_alm_L1_set0_init012_nf5_rho5 \
#     --rho 1 5 10 15 20 --nf 100 500 1000 2000 5000 --set_idx 0 --init_seeds 0 1 2 \
#     --run_label 'L=1, alm_L=100, β=1.2, iter=50; set_idx=0; mean init 0–2'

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

SET_IDX="${SET_IDX:-0}"
SAVE_PATH="${SAVE_PATH:-output_rd_alm_L1_set0_init012_nf5_rho5}"
_SAVE_TAG="${SAVE_PATH##*/}"
LOG_DIR="${LOG_DIR:-logs/reaction_diffusion_${_SAVE_TAG}}"

RHO_LIST=(1 5 10 15 20)
NUMRES_LIST=(100 500 1000 2000 5000)
SEEDS_STR="${SEEDS:-0 1 2}"
read -r -a INIT_ARRAY <<< "$SEEDS_STR"

mkdir -p "$LOG_DIR"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_one() {
  local init="$1" rho="$2" nf="$3"
  local nuf rhof
  nuf=$("$PYTHON" -c "print(float($NU))")
  rhof=$("$PYTHON" -c "print(float($rho))")
  local cell="${SAVE_PATH}/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_${SET_IDX}/alm/init_${init}"
  local marker="${cell}/.done_init${init}"
  if [[ -f "$marker" ]]; then
    echo "[skip] init=$init rho=$rho nf=$nf"
    return 0
  fi
  local log="${LOG_DIR}/init${init}_rho${rho}_nf${nf}.log"
  local pp="{\"nu\":${NU}, \"rho\":${rho}}"
  echo "[run ] set_idx=$SET_IDX init=$init rho=$rho nf=$nf -> $log"
  "$PYTHON" run_experiment.py \
      --save_path "$SAVE_PATH" \
      --pde reaction_diffusion \
      --pde_params "$pp" \
      --new_data \
      --save_model \
      --initial_seed "$init" \
      --set_idx "$SET_IDX" \
      --alm_init_subdir \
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
    echo "[FAIL] init=$init rho=$rho nf=$nf rc=$rc  (see $log)"
    return $rc
  fi
  mkdir -p "$cell"
  touch "$marker"
  return 0
}
export -f run_one
export PYTHON EPOCHS NU L_WEIGHT ALM_L ALM_BETA ALM_ITER ALM_WD ALM_HC LOG_DIR SET_IDX
export OPT_PARAMS LBFGS_MAX_ITER SAVE_PATH

JOB_LIST=$(for init in "${INIT_ARRAY[@]}"; do
  for r in "${RHO_LIST[@]}"; do
    for nf in "${NUMRES_LIST[@]}"; do
      printf '%s %s %s\n' "$init" "$r" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] SAVE_PATH=$SAVE_PATH  MAX_JOBS=$MAX_JOBS  SET_IDX=$SET_IDX"
echo "[setup] initial_seeds (init_* dirs)=(${INIT_ARRAY[*]})"
echo "[setup] L=$L_WEIGHT  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER  ALM_HC=$ALM_HC"
echo "[setup] rho_list=(${RHO_LIST[*]})  nf_list=(${NUMRES_LIST[*]})"
echo "[setup] jobs=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] set_idx=$SET_IDX init-subdir sweep inits=(${INIT_ARRAY[*]}) finished."
