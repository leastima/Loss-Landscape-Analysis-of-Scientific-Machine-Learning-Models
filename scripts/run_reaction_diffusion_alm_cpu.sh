#!/bin/bash
# =====================================================
# CPU sweep for Reaction–Diffusion PDE + ALM (no nvidia-smi).
#
#   - nu fixed (default 2.0)
#   - 10 rho × 10 num_res × 3 seeds = 300 cells (all share --set_idx 0)
#   - per-seed completion is tracked by an empty marker file
#     ${cell}/.done_seed${seed}; the cell is skipped only when the SAME-seed
#     marker exists. Different seeds overwrite each other's base_metrics.npy /
#     model_*.pt artifacts on disk (last seed wins), but every seed still gets
#     to train.
#   - up to MAX_JOBS=6 concurrent python processes (defaults to 6)
#   - each child uses OMP=MKL=BLAS=1 thread to avoid CPU oversubscription
#   - per-cell log under logs/reaction_diffusion_alm/
#
# Defaults match sh/alm/reaction.sh ALM params plus LBFGS max_iter=10000
# (the same setting used in scripts/run_wave_alm_cpu.sh).
#
# Override defaults:
#   MAX_JOBS=4 PYTHON=/path/python NU=2 ALM_ITER=100 LBFGS_MAX_ITER=10000 \
#     bash scripts/run_reaction_diffusion_alm_cpu.sh
# =====================================================

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
MAX_JOBS="${MAX_JOBS:-6}"
EPOCHS="${EPOCHS:-1}"

# ALM params: same as sh/alm/reaction.sh
NU="${NU:-2}"
L_WEIGHT="${L_WEIGHT:-1}"
ALM_L="${ALM_L:-100}"
ALM_BETA="${ALM_BETA:-1.1}"
ALM_ITER="${ALM_ITER:-50}"
ALM_WD="${ALM_WD:-0}"

# LBFGS inner line-search budget per .step() call (used by pretrain step + each ALM outer iter)
LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

RHO_LIST=(1 2 3 5 7 10 15 20 25 30)
NUMRES_LIST=(1 5 10 50 100 500 1000 2000 5000 10000)
SEEDS=(0 1 2)

LOG_DIR="logs/reaction_diffusion_alm"
mkdir -p "$LOG_DIR"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_one() {
  local seed="$1"; local rho="$2"; local nf="$3"
  # run_experiment.py builds folder as f"nu_{float(nu)}_rho_{float(rho)}".
  # All seeds share --set_idx 0, so each seed overwrites the same cell on disk;
  # to still let every seed actually train we track completion per seed via
  # ${cell}/.done_seed${seed}.
  local nuf rhof
  nuf=$("$PYTHON" -c "print(float($NU))")
  rhof=$("$PYTHON" -c "print(float($rho))")
  local cell="output/system_reaction_diffusion/N_f_${nf}/nu_${nuf}_rho_${rhof}/set_0/alm"
  local marker="${cell}/.done_seed${seed}"
  if [[ -f "$marker" ]]; then
    echo "[skip] seed=$seed rho=$rho nf=$nf  (marker: $marker)"
    return 0
  fi
  local log="${LOG_DIR}/seed${seed}_rho${rho}_nf${nf}.log"
  local pp="{\"nu\":${NU}, \"rho\":${rho}}"
  echo "[run ] seed=$seed rho=$rho nf=$nf -> $log"
  "$PYTHON" run_experiment.py \
      --save_path output \
      --pde reaction_diffusion \
      --pde_params "$pp" \
      --new_data \
      --save_model \
      --initial_seed "$seed" \
      --set_idx 0 \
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
export OPT_PARAMS LBFGS_MAX_ITER

# build job list as "seed rho nf" lines and pipe to xargs -P
JOB_LIST=$(for s in "${SEEDS[@]}"; do
  for r in "${RHO_LIST[@]}"; do
    for nf in "${NUMRES_LIST[@]}"; do
      printf '%s %s %s\n' "$s" "$r" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] MAX_JOBS=$MAX_JOBS  PYTHON=$PYTHON  EPOCHS=$EPOCHS"
echo "[setup] NU=$NU  ALM_L=$ALM_L  ALM_BETA=$ALM_BETA  ALM_ITER=$ALM_ITER"
echo "[setup] LBFGS_MAX_ITER=$LBFGS_MAX_ITER  OPT_PARAMS=$OPT_PARAMS"
echo "[setup] rho_list=(${RHO_LIST[*]})"
echo "[setup] nf_list=(${NUMRES_LIST[*]})  seeds=(${SEEDS[*]})"
echo "[setup] total cells=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | \
  xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] reaction_diffusion ALM sweep finished."
