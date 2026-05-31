#!/bin/bash
# =====================================================
# CPU sweep for Wave PDE + ALM (no nvidia-smi).
#   - 8 c × 10 num_res × 3 seeds = 240 cells
#   - up to MAX_JOBS=6 concurrent python processes (defaults to 6)
#   - each child uses OMP=MKL=BLAS=1 thread to avoid CPU oversubscription
#   - skips a cell whose base_metrics.npy already exists (resume-friendly)
#   - per-cell log under logs/wave_alm/
# Override defaults:
#   MAX_JOBS=4 PYTHON=/path/python EPOCHS=1 ALM_ITER=10 bash scripts/run_wave_alm_cpu.sh
# =====================================================

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
MAX_JOBS="${MAX_JOBS:-6}"
EPOCHS="${EPOCHS:-1}"
ALM_ITER="${ALM_ITER:-10}"
ALM_L="${ALM_L:-100}"
ALM_BETA="${ALM_BETA:-2}"
L_WEIGHT="${L_WEIGHT:-1}"
ALM_WD="${ALM_WD:-0}"
# LBFGS inner line-search budget per .step() call. Pretrain uses one step;
# each ALM outer iter also runs one step. Both phases share the same opt_params.
LBFGS_MAX_ITER="${LBFGS_MAX_ITER:-10000}"
OPT_PARAMS="${OPT_PARAMS:-{\"max_iter\": ${LBFGS_MAX_ITER}}}"

C_LIST=(0.1 0.5 1 2 3 4 5 6)
NUMRES_LIST=(5 10 50 100 250 500 1000 2000 5000 10000)
SEEDS=(0 1 2)

LOG_DIR="logs/wave_alm"
mkdir -p "$LOG_DIR"

export WANDB_MODE=offline
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

run_one() {
  local seed="$1"; local c="$2"; local nf="$3"
  # run_experiment.py builds folder as f"beta_{float(beta)}_c_{float(c)}"
  local cf
  cf=$("$PYTHON" -c "print(float($c))")
  local cell="output/system_wave/N_f_${nf}/beta_2.0_c_${cf}/set_0/alm"
  if [[ -f "${cell}/base_metrics.npy" ]]; then
    echo "[skip] seed=$seed c=$c nf=$nf  (exists: ${cell}/base_metrics.npy)"
    return 0
  fi
  local log="${LOG_DIR}/seed${seed}_c${c}_nf${nf}.log"
  local pp="{\"beta\":2, \"c\":${c}}"
  echo "[run ] seed=$seed c=$c nf=$nf -> $log"
  "$PYTHON" run_experiment.py \
      --save_path output \
      --pde wave \
      --pde_params "$pp" \
      --new_data \
      --save_model \
      --initial_seed "$seed" \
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
    echo "[FAIL] seed=$seed c=$c nf=$nf rc=$rc  (see $log)"
  fi
  return $rc
}
export -f run_one
export PYTHON EPOCHS ALM_ITER ALM_L ALM_BETA L_WEIGHT ALM_WD LOG_DIR
export OPT_PARAMS LBFGS_MAX_ITER

# build job list as "seed c nf" lines and pipe to xargs -P
JOB_LIST=$(for s in "${SEEDS[@]}"; do
  for c in "${C_LIST[@]}"; do
    for nf in "${NUMRES_LIST[@]}"; do
      printf '%s %s %s\n' "$s" "$c" "$nf"
    done
  done
done)

TOTAL=$(printf '%s\n' "$JOB_LIST" | wc -l | tr -d ' ')
echo "[setup] MAX_JOBS=$MAX_JOBS  PYTHON=$PYTHON  EPOCHS=$EPOCHS  ALM_ITER=$ALM_ITER"
echo "[setup] LBFGS_MAX_ITER=$LBFGS_MAX_ITER  OPT_PARAMS=$OPT_PARAMS"
echo "[setup] total cells=$TOTAL  log_dir=$LOG_DIR"

printf '%s\n' "$JOB_LIST" | \
  xargs -n 3 -P "$MAX_JOBS" bash -c 'run_one "$0" "$1" "$2"'

echo "[done] wave ALM sweep finished."
