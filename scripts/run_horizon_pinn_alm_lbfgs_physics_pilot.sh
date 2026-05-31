#!/bin/bash
# Quick pilot: pinn_alm with constraint on PHYSICS (alm_target=physics).
# Same ALM hyperparams as data sweep; smaller (inv_b, horizon) grid × 3 seeds.
# Init from lbfgs_ckpt_bank. Does not overwrite data-ALM or full LBFGS sweeps.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch, torchdiffeq" 2>/dev/null; then
  echo "[error] $PYTHON needs torch and torchdiffeq" >&2
  exit 1
fi

CKPT_BANK="${CKPT_BANK:-lbfgs_ckpt_bank}"
if [[ ! -d "$CKPT_BANK" ]]; then
  if [[ -d sweep_horizon_physics_lbfgs1000_5seeds/checkpoints ]]; then
    ln -sf "$(pwd)/sweep_horizon_physics_lbfgs1000_5seeds/checkpoints" "$CKPT_BANK"
  else
    echo "[error] missing $CKPT_BANK" >&2
    exit 1
  fi
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_pinn_alm_lbfgs_physics_pilot_3seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

# Pilot cells (1/b, T_train) — not a full Cartesian product:
#   10,10 | 8,5 | 1,20 | 4,2
PAIRS="${PAIRS:-10:10 8:5 1:20 4:2}"
SEEDS="${SEEDS:-0,1,2}"

OPTIMIZER="${OPTIMIZER:-LBFGS}"
INNER_STEP="${INNER_STEP:-1}"
LBFGS_MAX="${LBFGS_MAX:-100}"
OUTER="${OUTER:-100}"
ALM_PENALTY="${ALM_PENALTY:-1}"
ALM_GROWTH="${ALM_GROWTH:-1.01}"
WARMUP="${WARMUP:-0}"

echo "[ALM] alm_target=physics  (minimize L_data, constrain ODE residual)"
echo "[ALM] physics_mode=pinn_alm  init=$CKPT_BANK  out=$OUT_DIR"
echo "[ALM] optimizer=$OPTIMIZER  mu0=$ALM_PENALTY  growth=1.05  outer=$OUTER  inner_step=$INNER_STEP"
echo "[ALM] pairs=($PAIRS)  seeds=($SEEDS)"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"
RUN_PLOT_AT_END="${RUN_PLOT_AT_END:-1}"
export RUN_PLOT_AT_END

: >"$LOG_DIR/sweep.log"
for pair in $PAIRS; do
  ib="${pair%%:*}"
  hor="${pair##*:}"
  echo "[cell] 1/b=$ib  T_train=$hor" | tee -a "$LOG_DIR/sweep.log"
  "$PYTHON" run_sweep_horizon_physics_cl.py \
    --out-dir "$OUT_DIR" \
    --inv-b-values "$ib" \
    --horizon-values "$hor" \
    --seeds "$SEEDS" \
    --physics-mode pinn_alm \
    --alm-target physics \
    --alm-penalty "$ALM_PENALTY" \
    --alm-penalty-growth "$ALM_GROWTH" \
    --alm-outer-iters "$OUTER" \
    --alm-inner-step "$INNER_STEP" \
    --alm-uncon-weight 1.0 \
    --alm-warmup-epochs "$WARMUP" \
    --alm-init-ckpt "$CKPT_BANK" \
    --optimizer "$OPTIMIZER" \
    --lbfgs-max-iter "$LBFGS_MAX" \
    --epochs 1 \
    --learning-rate 1e-3 \
    --batch-size 32 \
    --lamb 1.0 \
    --constraint-method penalty \
    --fixed-dt 0.05 \
    --fixed-test-dt 0.05 \
    --test-horizon 20 \
    --log-loss-every 10 \
    --skip-existing-cases \
    2>&1 | tee -a "$LOG_DIR/sweep.log"
done

echo "[done] $OUT_DIR"
if [[ "$RUN_PLOT_AT_END" == "1" ]]; then
  "$PYTHON" scripts/compare_horizon_alm_physics_pilot.py \
    --alm-dir "$OUT_DIR" \
    --lbfgs-dir sweep_horizon_physics_lbfgs1000_5seeds \
    --alm-data-dir sweep_horizon_physics_pinn_alm_lbfgs_data_5seeds \
    --out "$OUT_DIR/pilot_comparison.json" || true
fi
