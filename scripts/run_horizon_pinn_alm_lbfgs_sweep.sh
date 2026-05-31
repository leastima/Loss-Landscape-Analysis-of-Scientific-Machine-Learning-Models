#!/bin/bash
# Neural ODE PINN-ALM: init from LBFGS sweep ckpts, LBFGS inner ALM (full-batch).
# Grid matches sweep_horizon_physics_lbfgs1000_5seeds (8×8 × 5 seeds).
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
    echo "[setup] linked $CKPT_BANK -> sweep_horizon_physics_lbfgs1000_5seeds/checkpoints"
  else
    echo "[error] missing $CKPT_BANK and sweep_horizon_physics_lbfgs1000_5seeds/checkpoints" >&2
    exit 1
  fi
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_pinn_alm_lbfgs_data_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

# LBFGS inner: 1 full-batch step per outer, max_iter=100 per step.
INNER_STEP="${INNER_STEP:-1}"
LBFGS_MAX="${LBFGS_MAX:-100}"
OUTER="${OUTER:-100}"
WARMUP="${WARMUP:-0}"

echo "[ALM] physics_mode=pinn_alm  alm_target=data  init=$CKPT_BANK"
echo "[ALM] mu0=10 rho=1.05 outer=$OUTER inner_lbfgs_steps=$INNER_STEP max_iter=$LBFGS_MAX warmup=$WARMUP"
echo "[ALM] out=$OUT_DIR"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"
"$PYTHON" run_sweep_horizon_physics_cl.py \
  --out-dir "$OUT_DIR" \
  --inv-b-values "1,2,4,6,8,10,12,15" \
  --horizon-values "1,2,5,8,10,12,15,20" \
  --seeds "0,1,2,3,4" \
  --physics-mode pinn_alm \
  --alm-target data \
  --alm-penalty 10 \
  --alm-penalty-growth 1.05 \
  --alm-outer-iters "$OUTER" \
  --alm-inner-step "$INNER_STEP" \
  --alm-uncon-weight 1.0 \
  --alm-warmup-epochs "$WARMUP" \
  --alm-init-ckpt "$CKPT_BANK" \
  --optimizer LBFGS \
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
  2>&1 | tee "$LOG_DIR/sweep.log"

echo "[done] heatmaps + $OUT_DIR/phase_plot/"
