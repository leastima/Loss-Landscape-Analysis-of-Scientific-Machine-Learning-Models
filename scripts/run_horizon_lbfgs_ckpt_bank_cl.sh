#!/bin/bash
# Stage 1: build LBFGS PINN checkpoint bank for ALM init (same 8×8 grid as ALM sweeps).
# Writes <CKPT_BANK>/b*_hor*_seed*.pt via run_sweep_horizon_physics_cl.py --save-cell-ckpt
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch, torchdiffeq" 2>/dev/null; then
  echo "[error] $PYTHON needs torch and torchdiffeq" >&2
  exit 1
fi

CKPT_BANK="${CKPT_BANK:-lbfgs_ckpt_bank}"
SEEDS="${SEEDS:-0,1,2,3,4}"
LBFGS_MAX="${LBFGS_MAX:-1000}"
LOG_DIR="${LOG_DIR:-logs/horizon_${CKPT_BANK}}"
mkdir -p "$CKPT_BANK" "$LOG_DIR"

echo "[LBFGS bank] out=$CKPT_BANK  seeds=($SEEDS)  max_iter=$LBFGS_MAX"
echo "[LBFGS bank] physics_mode=pinn  (matches sweep_horizon_physics_lbfgs1000_5seeds)"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"
"$PYTHON" run_sweep_horizon_physics_cl.py \
  --out-dir "$CKPT_BANK" \
  --inv-b-values "1,2,4,6,8,10,12,15" \
  --horizon-values "1,2,5,8,10,12,15,20" \
  --seeds "$SEEDS" \
  --physics-mode pinn \
  --optimizer LBFGS \
  --lbfgs-max-iter "$LBFGS_MAX" \
  --epochs 1 \
  --lamb 1.0 \
  --constraint-method penalty \
  --fixed-dt 0.05 \
  --fixed-test-dt 0.05 \
  --test-horizon 20 \
  --save-cell-ckpt \
  --write-case-json-only \
  --skip-existing-cases \
  2>&1 | tee "$LOG_DIR/lbfgs_bank.log"

echo "[done] checkpoints: $CKPT_BANK/*.pt"
echo "Stage 2 ALM: --alm-init-ckpt $CKPT_BANK  (or bash scripts/run_horizon_pinn_alm_lbfgs_physics_8x8.sh)"
