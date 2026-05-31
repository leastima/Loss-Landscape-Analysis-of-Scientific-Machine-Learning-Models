#!/bin/bash
# Two-stage: (1) LBFGS PINN ckpt bank  (2) pinn_alm + alm_target=physics from that bank.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CKPT_BANK="${CKPT_BANK:-lbfgs_ckpt_bank}"
SEEDS="${SEEDS:-0,1,2}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_pinn_alm_lbfgs_physics_run}"

echo "=== Stage 1: LBFGS checkpoint bank ==="
CKPT_BANK="$CKPT_BANK" SEEDS="$SEEDS" bash scripts/run_horizon_lbfgs_ckpt_bank_cl.sh

echo "=== Stage 2: ALM (physics constraint) ==="
CKPT_BANK="$CKPT_BANK" \
  OUT_DIR="$OUT_DIR" \
  SEEDS="$SEEDS" \
  bash scripts/run_horizon_pinn_alm_lbfgs_physics_8x8.sh

echo "[done] LBFGS bank=$CKPT_BANK  ALM out=$OUT_DIR"
