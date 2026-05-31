#!/bin/bash
# CL sweep (efficient): train only to max 1/b=15, save every stage; eval/plot all columns from ckpts.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_cl_lbfgs500_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR" "$OUT_DIR/checkpoints"

INV_B="1 2 4 6 8 10 12 15"
HOR="1 2 5 8 10 12 15 20"

# Fixed collocation: physics = same (theta,omega) for L3, only damp_b changes; data loss still per-stage b.
# Use: FIXED_COLL=physics  or  FIXED_COLL=all  (fix data targets too)
FIXED_COLL="${FIXED_COLL:-none}"

echo "[CL] mode=both: train-max to 1/b=15; fixed_collocation=$FIXED_COLL"
"$PYTHON" run_horizon_cl_lbfgs.py \
  --mode both \
  --out-dir "$OUT_DIR" \
  --inv-b $INV_B \
  --max-train-inv-b 15 \
  --train-horizon $HOR \
  --seeds 0 1 2 3 4 \
  --physics-mode pinn \
  --lamb 1.0 \
  --fixed-collocation "$FIXED_COLL" \
  --curriculum-start-inv-b 1.0 \
  --curriculum-step-inv-b 0.25 \
  --lbfgs-max-iter 500 \
  --test-horizon 20 \
  --fixed-dt 0.05 \
  --fixed-test-dt 0.05 \
  --skip-existing \
  2>&1 | tee "$LOG_DIR/sweep.log"

echo "[done] $OUT_DIR"
