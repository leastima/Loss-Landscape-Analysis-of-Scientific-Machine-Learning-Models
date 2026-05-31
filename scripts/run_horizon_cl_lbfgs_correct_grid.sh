#!/bin/bash
# Neural ODE + PINN: curriculum on 1/b (start 1, +0.25) then LBFGS 500 iter per stage.
# Grid matches direct LBFGS sweep: 1/b = 1..15, T_train = 1 2 5 8 10 12 15 20, 5 seeds.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_cl_lbfgs500_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR" "$OUT_DIR/checkpoints"

echo "[CL] 1/b: 1 -> target (+0.25), LBFGS 500 iter/stage, pinn lamb=1"
echo "[CL] out=$OUT_DIR"

"$PYTHON" run_horizon_cl_lbfgs.py \
  --out-dir "$OUT_DIR" \
  --inv-b 1 2 4 6 8 10 12 15 \
  --train-horizon 1 2 5 8 10 12 15 20 \
  --seeds 0 1 2 3 4 \
  --physics-mode pinn \
  --lamb 1.0 \
  --curriculum-start 1 \
  --curriculum-step 0.25 \
  --lbfgs-max-iter 500 \
  --epochs 1 \
  --test-horizon 20 \
  --fixed-dt 0.05 \
  --fixed-test-dt 0.05 \
  --skip-existing \
  2>&1 | tee "$LOG_DIR/sweep_cl.log"

echo "[done] $OUT_DIR"
