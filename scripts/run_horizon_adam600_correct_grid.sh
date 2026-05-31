#!/usr/bin/env bash
# Neural ODE + PINN physics: Adam 600 epochs per cell (same grid as LBFGS sweep).
# Grid: 1/b = 1..15, T_train = 1 2 5 8 10 12 15 20 (dt=0.05), seeds 0-4.
set -u
export PYTHONUNBUFFERED=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_adam600_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR" "$OUT_DIR/checkpoints"

echo "[Adam600] grid: inv_b=1..15, T_train=1..20, seeds=0-4, epochs=600, lr=1e-3"
echo "[Adam600] out=$OUT_DIR"

"$PYTHON" run_sweep_horizon_physics.py \
  --optimizer Adam \
  --epochs 600 \
  --learning-rate 1e-3 \
  --physics-mode pinn \
  --lamb 1.0 \
  --test-horizon 20 \
  --fixed-test-dt 0.05 \
  --fixed-dt 0.05 \
  --inv-b 1 2 4 6 8 10 12 15 \
  --train-horizon 1 2 5 8 10 12 15 20 \
  --seeds 0 1 2 3 4 \
  --skip-existing \
  --out-dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/sweep_adam600.log"

echo "[done] $OUT_DIR"
