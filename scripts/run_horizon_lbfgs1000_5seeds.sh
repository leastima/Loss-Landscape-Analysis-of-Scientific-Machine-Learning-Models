#!/bin/bash
# 8x8 grid: 1/b in {1..15}, T_train/dt y={20..400} => T_train={1,2,5,8,10,12,15,20}, dt=0.05.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch, torchdiffeq" 2>/dev/null; then
  echo "[error] $PYTHON needs torch and torchdiffeq" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_lbfgs1000_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

echo "[setup] OUT_DIR=$OUT_DIR  PYTHON=$PYTHON  (320 runs: 8x8x5)"
"$PYTHON" run_sweep_horizon_physics.py \
  --optimizer LBFGS \
  --lbfgs-max-iter 1000 \
  --epochs 1 \
  --physics-mode pinn \
  --lamb 1.0 \
  --test-horizon 20 \
  --fixed-test-dt 0.05 \
  --inv-b 1 2 4 6 8 10 12 15 \
  --train-horizon 1 2 5 8 10 12 15 20 \
  --seeds 0 1 2 3 4 \
  --out-dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/sweep.log"

echo "[done] heatmaps and checkpoints in $OUT_DIR"
