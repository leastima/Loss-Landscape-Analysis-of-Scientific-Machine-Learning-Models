#!/bin/bash
# Full 12x12 horizon×b sweep: LBFGS max_iter=500, rollout test error, checkpoints.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch, torchdiffeq" 2>/dev/null; then
  echo "[error] $PYTHON needs torch and torchdiffeq" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_lbfgs500}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

echo "[setup] OUT_DIR=$OUT_DIR  PYTHON=$PYTHON"
"$PYTHON" run_sweep_horizon_physics.py \
  --optimizer LBFGS \
  --lbfgs-max-iter 500 \
  --epochs 1 \
  --physics-mode pinn \
  --lamb 1.0 \
  --test-horizon 20 \
  --fixed-test-dt 0.5 \
  --out-dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/sweep.log"

echo "[done] see $OUT_DIR/phase_plot and heatmaps"
