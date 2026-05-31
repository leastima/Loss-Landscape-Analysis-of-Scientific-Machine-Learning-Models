#!/bin/bash
# Export LBFGS metrics, then NNCG 200 epochs from LBFGS checkpoints (same PINN setup).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
LBFGS_DIR="${LBFGS_DIR:-sweep_horizon_physics_lbfgs1000_5seeds}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_nncg200_from_lbfgs}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

echo "[1/2] export LBFGS phase metrics"
"$PYTHON" scripts/export_lbfgs_phase_metrics.py --sweep-dir "$LBFGS_DIR"

echo "[2/2] NNCG 200 epochs (320 runs)"
"$PYTHON" run_horizon_nncg_from_lbfgs.py \
  --lbfgs-metrics "$LBFGS_DIR/lbfgs_phase_metrics.json" \
  --pretrain-dir "$LBFGS_DIR" \
  --out-dir "$OUT_DIR" \
  --epochs 200 \
  --skip-existing \
  2>&1 | tee "$LOG_DIR/nncg_sweep.log"

echo "[done] $OUT_DIR"
