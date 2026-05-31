#!/bin/bash
# NNCG full grid: fixed step lr=0.5, mu=0.05, no line search (pilot best on hor=20).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
LBFGS_DIR="${LBFGS_DIR:-sweep_horizon_physics_lbfgs1000_5seeds}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_nncg500_fixedlr05}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

echo "[setup] LBFGS=$LBFGS_DIR  OUT=$OUT_DIR  epochs=500  lr=0.5  line_search=none"
"$PYTHON" run_horizon_nncg_from_lbfgs.py \
  --lbfgs-metrics "$LBFGS_DIR/lbfgs_phase_metrics.json" \
  --pretrain-dir "$LBFGS_DIR" \
  --out-dir "$OUT_DIR" \
  --epochs 500 \
  --learning-rate 0.5 \
  --nncg-mu 0.05 \
  --nncg-line-search none \
  --skip-existing \
  2>&1 | tee "$LOG_DIR/nncg_sweep.log"

echo "[done] $OUT_DIR"
