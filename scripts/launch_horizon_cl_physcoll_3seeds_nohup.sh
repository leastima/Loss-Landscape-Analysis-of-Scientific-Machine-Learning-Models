#!/bin/bash
# Neural ODE CL (fixed physics collocation) → full phase plot grid.
# Train: CL from 1/b=0.5..15 per (T_train, seed); save invb_* stage ckpts.
# Eval:  columns 1/b ∈ {1,2,4,6,8,10,12,15}, rows N_samples ∈ {20..400}, 3 seeds.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  echo "[error] $PYTHON cannot import torch" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_cl_physcoll_b15_3seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR" "$OUT_DIR/checkpoints"
NOHUP_LOG="${LOG_DIR}/sweep_nohup.log"

TAG="run_horizon_cl_lbfgs.py.*${OUT_DIR}"
if pgrep -f "$TAG" >/dev/null 2>&1; then
  echo "[warn] CL sweep already running for $OUT_DIR"
  pgrep -fl "run_horizon_cl_lbfgs" | head -5
  exit 0
fi

INV_B="1 2 4 6 8 10 12 15"
# T_train (s) s.t. T/dt = N_samples, dt=0.05 → 1 2 5 8 10 12 15 20
HOR="1 2 5 8 10 12 15 20"
SEEDS="0 1 2"

echo "[launch] OUT=$OUT_DIR"
echo "[launch] fixed_collocation=physics  ref 1/b=0.5  CL 0.5→15  LBFGS 500/stage"
echo "[launch] grid 1/b=($INV_B)  N_samples=($HOR with dt=0.05)  seeds=($SEEDS)"
echo "[launch] train-max jobs: 8×3=24  log=$NOHUP_LOG"

nohup "$PYTHON" run_horizon_cl_lbfgs.py \
  --mode both \
  --out-dir "$OUT_DIR" \
  --inv-b $INV_B \
  --max-train-inv-b 15 \
  --train-horizon $HOR \
  --seeds $SEEDS \
  --physics-mode pinn \
  --lamb 1.0 \
  --fixed-collocation physics \
  --collocation-ref-inv-b 0.5 \
  --curriculum-start-inv-b 0.5 \
  --curriculum-step-inv-b 0.25 \
  --lbfgs-max-iter 500 \
  --test-horizon 20 \
  --fixed-dt 0.05 \
  --fixed-test-dt 0.05 \
  --skip-existing \
  >"$NOHUP_LOG" 2>&1 &

echo "[started] PID=$!  tail -f $NOHUP_LOG"
