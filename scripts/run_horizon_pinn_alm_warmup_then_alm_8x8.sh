#!/bin/bash
# Full 8×8: each cell = LBFGS PINN-penalty warmup (--alm-warmup-epochs) → ALM (physics).
# No external lbfgs_ckpt_bank: random init unless you set CKPT_BANK to an existing directory.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch, torchdiffeq" 2>/dev/null; then
  echo "[error] $PYTHON needs torch and torchdiffeq" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_pinn_alm_warmup_then_alm_8x8}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

ALM_PENALTY="${ALM_PENALTY:-10}"
ALM_GROWTH="${ALM_GROWTH:-1.05}"
OUTER="${OUTER:-100}"
INNER_STEP="${INNER_STEP:-1}"
LBFGS_MAX="${LBFGS_MAX:-100}"
WARMUP_STEPS="${WARMUP_STEPS:-1}"
SEEDS="${SEEDS:-0,1,2,3,4}"
UNCON_WEIGHT="${UNCON_WEIGHT:-10}"

# Optional: load LBFGS ckpt before warmup (warmup still runs if WARMUP_STEPS>0).
# Leave empty for random init → warmup → ALM only.
CKPT_BANK="${CKPT_BANK:-}"
ALM_INIT_ARGS=()
if [[ -n "$CKPT_BANK" ]]; then
  mkdir -p "$CKPT_BANK"
  ALM_INIT_ARGS=(--alm-init-ckpt "$CKPT_BANK")
  echo "[init] load ckpt from $CKPT_BANK then warmup"
else
  echo "[init] random weights → warmup → ALM (no --alm-init-ckpt)"
fi

echo "[ALM] grid=8×8  seeds=($SEEDS)  alm_target=physics  uncon_weight=$UNCON_WEIGHT"
echo "[warmup] PINN+penalty LBFGS steps=$WARMUP_STEPS  max_iter=$LBFGS_MAX per step"
echo "[ALM] outer=$OUTER  inner LBFGS max_iter=$LBFGS_MAX  mu0=$ALM_PENALTY  rho=$ALM_GROWTH"
echo "[out] $OUT_DIR"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"
"$PYTHON" run_sweep_horizon_physics_cl.py \
  --out-dir "$OUT_DIR" \
  --inv-b-values "1,2,4,6,8,10,12,15" \
  --horizon-values "1,2,5,8,10,12,15,20" \
  --seeds "$SEEDS" \
  --physics-mode pinn_alm \
  --alm-target physics \
  --alm-penalty "$ALM_PENALTY" \
  --alm-penalty-growth "$ALM_GROWTH" \
  --alm-outer-iters "$OUTER" \
  --alm-inner-step "$INNER_STEP" \
  --alm-uncon-weight "$UNCON_WEIGHT" \
  --alm-warmup-epochs "$WARMUP_STEPS" \
  "${ALM_INIT_ARGS[@]}" \
  $( [[ -z "$CKPT_BANK" ]] && echo --no-alm-init-ckpt ) \
  --optimizer LBFGS \
  --lbfgs-max-iter "$LBFGS_MAX" \
  --epochs 1 \
  --lamb 1.0 \
  --constraint-method penalty \
  --fixed-dt 0.05 \
  --fixed-test-dt 0.05 \
  --test-horizon 20 \
  --log-loss-every 10 \
  --save-cell-ckpt \
  --skip-existing-cases \
  2>&1 | tee "$LOG_DIR/sweep.log"

echo "[plot] regenerating heatmaps + phase_plot + ALM/LBFGS compare (if baseline exists)"
OUT_DIR="$OUT_DIR" bash scripts/plot_horizon_sweep_phase.sh || true

echo "[done] $OUT_DIR"
