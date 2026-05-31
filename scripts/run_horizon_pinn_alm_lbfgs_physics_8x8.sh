#!/bin/bash
# Full 8×8 grid: pinn_alm + alm_target=physics (stable μ, dt²-scaled λ update).
# Init from lbfgs_ckpt_bank; compare vs LBFGS via scripts/compare_horizon_alm_lbfgs_8x8.py
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
if ! "$PYTHON" -c "import torch, torchdiffeq" 2>/dev/null; then
  echo "[error] $PYTHON needs torch and torchdiffeq" >&2
  exit 1
fi

CKPT_BANK="${CKPT_BANK:-lbfgs_ckpt_bank}"
if [[ ! -d "$CKPT_BANK" ]]; then
  if [[ -d sweep_horizon_physics_lbfgs1000_5seeds/checkpoints ]]; then
    ln -sf "$(pwd)/sweep_horizon_physics_lbfgs1000_5seeds/checkpoints" "$CKPT_BANK"
    echo "[setup] linked $CKPT_BANK -> sweep_horizon_physics_lbfgs1000_5seeds/checkpoints"
  else
    echo "[warn] missing $CKPT_BANK — ALM will LBFGS-pretrain each missing cell on the fly."
    echo "       To build the bank first: bash scripts/run_horizon_lbfgs_ckpt_bank_cl.sh"
    mkdir -p "$CKPT_BANK"
  fi
fi

OUT_DIR="${OUT_DIR:-sweep_horizon_physics_pinn_alm_lbfgs_physics_8x8_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR"

ALM_PENALTY="${ALM_PENALTY:-10}"
ALM_GROWTH="${ALM_GROWTH:-1.05}"
OUTER="${OUTER:-100}"
INNER_STEP="${INNER_STEP:-1}"
LBFGS_MAX="${LBFGS_MAX:-100}"
SEEDS="${SEEDS:-0,1,2,3,4}"
WARMUP="${WARMUP:-0}"

echo "[ALM] alm_target=physics  grid=8x8  seeds=($SEEDS)"
echo "[ALM] mu0=$ALM_PENALTY  growth=$ALM_GROWTH  outer=$OUTER  LBFGS inner max_iter=$LBFGS_MAX"
echo "[ALM] init=$CKPT_BANK  out=$OUT_DIR"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"
"$PYTHON" run_sweep_horizon_physics_cl.py \
  --out-dir "$OUT_DIR" \
  --inv-b-values "1,2,4,6,8,10,12,15" \
  --only-inv-b-values "" \
  --horizon-values "1,2,5,8,10,12,15,20" \
  --seeds "$SEEDS" \
  --physics-mode pinn_alm \
  --alm-target physics \
  --alm-penalty "$ALM_PENALTY" \
  --alm-penalty-growth "$ALM_GROWTH" \
  --alm-outer-iters "$OUTER" \
  --alm-inner-step "$INNER_STEP" \
  --alm-uncon-weight 1.0 \
  --alm-warmup-epochs "$WARMUP" \
  --alm-init-ckpt "$CKPT_BANK" \
  --save-cell-ckpt \
  --optimizer LBFGS \
  --lbfgs-max-iter "$LBFGS_MAX" \
  --epochs 1 \
  --learning-rate 1e-3 \
  --batch-size 32 \
  --lamb 1.0 \
  --constraint-method penalty \
  --fixed-dt 0.05 \
  --fixed-test-dt 0.05 \
  --test-horizon 20 \
  --log-loss-every 10 \
  --skip-existing-cases \
  2>&1 | tee "$LOG_DIR/sweep.log"

echo "[done] training $OUT_DIR"
echo "[plot] heatmaps + phase_plot/ (training_loss.png, test_error.png, ...)"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"
# Sweep end writes sweep_results.json + heatmaps when full 8×8 completes.
# If interrupted, regenerate plots from case JSONs:
#   OUT_DIR=$OUT_DIR bash scripts/plot_horizon_sweep_phase.sh

RUN_COMPARE="${RUN_COMPARE:-1}"
if [[ "$RUN_COMPARE" == "1" ]]; then
  "$PYTHON" scripts/compare_horizon_alm_lbfgs_8x8.py \
    --alm-physics-dir "$OUT_DIR" \
    --out "$OUT_DIR/comparison_8x8.json" || true
fi
