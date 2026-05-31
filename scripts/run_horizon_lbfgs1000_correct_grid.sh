#!/bin/bash
# Correct grid: 1/b = 1..15, T_train s.t. T_train/0.05 = 20,40,100,160,200,240,300,400
# => T_train = 1 2 5 8 10 12 15 20. Reuses checkpoints for T=2,10,20 from prior wrong-grid run.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
OLD_DIR="${OLD_DIR:-sweep_horizon_physics_lbfgs1000_5seeds}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_lbfgs1000_5seeds}"
LOG_DIR="${LOG_DIR:-logs/horizon_${OUT_DIR}}"
mkdir -p "$LOG_DIR" "$OUT_DIR/checkpoints"

# Drop wrong-grid horizons (T=4,16,24,30,40) from output dir
for h in 4 16 24 30 40; do
  rm -f "$OUT_DIR"/b*_hor${h}.json
  rm -f "$OUT_DIR"/checkpoints/b*_hor${h}_seed*.pt
done

if [[ -d "$OLD_DIR/checkpoints" && "$OLD_DIR" != "$OUT_DIR" ]]; then
  for h in 2 10 20; do
    cp -n "$OLD_DIR"/checkpoints/b*_hor${h}_seed*.pt "$OUT_DIR/checkpoints/" 2>/dev/null || true
  done
  echo "[reuse] copied T_train=2,10,20 checkpoints from $OLD_DIR"
fi

echo "[grid] T_train/dt y-ticks: 20 40 100 160 200 240 300 400  (dt=0.05)"
echo "[run] missing horizons only with --skip-existing (200 new + 120 reused)"

"$PYTHON" run_sweep_horizon_physics.py \
  --optimizer LBFGS \
  --lbfgs-max-iter 1000 \
  --epochs 1 \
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
  2>&1 | tee "$LOG_DIR/sweep_correct_grid.log"

echo "[done] $OUT_DIR"
