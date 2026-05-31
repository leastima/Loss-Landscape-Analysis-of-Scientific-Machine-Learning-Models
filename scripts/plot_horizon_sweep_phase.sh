#!/bin/bash
# Regenerate heatmaps + phase_plot/ from case JSONs (no retraining).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
OUT_DIR="${OUT_DIR:-sweep_horizon_physics_pinn_alm_lbfgs_physics_8x8_5seeds}"
LBFGS_DIR="${LBFGS_DIR:-sweep_horizon_physics_lbfgs1000_5seeds}"
INV_B="${INV_B:-1,2,4,6,8,10,12,15}"
HOR="${HOR:-1,2,5,8,10,12,15,20}"

export PYTHONPATH="${PYTHONPATH:-}:${ROOT}/src/opts:${ROOT}"

# Re-aggregate only when sweep_results.json is missing or incomplete (avoid clobbering a full grid).
SR="$OUT_DIR/sweep_results.json"
RUN_AGG=1
if [[ -f "$SR" ]]; then
  RUN_AGG="$("$PYTHON" -c "
import json, numpy as np, sys
d=json.load(open('$SR'))
te=np.array(d['test_error_matrix'], float)
sys.exit(0 if np.isfinite(te).sum() >= te.size else 1)
" 2>/dev/null || echo 1)"
fi
if [[ "$RUN_AGG" != "0" ]]; then
  echo "[aggregate] building $SR from case JSONs"
  "$PYTHON" scripts/aggregate_horizon_case_jsons.py \
    --out-dir "$OUT_DIR" \
    --inv-b-values "$INV_B" \
    --horizon-values "$HOR" \
    --physics-mode pinn_alm \
    --alm-target physics
else
  echo "[aggregate] skip: $SR already has a full grid"
fi

"$PYTHON" run_sweep_horizon_physics_cl.py \
  --out-dir "$OUT_DIR" \
  --load-results "$OUT_DIR/sweep_results.json" \
  --inv-b-values "$INV_B" \
  --horizon-values "$HOR" \
  --fixed-dt 0.05 \
  --test-horizon 20

"$PYTHON" scripts/plot_horizon_alm_lbfgs_ratio_heatmap.py \
  --alm-dir "$OUT_DIR" \
  --lbfgs-dir "$LBFGS_DIR"

echo "[done] heatmaps + $OUT_DIR/phase_plot/ (incl. ratio + improvement vs LBFGS)"
