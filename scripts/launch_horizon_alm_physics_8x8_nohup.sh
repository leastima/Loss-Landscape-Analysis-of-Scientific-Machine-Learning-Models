#!/bin/bash
# Full 8×8 pinn_alm (physics) + heatmaps + phase_plot/ at end.
# Existing 1/b=6 cells are skipped (--skip-existing-cases).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LOG="${LOG:-logs/nohup_horizon_alm_physics_8x8_full.log}"
: >"$LOG"
nohup bash scripts/run_horizon_pinn_alm_lbfgs_physics_8x8.sh >>"$LOG" 2>&1 &
echo "started PID=$!  log=$LOG"
echo "outputs: sweep_horizon_physics_pinn_alm_lbfgs_physics_8x8_5seeds/{sweep_results.json,phase_plot/,*.png}"
