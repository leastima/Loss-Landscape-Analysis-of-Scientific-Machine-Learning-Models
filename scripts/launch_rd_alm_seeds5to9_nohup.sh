#!/bin/bash
# Run 5 additional RD+ALM seeds (5–9) on the full rho×N_f grid; skips finished cells.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SAVE_PATH="${SAVE_PATH:-output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds}"
LOG_DIR="${LOG_DIR:-logs/reaction_diffusion_${SAVE_PATH##*/}}"
NOHUP_LOG="${LOG_DIR}/seeds5to9_nohup.log"
mkdir -p "$LOG_DIR"

TAG="run_reaction_diffusion_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds.sh"
if pgrep -f "$TAG" >/dev/null 2>&1; then
  echo "[warn] sweep launcher already running"
  pgrep -fl "$TAG"
  exit 0
fi

echo "[launch] seeds 5 6 7 8 9  -> $SAVE_PATH"
echo "[launch] 500 jobs (10 rho × 10 nf × 5 seeds), MAX_JOBS=${MAX_JOBS:-5}"
echo "[launch] log: $NOHUP_LOG"

nohup env SEEDS="5 6 7 8 9" RUN_PLOT_AT_END=0 MAX_JOBS="${MAX_JOBS:-5}" \
  bash "$ROOT/scripts/run_reaction_diffusion_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds.sh" \
  >"$NOHUP_LOG" 2>&1 &

echo "[started] PID=$!  tail -f $NOHUP_LOG"
