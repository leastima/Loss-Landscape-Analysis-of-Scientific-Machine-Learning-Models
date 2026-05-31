#!/bin/bash
# Launch full RD+ALM sweep in background (nohup).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SAVE_TAG="output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds"
LOG_DIR="logs/reaction_diffusion_${SAVE_TAG}"
mkdir -p "$LOG_DIR"
NOHUP_LOG="${LOG_DIR}/sweep_nohup.log"

if pgrep -f "run_reaction_diffusion_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds.sh" >/dev/null 2>&1; then
  echo "[warn] sweep script already running; see $NOHUP_LOG"
  pgrep -fl "run_reaction_diffusion_alm_rho1to30"
  exit 0
fi

nohup bash "$ROOT/scripts/run_reaction_diffusion_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds.sh" \
  >"$NOHUP_LOG" 2>&1 &
echo "[started] PID=$!  log=$NOHUP_LOG"
echo "  tail -f $NOHUP_LOG"
