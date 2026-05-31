#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TAG="run_reaction_diffusion_lbfgs_icexp2_rho1to30_nf1to10000_3seeds.sh"
LOG="${LOG:-logs/nohup_rd_lbfgs_icexp2.log}"

if pgrep -f "$TAG" >/dev/null 2>&1; then
  echo "[warn] sweep already running:"
  pgrep -fl "$TAG" || true
  exit 1
fi

mkdir -p logs
echo "[launch] 300 jobs (10 rho x 10 nf x 3 seeds), log=$LOG"
nohup bash "$ROOT/scripts/$TAG" >"$LOG" 2>&1 &
echo "[launch] pid=$!  tail -f $LOG"
