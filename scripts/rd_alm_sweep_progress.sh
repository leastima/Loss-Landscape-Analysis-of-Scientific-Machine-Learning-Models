#!/bin/bash
# Quick progress for RD+ALM rho×N_f sweep (default: b105 i200 full grid).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SAVE="${SAVE_PATH:-output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds}"
LOG="${LOG_DIR:-logs/reaction_diffusion_${SAVE##*/}}"
TOTAL="${TOTAL_JOBS:-500}"

OUT="$ROOT/$SAVE"
echo "=== RD+ALM sweep progress ==="
echo "SAVE_PATH: $SAVE"
echo "LOG_DIR:   $LOG"

if [[ ! -d "$OUT" ]]; then
  echo "[error] output dir missing: $OUT" >&2
  exit 1
fi

n_pt=$(find "$OUT" -path '*/alm/seed_*.pt' 2>/dev/null | wc -l | tr -d ' ')
n_alm=$(find "$OUT/system_reaction_diffusion" -type d -path '*/set_*/alm' 2>/dev/null | wc -l | tr -d ' ')
n_metrics=$(find "$OUT" -path '*/alm/base_metrics.npy' 2>/dev/null | wc -l | tr -d ' ')
n_done=$(find "$OUT" -path '*/alm/.done_seed*' 2>/dev/null | wc -l | tr -d ' ')

echo ""
echo "Cells with seed_*.pt:     $n_pt"
echo "Cells with base_metrics:  $n_metrics  (needed for phase plot)"
echo "alm/ directories:         $n_alm"
echo ".done markers:           $n_done"
echo "Target jobs:              $TOTAL"

if [[ -f "$LOG/sweep_nohup.log" ]]; then
  n_fail=$(grep -c '\[FAIL\]' "$LOG/sweep_nohup.log" 2>/dev/null || echo 0)
  n_link=$(grep -c '\[link\]' "$LOG/sweep_nohup.log" 2>/dev/null || echo 0)
  n_run=$(grep -c '\[run \]' "$LOG/sweep_nohup.log" 2>/dev/null || echo 0)
  echo ""
  echo "Log: [run]=$n_run  [link]=$n_link  [FAIL]=$n_fail"
  echo "Last lines:"
  tail -6 "$LOG/sweep_nohup.log" | sed 's/^/  /'
fi

nw=$(pgrep -f "run_experiment.py.*${SAVE}" 2>/dev/null | wc -l | tr -d ' ')
echo ""
echo "Active run_experiment workers: $nw"

echo ""
echo "Per seed (.done markers):"
for s in 0 1 2 3 4; do
  c=$(find "$OUT" -path "*/set_${s}/alm/.done_seed${s}" 2>/dev/null | wc -l | tr -d ' ')
  echo "  seed $s: $c / 100"
done

echo ""
echo "Partial phase plot (re-run anytime):"
echo "  bash scripts/plot_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds_trim_loss.sh"
echo "  OUT_DIR=\$SAVE/phase_plot_partial bash scripts/plot_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds_trim_loss.sh"
