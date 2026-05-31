#!/usr/bin/env bash
# =============================================================================
# run_analysis.sh
# Master control script for PINN Hessian subspace analysis (Convection + Reaction).
#
# Trains:
#   - Convection: beta=5,10,30,50,150 × (seed 0 original, seed 1234 xavier, seed 9999 kaiming) = 15 runs
#   - Reaction:   rho=1,3,5,7,9       × same 3 configs                                         = 15 runs
# Then runs --plot-only to generate figures (figs/ + fig1_results/).
#
# Usage:
#   bash run_analysis.sh
# =============================================================================

set -euo pipefail

PYTHON="${PYTHON:-python}"
SCRIPT="$(cd "$(dirname "$0")" && pwd)/run_paper_analysis.py"
LOG_DIR="$(cd "$(dirname "$0")" && pwd)/output/paper_analysis/logs"

CONVECTION_BETAS=(5 10 30 50 150)
REACTION_RHOS=(1 3 5 7 9)

mkdir -p "$LOG_DIR"

echo "======================================================="
echo "  PINN Hessian Analysis — $(date)"
echo "  Script : $SCRIPT"
echo "  Convection betas: ${CONVECTION_BETAS[*]}"
echo "  Reaction rhos:   ${REACTION_RHOS[*]}"
echo "  Configs: (1234,xavier) (9999,kaiming)"
echo "  Logs    : $LOG_DIR"
echo "======================================================="

# Show progress: which runs are DONE vs TODO
echo ""
"$PYTHON" -u "$SCRIPT" --status
echo ""

# Build list of only TODO jobs (skip already-complete runs)
jobs_file=$(mktemp)
"$PYTHON" -u "$SCRIPT" --print-todo > "$jobs_file" || true

todo_count=$(wc -l < "$jobs_file" | tr -d ' ')
if [ "$todo_count" -eq 0 ]; then
  echo "All runs already complete.  Skipping training, going to plotting."
  rm -f "$jobs_file"
else
  echo "Launching $todo_count run(s) (incomplete only)…"
  pids=()
  logfiles=()
  while read -r pde param seed init; do
    [ -z "$pde" ] && continue
    tag="${pde}_${param}_${seed}_${init}"
    logfile="$LOG_DIR/${tag}.log"
    logfiles+=("$logfile")
    echo "  Launching $tag → $logfile"
    "$PYTHON" -u "$SCRIPT" --pde "$pde" --param "$param" --seed "$seed" --init "$init" > "$logfile" 2>&1 &
    pids+=($!)
  done < "$jobs_file"
  rm -f "$jobs_file"

  echo ""
  echo "Waiting for ${#pids[@]} process(es)…"
  echo ""

  failed=0
  for i in "${!pids[@]}"; do
    pid="${pids[$i]}"
    logfile="${logfiles[$i]}"
    if wait "$pid"; then
      echo "  [$(basename "$logfile" .log)] ✓ completed"
    else
      echo "  [$(basename "$logfile" .log)] ✗ FAILED (see $logfile)"
      failed=$((failed + 1))
    fi
  done

  echo ""
  if [ "$failed" -gt 0 ]; then
    echo "WARNING: $failed job(s) failed.  Check logs in $LOG_DIR"
    echo "Continuing to plotting phase with available data…"
  fi
fi

# Plotting phase
echo "======================================================="
echo "  Generating figures…"
echo "======================================================="
"$PYTHON" -u "$SCRIPT" --plot-only 2>&1 | tee "$LOG_DIR/plot.log"

echo ""
echo "======================================================="
echo "  DONE — $(date)"
echo "  Figures:  output/paper_analysis/figs/"
echo "  Fig1 only: output/paper_analysis/fig1_results/"
echo "======================================================="
