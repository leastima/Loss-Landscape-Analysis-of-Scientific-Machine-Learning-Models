#!/usr/bin/env bash
# Background pipeline: tune (parallel) → full five tricks (parallel) → plot.
# Defaults: β=30, nf=10000 (see run_beta50_tricks_pipeline.py).
# Logs: output/tricks_tune_beta30_nf10000/pipeline_nohup.log
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
OUT="${OUT_ROOT:-output/tricks_tune_beta30_nf10000}"
mkdir -p "$OUT"
WORKERS="${WORKERS:-6}"
PY="${PYTHON:-python3}"
nohup "$PY" run_beta50_tricks_pipeline.py --phase all --workers "$WORKERS" \
  >> "$OUT/pipeline_nohup.log" 2>&1 &
echo "PID=$!  log=$OUT/pipeline_nohup.log  WORKERS=$WORKERS  OUT_ROOT=$OUT"
