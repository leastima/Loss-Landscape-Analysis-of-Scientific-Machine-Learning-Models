#!/bin/bash
# Single-node loop: keep allocating one 4-GPU interactive job until all 48
# NeuralODE NNCG cells have JSON outputs.
#
# Resilience features (designed to be killable from any login node):
#   - Writes self-identifying ${OUT}/.neuralode_nncg_phase.host_pid with
#       host=<host>  pid=<pid>  pgid=<pgid>  started=<date>
#     so any login session can read it and `ssh <host> kill <pid>`.
#   - Checks ${OUT}/.neuralode_nncg_phase.STOP at top of each iteration. To
#     stop the loop cleanly (without ssh), `touch` that sentinel file.
#   - Skips submitting a new salloc if a neuralode_nncg_phase job is already
#     RUNNING/PENDING/CONFIGURING (avoids the duplicate-job problem).
#   - flock on a single lock file: only one v2 loop instance at a time.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
OUT="${NEURALODE_NNCG_PHASE_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/nncg_phase_invb_ntraj_seed}"
mkdir -p "$OUT/logs"

LOCK="$OUT/.neuralode_nncg_phase.lock"
PID_FILE="$OUT/.neuralode_nncg_phase.host_pid"
STOP_FILE="$OUT/.neuralode_nncg_phase.STOP"
LOG_FILE="$OUT/logs/loop.log"

exec 200>"$LOCK"
if ! flock -n 200; then
  echo "[loop] Another process holds $LOCK — exiting." | tee -a "$LOG_FILE"
  exit 1
fi

# Refuse to start if STOP sentinel is left over from a previous shutdown
if [ -f "$STOP_FILE" ]; then
  echo "[loop] Stale STOP sentinel at $STOP_FILE — removing and continuing." | tee -a "$LOG_FILE"
  rm -f "$STOP_FILE"
fi

# Self-identifying PID file
HOSTN=$(hostname -s 2>/dev/null || hostname)
PGID=$(ps -o pgid= -p "$$" | tr -d ' ')
{
  echo "host=$HOSTN"
  echo "pid=$$"
  echo "pgid=$PGID"
  echo "started=$(date -Is)"
  echo "out=$OUT"
  echo ""
  echo "# To stop this loop cleanly from any login node:"
  echo "#   touch $STOP_FILE"
  echo "# Or hard kill:"
  echo "#   ssh $HOSTN kill $$"
} > "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

count_done() {
  find "$OUT" -maxdepth 1 -name '*_nncg_*_r*_fb*_bto*.json' 2>/dev/null | wc -l
}

expected=48
iter=0
MAX_ITERS=200

cd "$REPO" || exit 1

while true; do
  iter=$((iter + 1))

  # STOP sentinel at top of each iter (cleanest exit point)
  if [ -f "$STOP_FILE" ]; then
    echo "[loop iter=$iter] STOP sentinel found — exiting cleanly." | tee -a "$LOG_FILE"
    rm -f "$STOP_FILE"
    break
  fi

  done_cnt=$(count_done)
  echo "[loop iter=$iter] $(date)  json_done=${done_cnt}/${expected}" | tee -a "$LOG_FILE"
  if [ "$done_cnt" -ge "$expected" ]; then
    echo "[loop] All cells complete." | tee -a "$LOG_FILE"
    break
  fi
  if [ "$iter" -gt "$MAX_ITERS" ]; then
    echo "[loop] MAX_ITERS reached; ${done_cnt}/${expected} done." | tee -a "$LOG_FILE"
    break
  fi

  # Skip submit if a job is already pending/running
  existing=$(squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null | awk '$2=="neuralode_nncg_phase" && ($3=="RUNNING" || $3=="PENDING" || $3=="CONFIGURING") {print $1}')
  if [ -n "$existing" ]; then
    echo "[loop iter=$iter] neuralode_nncg_phase job(s) [$existing] already in queue; sleeping 120s" | tee -a "$LOG_FILE"
    sleep 120
    continue
  fi

  echo "[loop iter=$iter] submitting salloc 04:00:00 ..." | tee -a "$LOG_FILE"
  salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
    --job-name=neuralode_nncg_phase \
    srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
      bash -lc "cd $REPO && NEURALODE_NNCG_PHASE_OUT=$OUT bash scripts/run_neuralode_nncg_phase_grid.sh" \
    >> "$LOG_FILE" 2>&1
  rc=$?
  echo "[loop iter=$iter] salloc finished rc=$rc" | tee -a "$LOG_FILE"
  if [ "$rc" -ne 0 ]; then
    sleep 45
  fi
done

echo "[loop] EXIT $(date) done=$(count_done)/${expected}" | tee -a "$LOG_FILE"
