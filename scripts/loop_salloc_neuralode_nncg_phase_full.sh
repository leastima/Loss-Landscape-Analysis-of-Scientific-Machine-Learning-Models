#!/bin/bash
# Loop-salloc wrapper for NeuralODE NNCG FULL phase grid (192 cells).
#
# Same kill-switch machinery as PINO v2:
#   - Writes self-identifying ${OUT}/.neuralode_nncg_phase_full.host_pid
#       host=<host>  pid=<pid>  pgid=<pgid>  started=<date>
#     so any login session can read it and `ssh <host> kill <pid>`.
#   - Checks ${OUT}/.neuralode_nncg_phase_full.STOP at top of each iteration.
#     `touch` that sentinel to stop cleanly without ssh.
#   - Skips submitting if a neuralode_nncg_full job is already RUNNING/PENDING.
#   - flock: only one full-grid loop instance at a time.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
OUT="${NEURALODE_NNCG_PHASE_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/nncg_phase_invb_ntraj_seed}"
mkdir -p "$OUT/logs"

LOCK="$OUT/.neuralode_nncg_phase_full.lock"
PID_FILE="$OUT/.neuralode_nncg_phase_full.host_pid"
STOP_FILE="$OUT/.neuralode_nncg_phase_full.STOP"
LOG_FILE="$OUT/logs/loop_full.log"

exec 200>"$LOCK"
if ! flock -n 200; then
  echo "[loop] Another instance holds $LOCK — exit." | tee -a "$LOG_FILE"
  exit 1
fi

# Refuse to start if STOP sentinel is left over
if [ -f "$STOP_FILE" ]; then
  echo "[loop] Stale STOP sentinel at $STOP_FILE — removing and continuing." | tee -a "$LOG_FILE"
  rm -f "$STOP_FILE"
fi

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

# Build expected cell list (must match run_neuralode_nncg_phase_grid_full.sh)
INVB_LIST="${INVB_LIST:-1 2 4 8 16 32 64 128}"
NTRAJ_LIST="${NTRAJ_LIST:-1 2 3 4 5 6 7 8}"
MS_LIST="${MS_LIST:-0 1 2}"

declare -a EXPECTED=()
for inv in $INVB_LIST; do
  for nt in $NTRAJ_LIST; do
    for ms in $MS_LIST; do
      label="invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam10_n10000_bt10_nncg_fast_r10_fb64_bto4"
      EXPECTED+=("$label")
    done
  done
done
total=${#EXPECTED[@]}

count_done() {
  local d=0
  for tag in "${EXPECTED[@]}"; do
    [ -f "$OUT/${tag}.json" ] && d=$((d+1))
  done
  echo "$d"
}

iter=0
MAX_ITERS=200

cd "$REPO" || exit 1

while true; do
  iter=$((iter+1))

  if [ -f "$STOP_FILE" ]; then
    echo "[loop iter=$iter] STOP sentinel found — exiting cleanly." | tee -a "$LOG_FILE"
    rm -f "$STOP_FILE"
    break
  fi

  done_cnt=$(count_done)
  echo "[loop iter=$iter] $(date)  json_done=${done_cnt}/${total}" | tee -a "$LOG_FILE"
  if [ "$done_cnt" -ge "$total" ]; then
    echo "[loop] All $total cells complete." | tee -a "$LOG_FILE"
    break
  fi
  if [ "$iter" -gt "$MAX_ITERS" ]; then
    echo "[loop] MAX_ITERS reached; ${done_cnt}/${total} done." | tee -a "$LOG_FILE"
    break
  fi

  existing=$(squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null | awk '$2=="neuralode_nncg_full" && ($3=="RUNNING" || $3=="PENDING" || $3=="CONFIGURING") {print $1}')
  if [ -n "$existing" ]; then
    echo "[loop iter=$iter] neuralode_nncg_full job(s) [$existing] already in queue; sleeping 120s" | tee -a "$LOG_FILE"
    sleep 120
    continue
  fi

  echo "[loop iter=$iter] submitting salloc 04:00:00 ..." | tee -a "$LOG_FILE"
  salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
    --job-name=neuralode_nncg_full \
    srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
      bash -lc "cd $REPO && NEURALODE_NNCG_PHASE_OUT=$OUT bash scripts/run_neuralode_nncg_phase_grid_full.sh" \
    >> "$LOG_FILE" 2>&1
  rc=$?
  echo "[loop iter=$iter] salloc returned rc=$rc" | tee -a "$LOG_FILE"
  if [ "$rc" -ne 0 ]; then
    echo "[loop] salloc rc=$rc; sleeping 60s before retry" | tee -a "$LOG_FILE"
    sleep 60
  fi
done

echo "[loop] EXIT $(date)  done=$(count_done)/${total}" | tee -a "$LOG_FILE"
