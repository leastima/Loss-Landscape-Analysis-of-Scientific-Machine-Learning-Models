#!/bin/bash
# Loop wrapper for the NeuralODE small-grid 50-step NNCG sweep (48 cells).
# Same kill-switch machinery as full loop:
#   ${OUT}/.neuralode_nncg_50steps.host_pid (host/pid info)
#   ${OUT}/.neuralode_nncg_50steps.STOP     (touch to stop cleanly)
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
OUT="${NEURALODE_NNCG_PHASE_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/nncg_phase_invb_ntraj_seed}"
mkdir -p "$OUT/logs"

LOCK="$OUT/.neuralode_nncg_50steps.lock"
PID_FILE="$OUT/.neuralode_nncg_50steps.host_pid"
STOP_FILE="$OUT/.neuralode_nncg_50steps.STOP"
LOG_FILE="$OUT/logs/loop_50steps.log"

exec 200>"$LOCK"
if ! flock -n 200; then
  echo "[loop] Another instance holds $LOCK — exit." | tee -a "$LOG_FILE"
  exit 1
fi
if [ -f "$STOP_FILE" ]; then
  echo "[loop] Stale STOP sentinel — removing." | tee -a "$LOG_FILE"
  rm -f "$STOP_FILE"
fi

HOSTN=$(hostname -s 2>/dev/null || hostname)
PGID=$(ps -o pgid= -p "$$" | tr -d ' ')
{
  echo "host=$HOSTN"; echo "pid=$$"; echo "pgid=$PGID"
  echo "started=$(date -Is)"; echo "out=$OUT"
  echo ""; echo "# Stop cleanly: touch $STOP_FILE"
  echo "# Hard kill: ssh $HOSTN kill $$"
} > "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

# Expected tags
declare -a EXPECTED=()
for inv in 1 2 4 8; do
  for nt in 1 2 4 8; do
    for ms in 0 1 2; do
      EXPECTED+=("invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam10_n10000_bt10_nncg_med_r10_fb64_bto4_n50")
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
MAX_ITERS=100
cd "$REPO" || exit 1

while true; do
  iter=$((iter+1))
  if [ -f "$STOP_FILE" ]; then
    echo "[loop iter=$iter] STOP — exiting cleanly." | tee -a "$LOG_FILE"
    rm -f "$STOP_FILE"; break
  fi
  done_cnt=$(count_done)
  echo "[loop iter=$iter] $(date)  json_done=${done_cnt}/${total}" | tee -a "$LOG_FILE"
  [ "$done_cnt" -ge "$total" ] && { echo "[loop] All $total done." | tee -a "$LOG_FILE"; break; }
  [ "$iter" -gt "$MAX_ITERS" ] && { echo "[loop] MAX_ITERS reached." | tee -a "$LOG_FILE"; break; }

  existing=$(squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null \
    | awk '$2=="neuralode_nncg_50s" && ($3=="RUNNING"||$3=="PENDING"||$3=="CONFIGURING"){print $1}')
  if [ -n "$existing" ]; then
    echo "[loop iter=$iter] job(s) [$existing] already in queue; sleep 120s" | tee -a "$LOG_FILE"
    sleep 120; continue
  fi

  echo "[loop iter=$iter] submitting salloc 04:00:00 ..." | tee -a "$LOG_FILE"
  salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
    --job-name=neuralode_nncg_50s \
    srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
      bash -lc "cd $REPO && NEURALODE_NNCG_PHASE_OUT=$OUT bash scripts/run_neuralode_nncg_phase_smallgrid_50steps.sh" \
    >> "$LOG_FILE" 2>&1
  rc=$?
  echo "[loop iter=$iter] salloc rc=$rc" | tee -a "$LOG_FILE"
  [ "$rc" -ne 0 ] && sleep 60
done

echo "[loop] EXIT $(date)  done=$(count_done)/${total}" | tee -a "$LOG_FILE"
