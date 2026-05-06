#!/bin/bash
# Loop-salloc (4h × N): NeuralODE λ=1 phase grid invb×n_traj (8×8), 3 seeds, Adam → NNCG → ALM.
#
# Resumable: wave.sh skip-done per cell; each salloc chunk continues until wall or completion.
#
# Same control pattern as loop_salloc_neuralode_nncg_phase_full.sh:
#   - ${MARKER_DIR}/.neuralode_phase_inv128_ntr8.host_pid — ssh host kill pid
#   - ${MARKER_DIR}/.neuralode_phase_inv128_ntr8.STOP — touch to stop cleanly
#   - flock on ${MARKER_DIR}/.neuralode_phase_inv128_ntr8.lock — one loop instance
#   - Skip submit if job name nd_ph128_l1 already RUNNING/PENDING
#
# Env (optional, defaults match full_driver / wave):
#   NEURALODE_PHASE_ADAM, NEURALODE_PHASE_NNCG, NEURALODE_PHASE_ALM, COMPARE_PLOT, PY
#   NEURALODE_PHASE_LOOP_LOG — append log (default under marker dir)
#   INVB_LIST, NTRAJ_LIST, MS_LIST — space-separated (must match wave.sh grid)
#   NNCG_TAG_SUFFIX — default med; TAG_FULL = ${NNCG_TAG_SUFFIX}_r10_fb64_bto4_n50
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
DRIVER="$REPO/scripts/run_neuralode_phase_inv128_ntr8_lam1_full_driver.sh"
PLOT_PY="${PLOT_PY:-$REPO/scripts/make_phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.py}"
PY="${PY:-/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python}"

ROOT_DEFAULT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_phase_inv128_ntr8_lam1_euler
export NEURALODE_PHASE_ADAM="${NEURALODE_PHASE_ADAM:-${ROOT_DEFAULT}_adam_n10k_bt10_phys64}"
export NEURALODE_PHASE_NNCG="${NEURALODE_PHASE_NNCG:-${ROOT_DEFAULT}_nncg50}"
export NEURALODE_PHASE_ALM="${NEURALODE_PHASE_ALM:-${ROOT_DEFAULT}_alm_cdata_mw1000_rho1024}"
export COMPARE_PLOT="${COMPARE_PLOT:-/global/homes/w/wyx345/pscratch/phase_plots/phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.png}"

MARKER_DIR="${NEURALODE_PHASE_MARKER_DIR:-$ROOT_DEFAULT}"
mkdir -p "$MARKER_DIR/logs"

LOCK="$MARKER_DIR/.neuralode_phase_inv128_ntr8.lock"
PID_FILE="$MARKER_DIR/.neuralode_phase_inv128_ntr8.host_pid"
STOP_FILE="$MARKER_DIR/.neuralode_phase_inv128_ntr8.STOP"
LOG_FILE="${NEURALODE_PHASE_LOOP_LOG:-$MARKER_DIR/logs/loop_inv128_ntr8_lam1.log}"

exec 200>"$LOCK"
if ! flock -n 200; then
  echo "[loop] Another instance holds $LOCK — exit." | tee -a "$LOG_FILE"
  exit 1
fi

if [ -f "$STOP_FILE" ]; then
  echo "[loop] Stale STOP at $STOP_FILE — removing." | tee -a "$LOG_FILE"
  rm -f "$STOP_FILE"
fi

HOSTN=$(hostname -s 2>/dev/null || hostname)
PGID=$(ps -o pgid= -p "$$" | tr -d ' ')
{
  echo "host=$HOSTN"
  echo "pid=$$"
  echo "pgid=$PGID"
  echo "started=$(date -Is)"
  echo "adam=$NEURALODE_PHASE_ADAM"
  echo "nncg=$NEURALODE_PHASE_NNCG"
  echo "alm=$NEURALODE_PHASE_ALM"
  echo ""
  echo "# Stop cleanly:"
  echo "#   touch $STOP_FILE"
  echo "# Or:"
  echo "#   ssh $HOSTN kill $$"
} > "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

INVB_LIST="${INVB_LIST:-1 2 4 8 16 32 64 128}"
NTRAJ_LIST="${NTRAJ_LIST:-1 2 3 4 5 6 7 8}"
MS_LIST="${MS_LIST:-0 1 2}"
HOR=5
TS=0
LAM=1
NIT=10000
BT=10

NNCG_TAG_SUFFIX="${NNCG_TAG_SUFFIX:-med}"
NNCG_TAG_FULL="${NNCG_TAG_FULL:-${NNCG_TAG_SUFFIX}_r10_fb64_bto4_n50}"
ALM_SUFFIX="_alm_cdata_rho1024_mw1000_n${NIT}"

declare -a STEMS=()
for inv in $INVB_LIST; do
  for nt in $NTRAJ_LIST; do
    for ms in $MS_LIST; do
      STEMS+=("invb${inv}_ntraj${nt}_hor${HOR}_ts${TS}_ms${ms}_lam${LAM}_n${NIT}_bt${BT}")
    done
  done
done
total_per_wave=${#STEMS[@]}

count_adam() {
  local d=0 s
  for s in "${STEMS[@]}"; do
    [ -f "$NEURALODE_PHASE_ADAM/${s}.json" ] && d=$((d + 1))
  done
  echo "$d"
}
count_nncg() {
  local d=0 s
  for s in "${STEMS[@]}"; do
    [ -f "$NEURALODE_PHASE_NNCG/${s}_nncg_${NNCG_TAG_FULL}.json" ] && d=$((d + 1))
  done
  echo "$d"
}
count_alm() {
  local d=0 s
  for s in "${STEMS[@]}"; do
    [ -f "$NEURALODE_PHASE_ALM/${s}${ALM_SUFFIX}.json" ] && d=$((d + 1))
  done
  echo "$d"
}

run_plot_login() {
  echo "[loop] $(date -Is) refresh plot -> $COMPARE_PLOT" | tee -a "$LOG_FILE"
  ADAM_BASE="$NEURALODE_PHASE_ADAM" \
    NNCG_OUT="$NEURALODE_PHASE_NNCG" \
    ALM_OUT="$NEURALODE_PHASE_ALM" \
    COMPARE_PLOT="$COMPARE_PLOT" \
    NNCG_TAG_FULL="$NNCG_TAG_FULL" \
    "$PY" "$PLOT_PY" >> "$LOG_FILE" 2>&1 || true
}

iter=0
MAX_ITERS=500
JOBNAME=nd_ph128_l1

cd "$REPO" || exit 1

while true; do
  iter=$((iter + 1))

  if [ -f "$STOP_FILE" ]; then
    echo "[loop iter=$iter] STOP — exiting." | tee -a "$LOG_FILE"
    rm -f "$STOP_FILE"
    break
  fi

  ca=$(count_adam)
  cn=$(count_nncg)
  cl=$(count_alm)
  need=$((total_per_wave * 3))
  have=$((ca + cn + cl))
  echo "[loop iter=$iter] $(date -Is)  adam ${ca}/${total_per_wave}  nncg ${cn}/${total_per_wave}  alm ${cl}/${total_per_wave}  (sum ${have}/${need})" | tee -a "$LOG_FILE"

  if [ "$ca" -ge "$total_per_wave" ] && [ "$cn" -ge "$total_per_wave" ] && [ "$cl" -ge "$total_per_wave" ]; then
    echo "[loop] All waves complete." | tee -a "$LOG_FILE"
    run_plot_login
    break
  fi

  if [ "$iter" -gt "$MAX_ITERS" ]; then
    echo "[loop] MAX_ITERS=$MAX_ITERS; exiting." | tee -a "$LOG_FILE"
    run_plot_login
    break
  fi

  existing=$(squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null | awk -v jn="$JOBNAME" '$2==jn && ($3=="RUNNING" || $3=="PENDING" || $3=="CONFIGURING") {print $1}')
  if [ -n "$existing" ]; then
    echo "[loop iter=$iter] $JOBNAME already queued [$existing]; sleep 120s" | tee -a "$LOG_FILE"
    sleep 120
    continue
  fi

  echo "[loop iter=$iter] salloc 04:00:00 $JOBNAME ..." | tee -a "$LOG_FILE"
  salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
    --job-name="$JOBNAME" \
    srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
    bash -lc "export PY='$PY' NEURALODE_PHASE_ADAM='$NEURALODE_PHASE_ADAM' NEURALODE_PHASE_NNCG='$NEURALODE_PHASE_NNCG' NEURALODE_PHASE_ALM='$NEURALODE_PHASE_ALM' COMPARE_PLOT='$COMPARE_PLOT' SKIP_FINAL_PLOT=1 && bash '$DRIVER'" \
    >> "$LOG_FILE" 2>&1
  rc=$?
  echo "[loop iter=$iter] salloc rc=$rc" | tee -a "$LOG_FILE"

  run_plot_login

  if [ "$rc" -ne 0 ]; then
    echo "[loop] sleep 60s before retry" | tee -a "$LOG_FILE"
    sleep 60
  fi
done

ca=$(count_adam)
cn=$(count_nncg)
cl=$(count_alm)
echo "[loop] EXIT $(date -Is)  adam ${ca}/${total_per_wave} nncg ${cn}/${total_per_wave} alm ${cl}/${total_per_wave}" | tee -a "$LOG_FILE"
