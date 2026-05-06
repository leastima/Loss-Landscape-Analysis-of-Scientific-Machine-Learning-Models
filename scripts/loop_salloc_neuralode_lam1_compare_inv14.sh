#!/bin/bash
# Loop-salloc: NeuralODE λ=1 subset (1/b∈{1,4}, n_traj∈{1,2,4,8}, 3 seeds).
# Runs the one-node driver (NNCG 50 refine on Adam JSON, then CL column 1→4).
#
# CL curriculum: 1/b from CL_INIT_INVB (default 0.25) by CL_INV_STEP (0.25) to target;
#   first stage CL_FIRST_STAGE_ITERS, later stages CL_REST_STAGE_ITERS (default 10k each).
#
# Resilience (same style as loop_salloc_neuralode_nncg_smallgrid_50steps.sh):
#   ${NNCG_OUT}/.neuralode_l1_cmp14.host_pid
#   ${NNCG_OUT}/.neuralode_l1_cmp14.STOP   → touch to exit cleanly
#   flock on ${NNCG_OUT}/.neuralode_l1_cmp14.lock — one loop instance
#
# Usage (login node, long-running):
#   export NNCG_OUT=/path/to/nncg_out CL_OUT=/path/to/cl_out   # optional overrides
#   nohup bash /global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/scripts/loop_salloc_neuralode_lam1_compare_inv14.sh >> ~/neuralode_l1_cmp14_loop.log 2>&1 &
#
# PINO+NNCG (physics_informed loop_salloc_phase_v2.sh) uses job name nncg_phase_v2 — independent of this loop.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
DRIVER="$REPO/scripts/run_neuralode_compare_lam1_inv14_ntr1248_driver.sh"

ADAM_BASE="${ADAM_BASE:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/euler_bs128_lam1_hor5_smallgrid_n10000}"
NNCG_OUT="${NNCG_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/nncg_lam1_compare_inv14_ntr1248_euler50}"
CL_OUT="${CL_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/cl_lam1_compare_inv14_curl25_s10k}"

mkdir -p "$NNCG_OUT/logs" "$CL_OUT/logs"

LOCK="$NNCG_OUT/.neuralode_l1_cmp14.lock"
PID_FILE="$NNCG_OUT/.neuralode_l1_cmp14.host_pid"
STOP_FILE="$NNCG_OUT/.neuralode_l1_cmp14.STOP"
LOG_FILE="$NNCG_OUT/logs/loop_l1_compare_inv14.log"

exec 200>"$LOCK"
if ! flock -n 200; then
  echo "[loop] Another instance holds $LOCK — exit." | tee -a "$LOG_FILE"
  exit 1
fi
if [[ -f "$STOP_FILE" ]]; then
  echo "[loop] Removing stale STOP." | tee -a "$LOG_FILE"
  rm -f "$STOP_FILE"
fi

HOSTN=$(hostname -s 2>/dev/null || hostname)
PGID=$(ps -o pgid= -p "$$" | tr -d ' ')
{
  echo "host=$HOSTN"; echo "pid=$$"; echo "pgid=$PGID"
  echo "started=$(date -Is)"; echo "nncg_out=$NNCG_OUT"; echo "cl_out=$CL_OUT"
  echo ""; echo "# Stop: touch $STOP_FILE"
  echo "# Hard kill: ssh $HOSTN kill $$"
} > "$PID_FILE"
trap 'rm -f "$PID_FILE"' EXIT

TAG_SUF="nncg_med_r10_fb64_bto4_n50"
declare -a EXPECTED_NNCG=()
declare -a EXPECTED_CL=()
for inv in 1 4; do
  for nt in 1 2 4 8; do
    for ms in 0 1 2; do
      base="invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam1_n10000_bt10"
      EXPECTED_NNCG+=("${base}_${TAG_SUF}.json")
      EXPECTED_CL+=("${base}.json")
    done
  done
done

count_nncg() {
  local d=0
  for f in "${EXPECTED_NNCG[@]}"; do
    [[ -f "$NNCG_OUT/$f" ]] && d=$((d + 1))
  done
  echo "$d"
}

count_cl() {
  local d=0
  for f in "${EXPECTED_CL[@]}"; do
    [[ -f "$CL_OUT/$f" ]] && d=$((d + 1))
  done
  echo "$d"
}

total_nncg=${#EXPECTED_NNCG[@]}
total_cl=${#EXPECTED_CL[@]}

iter=0
MAX_ITERS=200

while true; do
  iter=$((iter + 1))
  if [[ -f "$STOP_FILE" ]]; then
    echo "[loop iter=$iter] STOP — exiting." | tee -a "$LOG_FILE"
    rm -f "$STOP_FILE"
    break
  fi
  n_done=$(count_nncg)
  c_done=$(count_cl)
  echo "[loop iter=$iter] $(date)  nncg=${n_done}/${total_nncg}  cl=${c_done}/${total_cl}" | tee -a "$LOG_FILE"
  if [[ "$n_done" -ge "$total_nncg" && "$c_done" -ge "$total_cl" ]]; then
    echo "[loop] All NNCG + CL artifacts present." | tee -a "$LOG_FILE"
    break
  fi
  if [[ "$iter" -gt "$MAX_ITERS" ]]; then
    echo "[loop] MAX_ITERS=$MAX_ITERS reached." | tee -a "$LOG_FILE"
    break
  fi

  existing=$(squeue -u "$USER" -h -o '%i %j %T' 2>/dev/null \
    | awk '$2=="neuralode_l1_cmp" && ($3=="RUNNING"||$3=="PENDING"||$3=="CONFIGURING"){print $1}')
  if [[ -n "$existing" ]]; then
    echo "[loop iter=$iter] neuralode_l1_cmp job(s) [$existing] in queue; sleep 120s" | tee -a "$LOG_FILE"
    sleep 120
    continue
  fi

  echo "[loop iter=$iter] salloc 04:00:00 (driver: NNCG then CL) ..." | tee -a "$LOG_FILE"
  salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
    --job-name=neuralode_l1_cmp \
    srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
      bash -lc "export ADAM_BASE='$ADAM_BASE' NNCG_OUT='$NNCG_OUT' CL_OUT='$CL_OUT' && bash '$DRIVER'" \
    >> "$LOG_FILE" 2>&1
  rc=$?
  echo "[loop iter=$iter] salloc rc=$rc" | tee -a "$LOG_FILE"
  [[ "$rc" -ne 0 ]] && sleep 60
done

echo "[loop] EXIT $(date)  nncg=$(count_nncg)/${total_nncg} cl=$(count_cl)/${total_cl}" | tee -a "$LOG_FILE"
