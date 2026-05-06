#!/bin/bash
# salloc loop: one node × 4 GPUs, split 2+2 between rk4 and dopri5 sweeps (same
# config as euler_bs128_lam1_hor5_smallgrid_n10000, λ=1, 48 cells each).
#
# Usage (from any cwd — use absolute path or ~/run_lam1_solver_loop.sh):
#   nohup bash /global/homes/w/wyx345/run_lam1_solver_loop.sh >> ~/lam1_solver_loop.out 2>&1 &
#
# Stop: touch ~/STOP_lam1_solver_loop
set -euo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
SWEEP_SCRIPT="${SWEEP_SCRIPT:-$REPO/scripts/run_neuralode_adam_smallgrid_lam1_solver_sweep.sh}"
LOG_DIR=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/lam1_solver_logs
STOP_FILE="${STOP_FILE:-$HOME/STOP_lam1_solver_loop}"
MAX_ITERS="${MAX_ITERS:-200}"

RK_OUT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/rk4_bs128_lam1_hor5_smallgrid_n10000
DP_OUT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/dopri5_bs128_lam1_hor5_smallgrid_n10000

mkdir -p "$LOG_DIR" "$RK_OUT" "$DP_OUT"
LOG_FILE="${LOG_FILE:-$LOG_DIR/salloc_pair_loop.log}"

count_json() {
  local d="$1"
  find "$d" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l
}

iter=0
total=48

while true; do
  iter=$((iter + 1))
  if [[ -f "$STOP_FILE" ]]; then
    echo "[loop iter=$iter] STOP — exiting." | tee -a "$LOG_FILE"
    rm -f "$STOP_FILE"
    break
  fi
  rk=$(count_json "$RK_OUT")
  dp=$(count_json "$DP_OUT")
  echo "[loop iter=$iter] $(date)  rk4=${rk}/48  dopri5=${dp}/48" | tee -a "$LOG_FILE"
  if [[ "$rk" -ge $total && "$dp" -ge $total ]]; then
    echo "[loop] All sweeps complete." | tee -a "$LOG_FILE"
    break
  fi
  if [[ "$iter" -gt "$MAX_ITERS" ]]; then
    echo "[loop] MAX_ITERS=$MAX_ITERS reached." | tee -a "$LOG_FILE"
    break
  fi

  echo "[loop iter=$iter] salloc 1 node 4 GPUs 04:00:00 ..." | tee -a "$LOG_FILE"
  salloc -A m5180_g -C gpu -q interactive -N 1 -G 4 -t 04:00:00 \
    --job-name=adam_lam1_solvers \
    srun -N1 --ntasks=1 --gpus=4 --gpu-bind=none --cpu-bind=none \
    bash -lc "
      set -euo pipefail
      export REPO='$REPO'
      export SWEEP_SCRIPT='$SWEEP_SCRIPT'
      PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
      SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
      export LD_LIBRARY_PATH=\"\${SITE}/nvidia/cu13/lib:\${SITE}/nvidia/cudnn/lib:\${SITE}/nvidia/cublas/lib:\${SITE}/nvidia/cuda_runtime/lib:\${SITE}/nvidia/cufft/lib:\${SITE}/nvidia/cusolver/lib:\${SITE}/nvidia/cusparse/lib:\${SITE}/nvidia/nccl/lib:\${SITE}/nvidia/nvjitlink/lib:\${SITE}/nvidia/nvtx/lib:\${LD_LIBRARY_PATH:-}\"
      echo \"[inner] host=\$(hostname) CUDA_VISIBLE_DEVICES=\${CUDA_VISIBLE_DEVICES:-<unset>}\"
      (
        export CUDA_VISIBLE_DEVICES=0,1
        export NUM_GPUS=2 MAX_JOBS=2
        export SOLVERS_TO_RUN=rk4
        bash \"\$SWEEP_SCRIPT\"
      ) &
      (
        export CUDA_VISIBLE_DEVICES=2,3
        export NUM_GPUS=2 MAX_JOBS=2
        export SOLVERS_TO_RUN=dopri5
        bash \"\$SWEEP_SCRIPT\"
      ) &
      wait
      echo \"[inner] both sweeps finished this allocation\"
    " >> "$LOG_FILE" 2>&1
  rc=$?
  echo "[loop iter=$iter] salloc/srun rc=$rc" | tee -a "$LOG_FILE"
  [[ "$rc" -ne 0 ]] && sleep 60
done

echo "[loop] EXIT $(date) rk4=$(count_json "$RK_OUT")/48 dopri5=$(count_json "$DP_OUT")/48" | tee -a "$LOG_FILE"
