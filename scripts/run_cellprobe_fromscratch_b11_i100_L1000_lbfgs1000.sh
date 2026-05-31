#!/usr/bin/env bash
# Full pipeline from init: 2k Adam + LBFGS + ALM(beta=1.1, iter=100, alm_L=1000).
# Same cell as cellprobe: rho=15, N_f=500, set/seed=3. Reuses existing train_3.pt (no --new_data).
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
OUT="output_rd_alm_cellprobe_fromscratch_b11_i100_L1000_lbfgs1000"
LOG_DIR="logs/cellprobe_fromscratch_b11_i100_L1000_lbfgs1000"
mkdir -p "$LOG_DIR"

echo "[fromscratch] $(date -Iseconds) start -> $OUT"
"$PYTHON" run_experiment.py \
  --save_path "$OUT" \
  --pde reaction_diffusion \
  --pde_params '{"nu":2, "rho":15}' \
  --save_model \
  --initial_seed 3 \
  --set_idx 3 \
  --hc alm \
  --L 1 \
  --alm_mu 2 \
  --alm_L 1000 \
  --alm_beta 1.1 \
  --alm_iter 100 \
  --alm_hc 30 \
  --device 0 \
  --num_res 500 \
  --num_x 257 \
  --num_t 101 \
  --epochs 2001 \
  --opt adam_lbfgs \
  --opt_params '{"switch_epochs":[2000],"adam_lr":0.001,"lbfgs_max_iter":1000,"lbfgs_history_size":50}' \
  2>&1 | tee "$LOG_DIR/seed3.log"
echo "[fromscratch] $(date -Iseconds) done rc=${PIPESTATUS[0]}"
