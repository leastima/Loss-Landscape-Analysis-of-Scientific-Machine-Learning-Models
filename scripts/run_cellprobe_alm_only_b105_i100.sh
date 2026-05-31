#!/usr/bin/env bash
# rho=15, N_f=500, seed/set=3: ALM only from 2k+LBFGS pretrain (model_pre_alm.pt)
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-/opt/anaconda3/envs/mits-local/bin/python}"
PRE_ALM="output_rd_alm_cellprobe_adam2k_lbfgs_alm/system_reaction_diffusion/N_f_500/nu_2.0_rho_15.0/set_3/alm/model_pre_alm.pt"
OUT="output_rd_alm_cellprobe_alm_only_b105_i100"
LOG_DIR="logs/cellprobe_alm_only_b105_i100"
mkdir -p "$LOG_DIR"

"$PYTHON" scripts/alm_from_pretrain.py \
  --pre-alm-path "$PRE_ALM" \
  --save-path "$OUT" \
  --set-idx 3 \
  --initial-seed 3 \
  --pde-params '{"nu":2, "rho":15}' \
  --num-res 500 \
  --alm-L 100 \
  --alm-beta 1.05 \
  --alm-iter 100 \
  --alm-hc 30 \
  --opt-params '{"max_iter": 10000, "history_size": 50}' \
  2>&1 | tee "$LOG_DIR/seed3.log"
