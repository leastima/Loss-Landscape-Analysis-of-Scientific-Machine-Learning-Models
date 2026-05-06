#!/bin/bash
# NeuralODE + ALM — **canonical recipe** (fixed for this project):
#   --alm-constraint **data**   (g = pred−truth on rollout; merit = L_phys × merit_weight)
#   --alm-merit-weight **1000**
#   --alm-rho-init **1024** (2^10; ρ still × alm_rho_growth each outer, default 2)
# Warm-start from existing Adam (euler, λ=1, 10k) at **1/b=4 (invb=4), n_traj=8**, seeds ms∈{0,1,2}.
# 3 jobs on 3 GPUs (GPU 3 idle on a 4-GPU node).
#
# Env:
#   OUT          output dir (default below)
#   ADAM_BASE    Adam ckpt/json root
#   NITERS       inner Adam steps total budget ≈ alm_outer × alm_inner (default 10000)
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PY="${PY:-/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python}"
cd "$REPO"

ADAM_BASE="${ADAM_BASE:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/euler_bs128_lam1_hor5_smallgrid_n10000}"
OUT="${NEURALODE_ALM_INV4_NT8_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_alm_inv4_nt8_constraint_cmp_mw1000_rho1024}"
NITERS="${NITERS:-10000}"
INV=4
NTR=8
TS=0
T=5
BT=10
LAM=1
N_ADAM=10000
SOLVER=euler
PHYS_POINTS=64
PHYS_COLLOCATION=trajectory_sample
TEST_HORIZON=20
DEVICE=cuda
NTRAJ1_THETA="${NTRAJ1_THETA:-1.7}"

# ---- canonical ALM hyperparameters (do not change without updating plot ALM_SUFFIX) ----
ALM_CONSTRAINT=data
MW=1000
RHO=$((1 << 10))   # 1024
ALM_SHORT=cdata

mkdir -p "$OUT/logs"

lam_tag() {
  "$PY" -c "w=float('$1'); s=f'{w:.6f}'.rstrip('0').rstrip('.'); print(s.replace('.','p'))"
}

nested_ic_csv() {
  local n="$1"
  "$PY" -c '
import numpy as np
import sys
n = int(sys.argv[1])
first = float(sys.argv[2])
order = [first, 1.4, 1.0, 2.1]
seen = []
for p in order:
    if not any(abs(p - s) < 1e-9 for s in seen):
        seen.append(p)
nneed = n
for x in np.linspace(1.0, 2.1, max(40, nneed * 5)):
    r = round(float(x), 2)
    if not any(abs(r - s) < 1e-9 for s in seen):
        seen.append(r)
    if len(seen) >= nneed:
        break
if len(seen) < n:
    raise SystemExit("nested_ic_csv: need at least n distinct angles")
print(",".join(f"{seen[i]:.2f}" for i in range(n)))
' "$n" "${NTRAJ1_THETA}"
}

B=$("$PY" -c "print(1.0/${INV})")
IC=$(nested_ic_csv "$NTR")
LAMTAG="$(lam_tag "$LAM")"

run_one() {
  local gpu=$1 ms=$2
  local stem="invb${INV}_ntraj${NTR}_hor${T}_ts${TS}_ms${ms}_lam${LAMTAG}_n${N_ADAM}_bt${BT}"
  local ckpt="${ADAM_BASE}/${stem}.ckpt"
  local TAG="${stem}_alm_${ALM_SHORT}_rho${RHO}_mw${MW}_n${NITERS}"
  if [[ ! -f "$ckpt" ]]; then
    echo "[skip] missing ckpt $ckpt" | tee -a "$OUT/logs/alm_inv4_nt8.log"
    return 0
  fi
  if [[ -f "$OUT/${TAG}.json" ]]; then
    echo "[skip-done] $TAG" | tee -a "$OUT/logs/alm_inv4_nt8.log"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] gpu=$gpu START $TAG  ALM constraint=$ALM_CONSTRAINT  mw=$MW rho0=$RHO" | tee -a "$OUT/logs/alm_inv4_nt8.log"
  CUDA_VISIBLE_DEVICES=$gpu DEVICE=$DEVICE "$PY" -u run_ode_demo_pendulum.py \
    --b "$B" --horizon "$T" \
    --train-y0-list "$IC" \
    --test-y0 2.8 0 --test-horizon "$TEST_HORIZON" \
    --traj-seed "$TS" --model-seed "$ms" \
    --niters "$NITERS" \
    --batch-time "$BT" \
    --solver "$SOLVER" \
    --phys-weight "$LAM" \
    --phys-collocation "$PHYS_COLLOCATION" \
    --phys-points "$PHYS_POINTS" \
    --method alm \
    --alm-constraint "$ALM_CONSTRAINT" \
    --alm-merit-weight "$MW" \
    --alm-rho-init "$RHO" \
    --init-from-ckpt "$ckpt" \
    --out-dir "$OUT" --tag "$TAG" \
    >> "$OUT/logs/${TAG}.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] gpu=$gpu END $TAG rc=$rc" | tee -a "$OUT/logs/alm_inv4_nt8.log"
  return "$rc"
}

echo "[$(date -Is)] neuralode ALM (canonical: constraint=data, mw=1000, rho0=1024) inv4 nt=8 OUT=$OUT" | tee "$OUT/logs/alm_inv4_nt8.log"

run_one 0 0 &
p0=$!
run_one 1 1 &
p1=$!
run_one 2 2 &
p2=$!

wait "$p0" "$p1" "$p2"
echo "[$(date -Is)] all seeds done" | tee -a "$OUT/logs/alm_inv4_nt8.log"
