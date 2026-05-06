#!/bin/bash
# One phase of NeuralODE λ=1 grid: invb ∈ {1,2,4,8,16,32,64,128}, n_traj ∈ {1..8}, ms ∈ {0,1,2}.
#   adam — scratch Adam (euler, bt10, phys64, trajectory_sample, 10k iters, ts=0)
#   nncg — 50-step NNCG refine from Adam JSON (same recipe as lam1 compare)
#   alm  — canonical ALM (constraint=data, merit×1000, ρ₀=1024) warm-start from Adam ckpt
#
# Usage (inside GPU node, from REPO):
#   export NEURALODE_PHASE_ADAM=... NEURALODE_PHASE_NNCG=... NEURALODE_PHASE_ALM=...
#   bash scripts/run_neuralode_phase_inv128_ntr8_lam1_wave.sh adam
#   bash scripts/run_neuralode_phase_inv128_ntr8_lam1_wave.sh nncg
#   bash scripts/run_neuralode_phase_inv128_ntr8_lam1_wave.sh alm
#
# Defaults (override with env):
#   NEURALODE_PHASE_ADAM   Adam json/ckpt dir
#   NEURALODE_PHASE_NNCG   NNCG json out dir
#   NEURALODE_PHASE_ALM    ALM json out dir
set -uo pipefail

WAVE="${1:?usage: $0 adam|nncg|alm}"
if [[ "$WAVE" != "adam" && "$WAVE" != "nncg" && "$WAVE" != "alm" ]]; then
  echo "usage: $0 adam|nncg|alm" >&2
  exit 1
fi

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PY="${PY:-/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python}"
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

ROOT_DEFAULT=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_phase_inv128_ntr8_lam1_euler
ADAM_OUT="${NEURALODE_PHASE_ADAM:-${ROOT_DEFAULT}_adam_n10k_bt10_phys64}"
NNCG_OUT="${NEURALODE_PHASE_NNCG:-${ROOT_DEFAULT}_nncg50}"
ALM_OUT="${NEURALODE_PHASE_ALM:-${ROOT_DEFAULT}_alm_cdata_mw1000_rho1024}"

T=5
BT=10
NITERS=10000
LAM=1
TS=0
SOLVER=euler
PHYS_POINTS=64
PHYS_COLLOCATION=trajectory_sample
TEST_HORIZON=20
DEVICE=cuda
NTRAJ1_THETA="${NTRAJ1_THETA:-1.7}"
export NTRAJ1_THETA

MW=1000
RHO=$((1 << 10))
ALM_CONSTRAINT=data

NNCG_ITERS=50
NNCG_RANK=10
NNCG_MU=1e-3
NNCG_LR=1.0
NNCG_CG_TOL=1e-4
NNCG_CG_MAX_ITERS=25
UPDATE_PRECOND_EVERY=5
TEST_EVERY=5
FB_CHUNK=64
BATCH_TIME_OVERRIDE=4
TAG_SUFFIX=med
TAG_FULL="${TAG_SUFFIX}_r${NNCG_RANK}_fb${FB_CHUNK}_bto${BATCH_TIME_OVERRIDE}_n${NNCG_ITERS}"

cd "$REPO"

case "$WAVE" in
  adam) OUT="$ADAM_OUT" ;;
  nncg) OUT="$NNCG_OUT" ;;
  alm)  OUT="$ALM_OUT" ;;
esac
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

# LPT-ish: large inv first, then n_traj descending
declare -a CELLS=()
for inv in 128 64 32 16 8 4 2 1; do
  for nt in 8 7 6 5 4 3 2 1; do
    for ms in 0 1 2; do
      CELLS+=("${inv}:${nt}:${ms}")
    done
  done
done

declare -a GPU0=() GPU1=() GPU2=() GPU3=()
i=0
for key in "${CELLS[@]}"; do
  case $((i % 4)) in
    0) GPU0+=("$key") ;;
    1) GPU1+=("$key") ;;
    2) GPU2+=("$key") ;;
    3) GPU3+=("$key") ;;
  esac
  i=$((i + 1))
done

run_adam() {
  local gpu=$1 inv=$2 nt=$3 ms=$4
  local LAMTAG B IC TAG stem
  LAMTAG="$(lam_tag "$LAM")"
  B=$("$PY" -c "print(1.0/${inv})")
  IC=$(nested_ic_csv "$nt")
  TAG="invb${inv}_ntraj${nt}_hor${T}_ts${TS}_ms${ms}_lam${LAMTAG}_n${NITERS}_bt${BT}"
  if [[ -f "$OUT/${TAG}.json" ]]; then
    echo "[skip-done adam] $TAG" | tee -a "$OUT/logs/wave_${WAVE}.log"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] gpu=$gpu adam START $TAG" | tee -a "$OUT/logs/wave_${WAVE}.log"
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
    --method adam --device "$DEVICE" \
    --out-dir "$OUT" --tag "$TAG" \
    >> "$OUT/logs/${TAG}.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] gpu=$gpu adam END $TAG rc=$rc" | tee -a "$OUT/logs/wave_${WAVE}.log"
  return 0
}

run_nncg() {
  local gpu=$1 inv=$2 nt=$3 ms=$4
  local LAMTAG stem json tag
  LAMTAG="$(lam_tag "$LAM")"
  stem="invb${inv}_ntraj${nt}_hor${T}_ts${TS}_ms${ms}_lam${LAMTAG}_n${NITERS}_bt${BT}"
  json="${ADAM_OUT}/${stem}.json"
  tag="${stem}_nncg_${TAG_FULL}"
  if [[ ! -f "$json" ]]; then
    echo "[skip-missing-json] $stem" | tee -a "$OUT/logs/wave_${WAVE}.log"
    return 0
  fi
  if [[ -f "$OUT/${tag}.json" ]]; then
    echo "[skip-done nncg] $tag" | tee -a "$OUT/logs/wave_${WAVE}.log"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] gpu=$gpu nncg START $tag" | tee -a "$OUT/logs/wave_${WAVE}.log"
  CUDA_VISIBLE_DEVICES=$gpu DEVICE=$DEVICE "$PY" -u run_neuralode_nncg_refine.py \
    --init-from-json "$json" \
    --out-dir "$OUT" \
    --tag "$tag" \
    --nncg-iters "$NNCG_ITERS" \
    --nncg-rank "$NNCG_RANK" \
    --nncg-mu "$NNCG_MU" \
    --nncg-lr "$NNCG_LR" \
    --nncg-cg-tol "$NNCG_CG_TOL" \
    --nncg-cg-max-iters "$NNCG_CG_MAX_ITERS" \
    --update-precond-every "$UPDATE_PRECOND_EVERY" \
    --test-every "$TEST_EVERY" \
    --fb-chunk "$FB_CHUNK" \
    --batch-time-override "$BATCH_TIME_OVERRIDE" \
    --device cuda \
    --seed 0 \
    >> "$OUT/logs/${tag}.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] gpu=$gpu nncg END $tag rc=$rc" | tee -a "$OUT/logs/wave_${WAVE}.log"
  return 0
}

run_alm() {
  local gpu=$1 inv=$2 nt=$3 ms=$4
  local LAMTAG B IC TAG stem ckpt
  LAMTAG="$(lam_tag "$LAM")"
  B=$("$PY" -c "print(1.0/${inv})")
  IC=$(nested_ic_csv "$nt")
  stem="invb${inv}_ntraj${nt}_hor${T}_ts${TS}_ms${ms}_lam${LAMTAG}_n${NITERS}_bt${BT}"
  ckpt="${ADAM_OUT}/${stem}.ckpt"
  TAG="${stem}_alm_cdata_rho${RHO}_mw${MW}_n${NITERS}"
  if [[ ! -f "$ckpt" ]]; then
    echo "[skip-missing-ckpt] $ckpt" | tee -a "$OUT/logs/wave_${WAVE}.log"
    return 0
  fi
  if [[ -f "$OUT/${TAG}.json" ]]; then
    echo "[skip-done alm] $TAG" | tee -a "$OUT/logs/wave_${WAVE}.log"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] gpu=$gpu alm START $TAG" | tee -a "$OUT/logs/wave_${WAVE}.log"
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
  echo "[$(date +%H:%M:%S)] gpu=$gpu alm END $TAG rc=$rc" | tee -a "$OUT/logs/wave_${WAVE}.log"
  return 0
}

run_key() {
  local gpu=$1 key=$2
  IFS=: read -r inv nt ms <<<"$key"
  case "$WAVE" in
    adam) run_adam "$gpu" "$inv" "$nt" "$ms" ;;
    nncg) run_nncg "$gpu" "$inv" "$nt" "$ms" ;;
    alm)  run_alm "$gpu" "$inv" "$nt" "$ms" ;;
  esac
}

worker() {
  local gpu=$1; shift
  for key in "$@"; do
    run_key "$gpu" "$key" || true
  done
}

{
  echo "[$(date -Is)] wave=$WAVE cells=${#CELLS[@]} ADAM_OUT=$ADAM_OUT OUT=$OUT"
} | tee "$OUT/logs/wave_${WAVE}.log"

worker 0 "${GPU0[@]}" &
p0=$!
worker 1 "${GPU1[@]}" &
p1=$!
worker 2 "${GPU2[@]}" &
p2=$!
worker 3 "${GPU3[@]}" &
p3=$!

wait "$p0" "$p1" "$p2" "$p3"
echo "[$(date -Is)] wave=$WAVE all workers done" | tee -a "$OUT/logs/wave_${WAVE}.log"
