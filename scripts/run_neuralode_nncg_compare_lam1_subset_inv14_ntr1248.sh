#!/bin/bash
# NNCG refine on λ=1 Adam (euler) ckpts — subset only:
#   1/b ∈ {1, 4}  (invb 1, 4),  n_traj ∈ {1,2,4,8},  model_seed ms ∈ {0,1,2}
# Total 24 cells.  Same hyperparameters as run_neuralode_nncg_phase_smallgrid_50steps.sh.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

ADAM_BASE="${ADAM_BASE:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/euler_bs128_lam1_hor5_smallgrid_n10000}"
OUT="${NEURALODE_NNCG_COMPARE_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/nncg_lam1_compare_inv14_ntr1248_euler50}"

mkdir -p "$OUT/logs"
cd "$REPO"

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

declare -a CELLS=()
for inv in 4 1; do
  for nt in 8 4 2 1; do
    for ms in 0 1 2; do
      CELLS+=("inv${inv}_nt${nt}_ms${ms}")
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
  i=$((i+1))
done

run_one () {
  local key=$1 gpu=$2
  local inv nt ms
  inv=$(echo "$key" | sed -E 's/^inv([0-9]+)_nt([0-9]+)_ms([0-9]+)$/\1/')
  nt=$(echo "$key" | sed -E 's/^inv([0-9]+)_nt([0-9]+)_ms([0-9]+)$/\2/')
  ms=$(echo "$key" | sed -E 's/^inv([0-9]+)_nt([0-9]+)_ms([0-9]+)$/\3/')
  local NAME="invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam1_n10000_bt10"
  local JSON="$ADAM_BASE/${NAME}.json"
  local TAG="${NAME}_nncg_${TAG_FULL}"
  if [[ ! -f "$JSON" ]]; then
    echo "[skip-missing-json] $NAME" | tee -a "$OUT/logs/sweep_compare.log"
    return 0
  fi
  if [[ -f "$OUT/${TAG}.json" ]]; then
    echo "[skip-done] $TAG" | tee -a "$OUT/logs/sweep_compare.log"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] gpu=$gpu START $TAG" | tee -a "$OUT/logs/sweep_compare.log"
  CUDA_VISIBLE_DEVICES=$gpu DEVICE=cuda "$PY" -u run_neuralode_nncg_refine.py \
    --init-from-json "$JSON" \
    --out-dir "$OUT" \
    --tag "$TAG" \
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
    >> "$OUT/logs/${TAG}.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] gpu=$gpu END $TAG rc=$rc" | tee -a "$OUT/logs/sweep_compare.log"
  return "$rc"
}

worker () {
  local gpu=$1; shift
  local arr=("$@")
  for key in "${arr[@]}"; do
    run_one "$key" "$gpu" || true
  done
}

echo "[$(date)] NNCG λ=1 compare subset (24 cells) -> $OUT" | tee -a "$OUT/logs/sweep_compare.log"
worker 0 "${GPU0[@]}" &
pid0=$!
worker 1 "${GPU1[@]}" &
pid1=$!
worker 2 "${GPU2[@]}" &
pid2=$!
worker 3 "${GPU3[@]}" &
pid3=$!
wait $pid0 $pid1 $pid2 $pid3
echo "[$(date)] NNCG subset sweep finished" | tee -a "$OUT/logs/sweep_compare.log"
