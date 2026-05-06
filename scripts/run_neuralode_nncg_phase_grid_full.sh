#!/bin/bash
# NeuralODE NNCG phase grid (FULL):
#   1/b   in {1,2,4,8,16,32,64,128}  (invb)
#   n_traj in {1,2,3,4,5,6,7,8}
#   ms (model seed) in {0,1,2}
# Total 192 cells.
#
# Phase 0 (per salloc): top-up missing Adam ckpts (currently 18 cells at invb=128).
# Phase 1 (per salloc): NNCG sweep with chunked-HVP fast-pass settings;
#                       skip cells whose JSON or NNCG output already exists.
#
# Output layout shared with previous (small-grid) sweep — that sweep's 48 JSONs
# are auto-detected and skipped.
set -uo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PI_REPO=/global/homes/w/wyx345/physics_informed
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python
SITE=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/lib/python3.11/site-packages
export LD_LIBRARY_PATH="${SITE}/nvidia/cu13/lib:${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/cublas/lib:${SITE}/nvidia/cuda_runtime/lib:${SITE}/nvidia/cufft/lib:${SITE}/nvidia/cusolver/lib:${SITE}/nvidia/cusparse/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvjitlink/lib:${SITE}/nvidia/nvtx/lib:${LD_LIBRARY_PATH:-}"

OUT="${NEURALODE_NNCG_PHASE_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/nncg_phase_invb_ntraj_seed}"
ADAM_BASE=/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/w0p1_hor5_nested_lam10_ntr8_inv1to128_ts0_ms3_n10000

mkdir -p "$OUT/logs"

# ---- Grid definition ---------------------------------------------------------
INVB_LIST="${INVB_LIST:-1 2 4 8 16 32 64 128}"
NTRAJ_LIST="${NTRAJ_LIST:-1 2 3 4 5 6 7 8}"
MS_LIST="${MS_LIST:-0 1 2}"

# ---- NNCG hyperparameters (match existing fast-pass) -------------------------
NNCG_ITERS=25
NNCG_RANK=10
NNCG_MU=1e-3
NNCG_LR=1.0
NNCG_CG_TOL=1e-4
NNCG_CG_MAX_ITERS=25
UPDATE_PRECOND_EVERY=5
TEST_EVERY=5
FB_CHUNK=64
BATCH_TIME_OVERRIDE=4
TAG_SUFFIX=fast

# ---- Phase 0: top-up missing Adam ckpts -------------------------------------
# Find which (invb,ntraj,ms) cells have no Adam JSON yet.
declare -a MISSING_ADAM_INVS=() MISSING_ADAM_NTRS=() MISSING_ADAM_MSS=()
for inv in $INVB_LIST; do
  for nt in $NTRAJ_LIST; do
    for ms in $MS_LIST; do
      f="$ADAM_BASE/invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam10_n10000_bt10.json"
      if [ ! -f "$f" ]; then
        MISSING_ADAM_INVS+=("$inv")
        MISSING_ADAM_NTRS+=("$nt")
        MISSING_ADAM_MSS+=("$ms")
      fi
    done
  done
done
n_missing=${#MISSING_ADAM_INVS[@]}
echo "[$(date)] phase-0: $n_missing missing Adam JSON(s) detected" | tee -a "$OUT/logs/sweep_full.log"

if [ "$n_missing" -gt 0 ]; then
  uniq_invs=$(printf "%s\n" "${MISSING_ADAM_INVS[@]}" | sort -u -n | tr '\n' ' ')
  uniq_ntrs=$(printf "%s\n" "${MISSING_ADAM_NTRS[@]}" | sort -u -n | tr '\n' ' ')
  uniq_mss=$(printf "%s\n" "${MISSING_ADAM_MSS[@]}" | sort -u -n | tr '\n' ' ')
  pairs=$(printf "%s\n" "${MISSING_ADAM_MSS[@]}" | sort -u -n | awk '{print "0:"$1}' | tr '\n' ' ')
  echo "  -> calling run_phase_invb_ntraj_phys_nested.sh INV_LIST=[$uniq_invs] NTR_LIST=[$uniq_ntrs] TS_MS_PAIRS=[$pairs]" \
    | tee -a "$OUT/logs/sweep_full.log"

  # Use the existing pipeline; it auto-skips done cells.
  INV_LIST="$uniq_invs" \
  NTR_LIST="$uniq_ntrs" \
  TS_MS_PAIRS="$pairs" \
  TRAJ_SEEDS="0" \
  MODEL_SEEDS="$uniq_mss" \
  OUT="$ADAM_BASE" \
  NITERS=10000 \
  BT=10 \
  PHYS_POINTS=64 \
  T=5 \
  TEST_HORIZON=20 \
  PHYS_WEIGHT=10 \
  PHYS_COLLOCATION=trajectory_sample \
  TEST_Y0_THETAS="2.8,1.7,1.0" \
  NTRAJ1_THETA=1.7 \
  NUM_GPUS=4 \
  MAX_JOBS=4 \
  PY="$PY" \
  DEVICE=cuda \
  bash "$PI_REPO/scripts/run_phase_invb_ntraj_phys_nested.sh" \
    >> "$OUT/logs/phase0_adam.log" 2>&1
  rc=$?
  echo "[$(date)] phase-0 finished rc=$rc" | tee -a "$OUT/logs/sweep_full.log"
fi

# ---- Phase 1: NNCG sweep on the full 192-cell grid --------------------------
cd "$REPO"
export NEURALODE_NNCG_PHASE_OUT="$OUT"

# LPT-ish ordering: heavy cells first (large invb * n_traj)
declare -a CELLS=()
for inv in 128 64 32 16 8 4 2 1; do
  in_list=0
  for x in $INVB_LIST; do [ "$x" = "$inv" ] && { in_list=1; break; }; done
  [ "$in_list" -eq 0 ] && continue
  for nt in 8 7 6 5 4 3 2 1; do
    in_list=0
    for x in $NTRAJ_LIST; do [ "$x" = "$nt" ] && { in_list=1; break; }; done
    [ "$in_list" -eq 0 ] && continue
    for ms in $MS_LIST; do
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
  i=$((i + 1))
done

run_one () {
  local key=$1 gpu=$2
  local inv nt ms
  inv=$(echo "$key" | sed -E 's/^inv([0-9]+)_nt([0-9]+)_ms([0-9]+)$/\1/')
  nt=$(echo "$key" | sed -E 's/^inv([0-9]+)_nt([0-9]+)_ms([0-9]+)$/\2/')
  ms=$(echo "$key" | sed -E 's/^inv([0-9]+)_nt([0-9]+)_ms([0-9]+)$/\3/')
  local NAME="invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam10_n10000_bt10"
  local JSON="$ADAM_BASE/${NAME}.json"
  local TAG="${NAME}_nncg_${TAG_SUFFIX}_r${NNCG_RANK}_fb${FB_CHUNK}_bto${BATCH_TIME_OVERRIDE}"
  if [[ ! -f "$JSON" ]]; then
    echo "[skip-missing-json] $NAME" | tee -a "$OUT/logs/sweep_full.log"
    return 0
  fi
  if [[ -f "$OUT/${TAG}.json" ]]; then
    echo "[skip-done] $TAG" | tee -a "$OUT/logs/sweep_full.log"
    return 0
  fi
  echo "[$(date +%H:%M:%S)] gpu=$gpu START $TAG" | tee -a "$OUT/logs/sweep_full.log"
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
  echo "[$(date +%H:%M:%S)] gpu=$gpu END $TAG rc=$rc" | tee -a "$OUT/logs/sweep_full.log"
  return "$rc"
}

worker () {
  local gpu=$1; shift
  local arr=("$@")
  for key in "${arr[@]}"; do
    run_one "$key" "$gpu" || true
  done
}

echo "[$(date)] NeuralODE NNCG full phase: ${#CELLS[@]} cells -> $OUT" | tee -a "$OUT/logs/sweep_full.log"
worker 0 "${GPU0[@]}" &
pid0=$!
worker 1 "${GPU1[@]}" &
pid1=$!
worker 2 "${GPU2[@]}" &
pid2=$!
worker 3 "${GPU3[@]}" &
pid3=$!
wait "$pid0" "$pid1" "$pid2" "$pid3"
echo "[$(date)] sweep batch finished" | tee -a "$OUT/logs/sweep_full.log"

# ---- Refresh summary csv -----------------------------------------------------
"$PY" - <<'PY'
import json, glob, os
out = os.environ.get("NEURALODE_NNCG_PHASE_OUT", "/pscratch/sd/w/wyx345/odepinn_v11/nncg_phase_invb_ntraj_seed")
rows = []
for p in sorted(glob.glob(os.path.join(out, "*_nncg_*_r*_fb*_bto*.json"))):
    with open(p) as f:
        d = json.load(f)
    tag = os.path.basename(p).replace(".json", "")
    rows.append((tag, d.get("init_from_json", ""), d.get("base_test_mae"),
                 d.get("test_mae"), d.get("base_test_rel_l2_avg"),
                 d.get("test_rel_l2_avg"), d.get("fb_chunk"), d.get("chunked_hvp")))
csv = os.path.join(out, "summary.csv")
with open(csv, "w") as f:
    f.write("tag,init_json,base_test_mae,final_test_mae,base_test_l2,final_test_l2,fb_chunk,chunked_hvp\n")
    for r in rows:
        f.write(",".join(str(x) if x is not None else "" for x in r) + "\n")
print("Wrote", csv, "rows", len(rows))
PY
