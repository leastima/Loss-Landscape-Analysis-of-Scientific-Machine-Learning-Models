#!/bin/bash
# Compare ADAM vs ALM on one main_v2 cell: same Adam-style L_data / L_phys / L_data+λL_phys
# on each checkpoint. Existing JSON is unchanged unless MERGE_INTO_JSON=1.
#
# Usage:
#   ROOT=/pscratch/sd/w/wyx345/odepinn_v11/main_v2 TAG=b0.03333333333333333_hor12_seed0_lam30 SEED=0 bash scripts/eval_adam_style_one_cell.sh
#   MERGE_INTO_JSON=1 ...   # add eval_* keys into both json files
set -euo pipefail
ROOT="${ROOT:-/pscratch/sd/w/wyx345/odepinn_v11/main_v2}"
TAG="${TAG:-b0.03333333333333333_hor12_seed0_lam30}"
SEED="${SEED:-0}"
NB="${NB:-512}"
DEVICE="${DEVICE:-cpu}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
PY="${PY:-python}"
MERGE_INTO_JSON="${MERGE_INTO_JSON:-0}"

merge_adam=()
merge_alm=()
if [[ "$MERGE_INTO_JSON" == "1" ]]; then
  merge_adam=(--merge-into-json "$ROOT/seed${SEED}/${TAG}.json")
  merge_alm=(--merge-into-json "$ROOT/alm/seed${SEED}/${TAG}.json")
fi

echo "======== ADAM ($ROOT/seed${SEED}/${TAG}) ========"
$PY eval_neuralode_adam_style_losses.py \
  --ckpt "$ROOT/seed${SEED}/${TAG}.ckpt" \
  --from-json "$ROOT/seed${SEED}/${TAG}.json" \
  --num-batches "$NB" --label "ADAM_${TAG}_seed${SEED}" --device "$DEVICE" \
  "${merge_adam[@]}"

echo "======== ALM ($ROOT/alm/seed${SEED}/${TAG}) ========"
$PY eval_neuralode_adam_style_losses.py \
  --ckpt "$ROOT/alm/seed${SEED}/${TAG}.ckpt" \
  --from-json "$ROOT/alm/seed${SEED}/${TAG}.json" \
  --num-batches "$NB" --label "ALM_${TAG}_seed${SEED}" --device "$DEVICE" \
  "${merge_alm[@]}"
