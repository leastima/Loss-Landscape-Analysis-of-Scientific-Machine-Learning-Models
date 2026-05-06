#!/bin/bash
# One-node driver: λ=1, euler Adam ckpts in ADAM_BASE
# on grid 1/b∈{1,4} × n_traj∈{1,2,4,8} × ms∈{0,1,2}.
#   1) verify 24 Adam JSON+ckpt
#   2) NNCG refine 50 steps (from each Adam .json) → NNCG_OUT
#   3) CL columnwise INV_ORDER (default 1→4), Adam-warm col 1 → CL_OUT
#
# CL curriculum (override via env): CL_INIT_INVB=0.25, CL_INV_STEP=0.25;
#   CL_FIRST_STAGE_ITERS / CL_REST_STAGE_ITERS default 10000 each (every CL stage).
#
# Run inside salloc / interactive 4-GPU node, or from loop_salloc_neuralode_lam1_compare_inv14.sh.
set -euo pipefail

REPO=/global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
PI_REPO=/global/homes/w/wyx345/physics_informed
PY=/global/homes/w/wyx345/miniconda3/envs/cfd-gpu/bin/python

ADAM_BASE="${ADAM_BASE:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/euler_bs128_lam1_hor5_smallgrid_n10000}"
NNCG_OUT="${NNCG_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/nncg_lam1_compare_inv14_ntr1248_euler50}"
CL_OUT="${CL_OUT:-/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/cl_lam1_compare_inv14_curl25_s10k}"

echo "=== [0] verify 24 Adam cells (json+ckpt) ==="
missing=0
for inv in 1 4; do
  for nt in 1 2 4 8; do
    for ms in 0 1 2; do
      stem="invb${inv}_ntraj${nt}_hor5_ts0_ms${ms}_lam1_n10000_bt10"
      if [[ ! -f "$ADAM_BASE/${stem}.json" || ! -f "$ADAM_BASE/${stem}.ckpt" ]]; then
        echo "MISSING $stem"
        missing=$((missing+1))
      fi
    done
  done
done
if [[ "$missing" -gt 0 ]]; then
  echo "Abort: $missing missing Adam artifacts under $ADAM_BASE"
  exit 1
fi
echo "Adam subset OK (24 pairs)."

echo "=== [1] NNCG (50 steps, 4-way parallel) → $NNCG_OUT ==="
export NEURALODE_NNCG_COMPARE_OUT="$NNCG_OUT"
NEURALODE_NNCG_COMPARE_OUT="$NNCG_OUT" ADAM_BASE="$ADAM_BASE" bash "$REPO/scripts/run_neuralode_nncg_compare_lam1_subset_inv14_ntr1248.sh"

echo "=== [2] CL columnwise (INV_ORDER=${INV_ORDER:-1 4}), curriculum 1/b ${CL_INIT_INVB:-0.25}+${CL_INV_STEP:-0.25}… ==="
export REPO OUT="$CL_OUT" ADAM_OUT="$ADAM_BASE"
export INV_ORDER="${INV_ORDER:-1 4}"
export NTR_LIST="${NTR_LIST:-1 2 4 8}"
export TS_MS_PAIRS="${TS_MS_PAIRS:-0:0 0:1 0:2}"
export PHYS_WEIGHT="${PHYS_WEIGHT:-1}"
export PHYS_WEIGHTS="${PHYS_WEIGHTS:-1}"
export NITERS="${NITERS:-10000}"
export BT="${BT:-10}"
export PHYS_POINTS="${PHYS_POINTS:-64}"
export T="${T:-5}"
export TEST_HORIZON="${TEST_HORIZON:-20}"
export DEVICE=cuda
export NUM_GPUS="${NUM_GPUS:-4}"
export MAX_JOBS="${MAX_JOBS:-4}"
export SOLVER="${SOLVER:-euler}"
export CL_USE_ADAM_INIT="${CL_USE_ADAM_INIT:-1}"
export ADAM_CKPT_NITERS="${ADAM_CKPT_NITERS:-10000}"
export CL_INIT_INVB="${CL_INIT_INVB:-0.25}"
export CL_INV_STEP="${CL_INV_STEP:-0.25}"
export CL_MAX_STAGES="${CL_MAX_STAGES:-2500}"
export CL_FIRST_STAGE_ITERS="${CL_FIRST_STAGE_ITERS:-10000}"
export CL_REST_STAGE_ITERS="${CL_REST_STAGE_ITERS:-10000}"
export PY
bash "$PI_REPO/scripts/run_phase_cl_columnwise_nested.sh"

echo "=== done. NNCG -> $NNCG_OUT"
echo "===      CL -> $CL_OUT"
echo "Plot: $PY /global/homes/w/wyx345/pscratch/phase_plots/make_phase_neuralode_lam1_compare_inv14_methods.py"
echo "  export ADAM_BASE NNCG_OUT CL_OUT COMPARE_PLOT as needed"
