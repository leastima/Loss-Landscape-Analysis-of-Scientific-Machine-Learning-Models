#!/bin/bash
# Re-run CL only on the main_v2 grid with curriculum start 1/b = 0.1 (was 1.0).
# Overwrites existing JSON/ckpt under ROOT/cl/seed*/.
#
# Grid: 1/b in {1,2,5,10,15,20,25,30}, T in {1,2,4,8,12,16,20}, 5 seeds.
# Same hyperparameters as m5rA.sh except CL_INIT_INVB=0.1.
set -euo pipefail
cd /global/homes/w/wyx345/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models
source /global/homes/w/wyx345/miniconda3/etc/profile.d/conda.sh
conda activate cfd-gpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2

ROOT=/pscratch/sd/w/wyx345/odepinn_v11/main_v2
NITERS=2000
INVB=(1 2 5 10 15 20 25 30)
TS=(1 2 4 8 12 16 20)
SEEDS=(0 1 2 3 4)
PARALLEL="${PARALLEL:-8}"

CL_K=10
CL_INIT_INVB=0.1
CL_STAGE_ITERS=$NITERS

lambda_for_T () {
    case "$1" in
        1|2|4|8|12) echo 30 ;;
        16)         echo 10 ;;
        20|24)      echo 0.3 ;;
        *)          echo 0 ;;
    esac
}

run_cl () {
    local invb=$1 T=$2 seed=$3 lam=$4
    local b
    b=$(python3 -c "print(1.0/$invb)")
    local out=$ROOT/cl/seed${seed}
    mkdir -p "$out"
    local fname="b${b}_hor${T}_seed${seed}_lam${lam}"
    python3 -u run_ode_demo_pendulum.py \
        --b "$b" --horizon "$T" --y0 1.7 0 --test-y0 2.8 0 --test-horizon 20 \
        --seed "$seed" --niters $NITERS \
        --phys-weight "$lam" --phys-dt-scale --phys-points 64 \
        --method cl \
        --cl-num-stages $CL_K --cl-init-invb $CL_INIT_INVB \
        --cl-stage-iters $CL_STAGE_ITERS \
        --out-dir "$out" --tag "$fname" 2>&1 | tail -1
}

total=$((${#INVB[@]} * ${#TS[@]} * ${#SEEDS[@]}))
echo "[CL cl_init_invb=$CL_INIT_INVB] total=$total cells PARALLEL=$PARALLEL"
cnt=0
for T in "${TS[@]}"; do
    LAM=$(lambda_for_T "$T")
    echo "=== CL  T=$T  lam=$LAM ==="
    for invb in "${INVB[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_cl "$invb" "$T" "$seed" "$LAM" &
            cnt=$((cnt+1))
            if [ $((cnt % PARALLEL)) -eq 0 ]; then
                wait
            fi
        done
    done
    wait
    done_now=$(find "$ROOT/cl" -name "*.json" 2>/dev/null | wc -l)
    echo "[progress] CL T=$T  json_count=$done_now"
done
echo "CL rerun DONE cnt=$cnt"
