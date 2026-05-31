#!/bin/bash
# =============================================================================
# Convection PINN Phase Plot Sweep
#
# Usage:
#   bash sh/pinn/convection_phase_sweep.sh numres   # beta × numres sweep
#   bash sh/pinn/convection_phase_sweep.sh arch     # beta × (width × depth) sweep
#
# Two sweep modes
# ---------------
# numres: fix width=50 depth=4, vary beta × numres
# arch  : fix numres=10000, vary beta × width × depth
#         (run separately for beta=10, beta=30, beta=50)
#
# Optimizers: sgd (20000 epochs, lr=1e-3)
#             adam (20000 epochs, lr=1e-3)
#             lbfgs (100 epochs, max_iter=100, lr=1.0)
# Seeds: 0 1 2
# Parallel workers: MAX_JOBS=6
# =============================================================================

SWEEP_MODE=${1:-numres}   # numres | arch
MAX_JOBS=6
LOG_DIR="logs/phase_sweep"
mkdir -p "$LOG_DIR"

# ---- GPU detection ----------------------------------------------------------
if ! command -v nvidia-smi &>/dev/null; then
    USE_CPU=true
else
    gpu_count=$(nvidia-smi -L 2>/dev/null | wc -l)
    [ "$gpu_count" -eq 0 ] && USE_CPU=true || USE_CPU=false
fi

get_free_gpu() {
    if [ "$USE_CPU" = true ]; then echo "cpu"; return; fi
    nvidia-smi --query-gpu=index,memory.used,memory.total \
        --format=csv,noheader,nounits | \
    awk 'BEGIN{best=-1; best_used=999999}
         {idx=$1; used=$2; total=$3; pct=used/total*100;
          if(pct<50 && used<best_used){best=idx; best_used=used}}
         END{print best}'
}

get_running_jobs() { jobs -rp | wc -l; }

wait_for_slot() {
    while [ "$(get_running_jobs)" -ge "$MAX_JOBS" ]; do sleep 10; done
}

# ---- run one experiment -----------------------------------------------------
run_job() {
    local opt=$1 beta=$2 numres=$3 width=$4 depth=$5 seed=$6

    # Optimizer-specific epochs and params
    local epochs opt_params_json log_freq
    if [ "$opt" = "lbfgs" ]; then
        epochs=100
        opt_params_json='{"lr":1.0,"max_iter":100,"history_size":100}'
        log_freq=99999   # LBFGS logs every epoch anyway (100 entries); keep for parity
    else
        epochs=20000
        opt_params_json='{"lr":1e-3}'
        log_freq=99999   # disable mid-training Hessian for speed
    fi

    # save_path encodes optimizer (and arch for arch sweep)
    local arch_suffix=""
    if [ "$SWEEP_MODE" = "arch" ]; then
        arch_suffix="/w${width}_d${depth}"
    fi
    local save_path="output/${opt}${arch_suffix}"

    local pde_params
    pde_params=$(printf '{"beta":%d}' "$beta")

    local log_file="${LOG_DIR}/opt${opt}_b${beta}_nf${numres}_w${width}_d${depth}_s${seed}.log"

    local cmd="python run_experiment.py \
      --save_path '${save_path}' \
      --pde convection \
      --pde_params '${pde_params}' \
      --opt ${opt} \
      --opt_params '${opt_params_json}' \
      --num_neurons ${width} \
      --num_layers ${depth} \
      --num_res ${numres} \
      --epochs ${epochs} \
      --log_freq ${log_freq} \
      --new_data \
      --save_model \
      --initial_seed ${seed} \
      --hc none \
      --set_idx 0 \
      --device ${device_id}"

    echo "[LAUNCH] opt=${opt} beta=${beta} nf=${numres} w=${width} d=${depth} seed=${seed} -> ${log_file}"
    eval "$cmd > '${log_file}' 2>&1 &"
}

# ---- sweep configurations ---------------------------------------------------
OPT_LIST=(sgd adam lbfgs)
SEED_LIST=(0 1 2)

if [ "$SWEEP_MODE" = "numres" ]; then
    BETA_LIST=(10 20 30 50 70)
    NUMRES_LIST=(100 500 1000 2000 5000 10000)
    FIXED_WIDTH=50
    FIXED_DEPTH=4

    echo "===== numres sweep: beta × numres (width=${FIXED_WIDTH}, depth=${FIXED_DEPTH}) ====="
    exp_count=0
    for opt in "${OPT_LIST[@]}"; do
        for seed in "${SEED_LIST[@]}"; do
            for beta in "${BETA_LIST[@]}"; do
                for numres in "${NUMRES_LIST[@]}"; do
                    wait_for_slot
                    if [ "$USE_CPU" = true ]; then
                        device_id="cpu"
                    else
                        device_id=$(get_free_gpu)
                        while [ -z "$device_id" ] || [ "$device_id" -lt 0 ]; do
                            sleep 15; device_id=$(get_free_gpu)
                        done
                    fi
                    run_job "$opt" "$beta" "$numres" "$FIXED_WIDTH" "$FIXED_DEPTH" "$seed"
                    exp_count=$((exp_count + 1))
                    sleep 2
                done
            done
        done
    done

elif [ "$SWEEP_MODE" = "arch" ]; then
    BETA_LIST=(10 30 50)
    WIDTH_LIST=(10 50 100 200)
    DEPTH_LIST=(2 4 6 8)
    FIXED_NUMRES=10000

    echo "===== arch sweep: beta × width × depth (numres=${FIXED_NUMRES}) ====="
    exp_count=0
    for opt in "${OPT_LIST[@]}"; do
        for seed in "${SEED_LIST[@]}"; do
            for beta in "${BETA_LIST[@]}"; do
                for width in "${WIDTH_LIST[@]}"; do
                    for depth in "${DEPTH_LIST[@]}"; do
                        wait_for_slot
                        if [ "$USE_CPU" = true ]; then
                            device_id="cpu"
                        else
                            device_id=$(get_free_gpu)
                            while [ -z "$device_id" ] || [ "$device_id" -lt 0 ]; do
                                sleep 15; device_id=$(get_free_gpu)
                            done
                        fi
                        run_job "$opt" "$beta" "$FIXED_NUMRES" "$width" "$depth" "$seed"
                        exp_count=$((exp_count + 1))
                        sleep 2
                    done
                done
            done
        done
    done

else
    echo "[ERROR] Unknown SWEEP_MODE='${SWEEP_MODE}'. Use 'numres' or 'arch'."
    exit 1
fi

wait
echo ""
echo "✅ Phase sweep (${SWEEP_MODE}) completed — ${exp_count} experiments launched."
echo "   Logs: ${LOG_DIR}/"
echo "   Outputs: output/{sgd,adam,lbfgs}[/w{W}_d{D}]/system_convection/..."
