#!/bin/bash

# Get the directory where the script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

# Clean up orphaned tracking files
echo "Cleaning up orphaned tracking files from previous runs..."
for tracking_file in /tmp/gpu_*_pid_*; do
  if [ -f "$tracking_file" ]; then
    pid=$(echo "$tracking_file" | grep -o "pid_[0-9]*" | sed 's/pid_//')
    if ! ps -p "$pid" >/dev/null; then
      echo "Removing orphaned tracking file: $tracking_file (PID $pid not running)"
      rm "$tracking_file"
    else
      echo "Found tracking file for running process: $tracking_file (PID $pid)"
    fi
  fi
done

# Parameters for the sweep
pdes=("wave")
optimizers=("adam_lbfgs_nncg")
seeds=(123 234)
c_values=(0.1 0.5 1 2 3 4 5 6)
n_collocs=(5 10 50 100 250 500 1000 2000 5000 10000)

# ============ Optimizer / model defaults ============
ADAM_LR=1e-4
LBFGS_LR=1.0
LBFGS_HISTORY_SIZE=100
LBFGS_SWITCH_EPOCH=1000
NNCG_SWITCH_EPOCH=3000
PRECOND_UPDATE_FREQ=20
NNCG_RANK=60
NNCG_MU=0.01
EPOCHS_ADAM_LBFGS_NNCG=5000

num_layers=4
num_neurons=50
num_x=257
num_t=101
loss="mse"
wandb_project="wave_nncg_server"

save_path="output"
hc="none"
L=1
alm_L=100
alm_beta=2
alm_iter=10
alm_weight_decay=0

# ==========================================
# SPECIFY WHICH GPUS TO USE HERE
available_gpus=(2 3)
# ==========================================

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

pids=()

# GPU tracking array
declare -A gpu_jobs
for gpu in "${available_gpus[@]}"; do
  gpu_jobs[$gpu]=0
done

# Function to check if GPU is free
is_gpu_free() {
  local gpu=$1

  if [ "${gpu_jobs[$gpu]}" -ge 1 ]; then
    return 1
  fi

  return 0
}

# Function to launch a job on a GPU
launch_job() {
  local pde=$1
  local opt=$2
  local seed=$3
  local c=$4
  local num_res=$5
  local gpu=$6

  local opt_epochs="$EPOCHS_ADAM_LBFGS_NNCG"
  local pde_params="{\"beta\":2,\"c\":$c}"
  local opt_params="{\"adam_lr\":$ADAM_LR,\"lbfgs_lr\":$LBFGS_LR,\"lbfgs_history_size\":$LBFGS_HISTORY_SIZE,\"switch_epoch_lbfgs\":$LBFGS_SWITCH_EPOCH,\"switch_epoch_nncg\":$NNCG_SWITCH_EPOCH,\"precond_update_freq\":$PRECOND_UPDATE_FREQ,\"nncg_rank\":$NNCG_RANK,\"nncg_mu\":$NNCG_MU}"
  local log_file="${LOG_DIR}/wave_nncg_seed${seed}_c${c}_numres${num_res}.log"

  echo "Starting pde=$pde, opt=$opt, seed=$seed, c=$c, num_res=$num_res on GPU $gpu"
  echo "Log file: $log_file"

  eval "CUDA_VISIBLE_DEVICES=$gpu python -u run_experiment.py \
    --initial_seed $seed \
    --pde $pde \
    --pde_params '$pde_params' \
    --opt $opt \
    --opt_params '$opt_params' \
    --num_layers $num_layers \
    --num_neurons $num_neurons \
    --loss $loss \
    --num_x $num_x \
    --num_t $num_t \
    --num_res $num_res \
    --epochs $opt_epochs \
    --wandb_project $wandb_project \
    --device 0 \
    --save_path $save_path \
    --new_data \
    --hc $hc \
    --L $L \
    --alm_L $alm_L \
    --alm_beta $alm_beta \
    --alm_iter $alm_iter \
    --alm_weight_decay $alm_weight_decay \
    > $log_file 2>&1 &"

  local pid=$!
  pids+=($pid)
  gpu_jobs[$gpu]=$((gpu_jobs[$gpu] + 1))
  touch "/tmp/gpu_${gpu}_pid_${pid}"

  echo "Launched pde=$pde, opt=$opt, seed=$seed, c=$c, num_res=$num_res on GPU $gpu (PID $pid)"
  echo "GPU $gpu now has ${gpu_jobs[$gpu]} jobs"
}

# Function to clean up and update job tracking
cleanup_jobs() {
  local old_pids=("${pids[@]}")

  pids=()
  for pid in "${old_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      pids+=($pid)
    else
      for gpu in "${available_gpus[@]}"; do
        if [ -f "/tmp/gpu_${gpu}_pid_${pid}" ]; then
          gpu_jobs[$gpu]=$((gpu_jobs[$gpu] - 1))
          echo "Process $pid on GPU $gpu finished. Count now ${gpu_jobs[$gpu]}"
          rm "/tmp/gpu_${gpu}_pid_${pid}"
        fi
      done
    fi
  done

  verify_gpu_counts
}

# Function to verify and correct GPU counts
verify_gpu_counts() {
  for gpu in "${available_gpus[@]}"; do
    local actual_count
    actual_count=$(ls -1 /tmp/gpu_${gpu}_pid_* 2>/dev/null | wc -l)

    if [ "$actual_count" != "${gpu_jobs[$gpu]}" ]; then
      echo "WARNING: GPU $gpu count mismatch. Counter: ${gpu_jobs[$gpu]}, Files: $actual_count"
      gpu_jobs[$gpu]=$actual_count
    fi
  done
}

# Build a list of all configurations
configs=()
for pde in "${pdes[@]}"; do
  for opt in "${optimizers[@]}"; do
    for seed in "${seeds[@]}"; do
      for c in "${c_values[@]}"; do
        for num_res in "${n_collocs[@]}"; do
          configs+=("$pde $opt $seed $c $num_res")
        done
      done
    done
  done
done

# Initial cleanup
cleanup_jobs

total_configs=${#configs[@]}
completed_configs=0
failed_configs=0

echo "Total configurations to run: $total_configs"
echo "Initial GPU status:"
for gpu in "${available_gpus[@]}"; do
  if is_gpu_free "$gpu"; then
    echo "GPU $gpu is available"
  else
    echo "GPU $gpu is NOT available"
  fi
done

echo "Starting job allocation - one job per GPU..."
while [ $completed_configs -lt $total_configs ]; do
  cleanup_jobs
  made_progress=false

  for gpu in "${available_gpus[@]}"; do
    if [ $completed_configs -ge $total_configs ]; then
      break
    fi

    if is_gpu_free "$gpu"; then
      config="${configs[$completed_configs]}"
      read -r pde opt seed c num_res <<< "$config"
      launch_job "$pde" "$opt" "$seed" "$c" "$num_res" "$gpu"
      completed_configs=$((completed_configs + 1))
      made_progress=true
      sleep 2
    fi
  done

  if [ "$made_progress" = false ]; then
    echo "No GPUs available right now. Waiting 30 seconds..."
    sleep 30
  fi
done

echo "All jobs have been launched. Waiting for remaining jobs to finish..."
while [ ${#pids[@]} -gt 0 ]; do
  cleanup_jobs
  echo "Still running: ${#pids[@]} jobs"
  sleep 20
done

echo "All Wave NNCG jobs completed."
