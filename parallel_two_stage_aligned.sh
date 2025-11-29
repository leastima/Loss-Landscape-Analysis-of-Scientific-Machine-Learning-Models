#!/bin/bash
# filepath: /jumbo/yaoqingyang/kenzhong/opt_for_pinns/parallel_paper_optimal.sh

# Activate the appropriate virtual environment
source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# Clean up orphaned tracking files
echo "Cleaning up orphaned tracking files from previous runs..."
for tracking_file in /tmp/gpu_*_pid_*; do
  if [ -f "$tracking_file" ]; then
    pid=$(echo "$tracking_file" | grep -o "pid_[0-9]*" | sed 's/pid_//')
    if ! ps -p "$pid" > /dev/null; then
      echo "Removing orphaned tracking file: $tracking_file (PID $pid not running)"
      rm "$tracking_file"
    fi
  fi
done

# Parameters for the sweep - based on paper's optimal settings
pdes=("convection")
seeds=(79)
betas=(2 5 7 15 30 70)
num_res_values=(8 16 128 1024 8192 16384)
num_layers=4
num_neurons=50
epochs=14500  # Match paper's total epochs
switch_epoch_lbfgs=11000  # From paper
switch_epoch_nncg=12500   # From paper
adam_lr=0.0001           # From paper
precond_update_freq=20   # From paper
nncg_rank=60             # From paper
nncg_mu=0.001            # From paper (middle value of their range)
wandb_project="pinn_paper_optimal"

# IMPORTANT: New directory to clearly separate results
output_dir="/scratch/kenzhong/nncg_runs/paper_optimal"
mkdir -p $output_dir

# ==========================================
# SPECIFY WHICH GPUS TO USE HERE
available_gpus=(0 1 2 3 4 5 6 7)
# ==========================================

pids=()

# GPU tracking array
declare -A gpu_jobs
for gpu in "${available_gpus[@]}"; do
  gpu_jobs[$gpu]=0
done

# Function to check if GPU is free
is_gpu_free() {
  local gpu=$1
  
  # Allow up to 2 jobs per GPU
  if [ "${gpu_jobs[$gpu]}" -ge 2 ]; then
    return 1
  fi
  
  # Get GPU line from gpustat
  local gpu_line=$(gpustat | grep "^\[$gpu\]")
  
  # If we already have 1 job on this GPU, just confirm it's our job
  if [ "${gpu_jobs[$gpu]}" -eq 1 ]; then
    local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
    local your_username="f007zmd"
    
    if echo "$usernames" | grep -v "$your_username" > /dev/null; then
      return 1  # Someone else is using this GPU
    else
      return 0  # Our user already has 1 job, can add a second
    fi
  fi
  
  # For completely empty GPUs
  if echo "$gpu_line" | grep -q "0 / [0-9]* MB |$"; then
    return 0  # GPU is completely free
  fi
  
  # Extract usernames from gpustat output
  local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
  local your_username="f007zmd"
  
  # Check if only our user is on this GPU
  if [ -z "$usernames" ] || ! echo "$usernames" | grep -v "$your_username" > /dev/null; then
    return 0  # GPU has no users or only our user
  fi
  
  return 1  # Other users are on this GPU
}

# Function to launch a job with paper's optimal settings
launch_optimal_job() {
  local pde=$1
  local seed=$2
  local beta=$3
  local num_res=$4
  local gpu=$5
  
  # Set grid size based on num_res
  local num_x=100
  local num_t=100
  # For large num_res, use larger grid to ensure enough points
  if [ "$num_res" -ge 10000 ]; then
    num_x=200
  fi
  
  # Set PDE parameters
  local pde_params=""
  if [ "$pde" == "convection" ]; then
    pde_params="--pde_params beta $beta diffusion_coefficient 0.1"
  elif [ "$pde" == "reaction" ]; then
    pde_params="--pde_params reaction_rate $beta"
  elif [ "$pde" == "wave" ]; then
    pde_params="--pde_params wave_speed $beta"
  fi
  
  echo "Starting optimal run: pde=$pde, seed=$seed, beta=$beta, num_res=$num_res on GPU $gpu"
  
  # Launch the job with proper switch epochs
  WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \
    --seed "$seed" \
    --pde "$pde" \
    $pde_params \
    --opt "adam_lbfgs_nncg" \
    --opt_params switch_epochs 0 adam_lr $adam_lr lbfgs_history_size 100 switch_epoch_lbfgs $switch_epoch_lbfgs switch_epoch_nncg $switch_epoch_nncg precond_update_freq $precond_update_freq nncg_rank $nncg_rank nncg_mu $nncg_mu \
    --num_layers "$num_layers" \
    --num_neurons "$num_neurons" \
    --loss "mse" \
    --num_x "$num_x" \
    --num_t "$num_t" \
    --num_res "$num_res" \
    --epochs "$epochs" \
    --wandb_project "$wandb_project" \
    --device 0 \
    > "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}.out" 2>&1 &
  
  # Store PID and increment GPU counter
  local pid=$!
  pids+=($pid)
  gpu_jobs[$gpu]=$((gpu_jobs[$gpu] + 1))
  
  # Create tracking file
  touch "/tmp/gpu_${gpu}_pid_${pid}"
  
  echo "Launched optimal job: pde=$pde, seed=$seed, beta=$beta, num_res=$num_res on GPU $gpu (PID $pid)"
  echo "GPU $gpu now has ${gpu_jobs[$gpu]} jobs"
}

# Function to clean up and update job tracking
cleanup_jobs() {
  # Get original PIDs
  local old_pids=("${pids[@]}")
  
  # Update PID list with only running processes
  pids=()
  for pid in "${old_pids[@]}"; do
    if kill -0 $pid 2>/dev/null; then
      pids+=($pid)
    else
      # Track finished jobs by GPU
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

verify_gpu_counts() {
  for gpu in "${available_gpus[@]}"; do
    local actual_count=$(ls -1 /tmp/gpu_${gpu}_pid_* 2>/dev/null | wc -l)
    
    if [ "$actual_count" != "${gpu_jobs[$gpu]}" ]; then
      echo "WARNING: GPU $gpu count mismatch! Counter: ${gpu_jobs[$gpu]}, Files: $actual_count"
      gpu_jobs[$gpu]=$actual_count
    fi
  done
}

# Build a list of all configurations
configs=()
for pde in "${pdes[@]}"; do
  for seed in "${seeds[@]}"; do
    for beta in "${betas[@]}"; do
      for num_res in "${num_res_values[@]}"; do
        configs+=("$pde $seed $beta $num_res")
      done
    done
  done
done

# Initial cleanup
cleanup_jobs

# Count configurations
total_configs=${#configs[@]}
completed_configs=0
echo "Total configurations to run: $total_configs"

# Scan GPUs and report status
echo "Initial GPU status:"
for gpu in "${available_gpus[@]}"; do
  if is_gpu_free $gpu; then
    echo "GPU $gpu is available"
  else
    echo "GPU $gpu is NOT available"
  fi
done

# Allocate jobs to GPUs
echo "Starting job allocation - up to 2 jobs per GPU..."
while [ $completed_configs -lt $total_configs ]; do
  # Clean up before allocation
  cleanup_jobs
  
  # Try to allocate jobs to free GPUs
  made_progress=false
  
  for gpu in "${available_gpus[@]}"; do
    # Skip if all configs completed
    if [ $completed_configs -ge $total_configs ]; then
      break
    fi
    
    # Check if GPU is free
    if is_gpu_free $gpu; then
      IFS=' ' read -ra config <<< "${configs[$completed_configs]}"
      launch_optimal_job "${config[0]}" "${config[1]}" "${config[2]}" "${config[3]}" "$gpu"
      completed_configs=$((completed_configs + 1))
      made_progress=true
    fi
  done
  
  # Wait if no progress made
  if [ "$made_progress" = false ]; then
    echo "Waiting for GPUs to free up... ($completed_configs/$total_configs complete)"
    sleep 60
  fi
done

# Wait for final jobs to complete
echo "All jobs allocated! Waiting for ${#pids[@]} jobs to finish..."
while [ ${#pids[@]} -gt 0 ]; do
  sleep 30
  cleanup_jobs
  echo "Still waiting for ${#pids[@]} jobs to finish..."
done

echo "All jobs completed successfully."