#!/bin/bash

source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# ==========================================
# CORE EXPERIMENTAL PARAMETERS
# ==========================================

# Original paper betas
# betas=(1 10 20 30 40 70)
betas=(10)

# n_colloc values
# n_colloc_values=(10 16 128 1024 8192 16384)
n_colloc_values=(8192)

# Seeds 
# seeds=(123 234 345)  # All seeds to process
# seeds=(345) # Original paper's seed
seeds=(123) # The seed I previously used

# ==========================================
# STAGE 2 PARAMETERS
# ==========================================
pde="convection"
opt="adam_lbfgs_nncg"  # Using NNCG as the second-stage optimizer
nncg_epochs=2000        # How many additional epochs to run
adam_lr=0.01           # Learning rate for NNCG
wandb_project="convection_nncg_stage2"
# nncg_mus=(0.001 0.01 0.1)  # Regularization values for NNCG
nncg_mus=(1 2 4 8 10)  # Regularization values for NNCG
# nncg_ranks=(60 120 180)  # Ranks for NNCG
nncg_ranks=(50 70 90)  # Ranks for NNCG


# ==========================================
# DIRECTORIES
# ==========================================
input_model_dir="/scratch/kenzhong/nncg_runs/models"
output_dir="/scratch/kenzhong/nncg_runs/two_stage"
mkdir -p $output_dir

# ==========================================
# AVAILABLE GPUS
# ==========================================
available_gpus=(0 6)  # Only using GPU 0 and 6

# ==========================================
# JOB MANAGEMENT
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
  if [ "${gpu_jobs[$gpu]}" -ge 3 ]; then
    return 1  # GPU already has 3 jobs
  fi
  return 0    # GPU is available
}

# Function to launch a job for stage 2 NNCG training
launch_job() {
  local beta=$1
  local n_colloc=$2
  local seed=$3
  local nncg_mu=$4
  local nncg_rank=$5
  local gpu=$6
  
  # Paths from stage 1
  local model_path="${input_model_dir}/convection_b${beta}_s${seed}_nc${n_colloc}.pt"
  local output_file="${output_dir}/convection_b${beta}_s${seed}_nc${n_colloc}_mu${nncg_mu}_rank${nncg_rank}_phase2.out"
  
  # Check if we have a model from stage 1
  if [ ! -f "$model_path" ]; then
    echo "Skipping beta=${beta}, seed=${seed}, n_colloc=${n_colloc} - no stage 1 model found"
    return
  fi
  
#   # Check if we already have results for stage 2
#   if [ -f "$output_file" ] && grep -q "train/l2re" "$output_file"; then
#     echo "Skipping beta=${beta}, seed=${seed}, n_colloc=${n_colloc} - stage 2 results already exist"
#     return
#   fi
  
  echo "Starting NNCG stage 2: beta=$beta, seed=$seed, n_colloc=${n_colloc} on GPU $gpu"
  
  # Number of collocation points from file name
  # Extract the distribution values from stage 1 output file
  stage1_log="${output_dir}/convection_b${beta}_s${seed}_nc${n_colloc}.out"
  
  echo "Calculating distribution for n_colloc=${n_colloc}"

  # Calculate point distribution (same as stage 1 script)
  if [ $n_colloc -le 2 ]; then
    num_t=2
    num_x=3
    num_res=$(( n_colloc - num_x - 2*num_t ))
    if [ $num_res -lt 1 ]; then
      num_res=1
      num_x=$(( n_colloc - num_res - 2*num_t ))
    fi
  else
    sqrt_val=$(echo "scale=4; sqrt(($n_colloc - 2) / 2)" | bc -l)
    num_t=$(echo "scale=0; $sqrt_val + 0.99" | bc)
    num_t=${num_t%%.*}
    
    if [ $num_t -lt 2 ]; then
      num_t=2
    fi
    
    num_x=$(( 2 * num_t ))
    num_res=$(( n_colloc - num_x - 2*num_t ))
  fi
  
  echo "Distribution: Residual=$num_res, IC=$num_x, BC=2×$num_t"
  
  # Launch job with NNCG optimizer
  WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \
    --seed "$seed" \
    --pde "convection" \
    --pde_params beta $beta diffusion_coefficient 0.1 \
    --opt "$opt" \
    --opt_params switch_epoch_lbfgs 0 switch_epoch_nncg 0 \
                adam_lr $adam_lr lbfgs_history_size 100 \
                precond_update_freq 20 nncg_rank $nncg_rank nncg_mu $nncg_mu \
    --num_x "$num_x" \
    --num_t "$num_t" \
    --num_res "$num_res" \
    --epochs "$nncg_epochs" \
    --wandb_project "$wandb_project" \
    --device 0 \
    --load_model "$model_path" \
    > "$output_file" 2>&1 &
  
  # Store PID and increment GPU counter
  local pid=$!
  pids+=($pid)
  gpu_jobs[$gpu]=$((gpu_jobs[$gpu] + 1))
  
  # Create tracking file
  touch "/tmp/gpu_${gpu}_pid_${pid}"
  
  echo "Launched job on GPU $gpu (PID $pid) - GPU now has ${gpu_jobs[$gpu]} jobs"
}

# Function to clean up and update job tracking
cleanup_jobs() {
  local old_pids=("${pids[@]}")
  
  pids=()
  for pid in "${old_pids[@]}"; do
    if kill -0 $pid 2>/dev/null; then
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
}

# Build a list of all configurations
configs=()
for beta in "${betas[@]}"; do
  for n_colloc in "${n_colloc_values[@]}"; do
    for seed in "${seeds[@]}"; do
      for nncg_mu in "${nncg_mus[@]}"; do
        for nncg_rank in "${nncg_ranks[@]}"; do
          configs+=("$beta $n_colloc $seed $nncg_mu $nncg_rank")
        done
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

# Process all configurations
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
      launch_job "${config[0]}" "${config[1]}" "${config[2]}" "${config[3]}" "${config[4]}" "$gpu"
      completed_configs=$((completed_configs + 1))
      made_progress=true
    fi
  done
  
  # Wait if no progress made
  if [ "$made_progress" = false ]; then
    echo "Waiting for GPUs to free up... ($completed_configs/$total_configs complete)"
    sleep 40
  fi
done

# Wait for final jobs to complete
echo "All jobs allocated! Waiting for ${#pids[@]} jobs to finish..."
while [ ${#pids[@]} -gt 0 ]; do
  sleep 50
  cleanup_jobs
  echo "Still waiting for ${#pids[@]} jobs to finish..."
done

echo "NNCG Stage 2 completed successfully!"