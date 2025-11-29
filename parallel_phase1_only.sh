#!/bin/bash
# filepath: /jumbo/yaoqingyang/kenzhong/opt_for_pinns/phase1_only.sh
# This one is for running phase 1 EXACTLY the same as was in convection_adam_lbfgs_nncg_best.sh

source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# Parameters for the sweep
pdes=("convection")
seeds=(123)
# seeds=(23 56 79)
betas=(1 10 20 30 40 70)
n_colloc_values=(10 16 128 1024 8192 16384)
# n_colloc_values=(10000)
num_layers=4
num_neurons=50
phase1_epochs=12500
wandb_phase1_project="pinn_nncg_phase1"
# num_x=257
# num_t=101
# num_res=10000

# ==========================================
# SPECIFY WHICH GPUS TO USE HERE
available_gpus=(0 1 2 3 4 5 6 7)  # Using all available GPUs
# ==========================================

# Create output directories if they don't exist
output_dir="/scratch/kenzhong/nncg_runs/two_stage"
model_dir="/scratch/kenzhong/nncg_runs/models"
mkdir -p $output_dir
mkdir -p $model_dir

pids=()

# GPU tracking array
declare -A gpu_jobs
for gpu in "${available_gpus[@]}"; do
  gpu_jobs[$gpu]=0
done

# Function to check if GPU is free
is_gpu_free() { # This function allows up to 3 jobs per GPU, checking if the GPU is free
  local gpu=$1

  # Allow up to 3 jobs per GPU
  if [ "${gpu_jobs[$gpu]}" -ge 3 ]; then
    return 1  # GPU already has 3 jobs
  fi
  
  # Get GPU line from gpustat
  local gpu_line=$(gpustat | grep "^\[$gpu\]")
  
  # If we already have 1 job on this GPU, just confirm it's our job
  if [ "${gpu_jobs[$gpu]}" -eq 1 ]; then
    # Extract usernames from gpustat output
    local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
    
    # Your username
    local your_username="f007zmd"
    
    # Make sure only our user is on this GPU
    if echo "$usernames" | grep -v "$your_username" > /dev/null; then
      return 1  # Someone else is using this GPU
    else
      return 0  # Our user already has 1 job, can add a second
    fi
  fi
  
  # For completely empty GPUs, use the original check
  if echo "$gpu_line" | grep -q "0 / [0-9]* MB |$"; then
    return 0  # GPU is completely free
  fi
  
  # Extract usernames from gpustat output
  local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
  
  # Your username
  local your_username="f007zmd"
  
  # Check if only our user is on this GPU
  if [ -z "$usernames" ] || ! echo "$usernames" | grep -v "$your_username" > /dev/null; then
    return 0  # GPU has no users or only our user
  fi
  
  return 1  # Other users are on this GPU
}
# # Function to check if GPU is free (TEMPORARY FIX - forces use of GPUs 6 and 7 only)
# is_gpu_free() {
#   local gpu=$1

#   # Only allow GPUs 6 and 7
#   if [ "$gpu" != "2" ] && [ "$gpu" != "7" ]; then
#     return 1  # Not GPU 6 or 7, reject
#   fi
  
#   # Check if we already have a job on this GPU
#   if [ "${gpu_jobs[$gpu]}" -ge 3 ]; then
#     return 1  # We already have 3 jobs on this GPU
#   fi

#   # GPU 6 or 7 with no jobs from us - it's free
#   return 0
# }

# Function to launch a Phase 1 job on a GPU
launch_phase1_job() {
  local pde=$1
  local seed=$2
  local beta=$3
  local n_colloc=$4
  local gpu=$5
  
  # Mathematical optimal point allocation
  # Formula: num_x * num_t = n_colloc - 2, with num_x = 2 * num_t
  
  # Calculate minimum num_t based on formula: num_t = ceil(sqrt((n_colloc - 2) / 2))
  if [ $n_colloc -le 2 ]; then
    # Handle edge case for very small n_colloc
    num_t=2
    num_x=3
    num_res=$(( n_colloc - num_x - 2*num_t ))
    if [ $num_res -lt 1 ]; then
      num_res=1
      num_x=$(( n_colloc - num_res - 2*num_t ))
    fi
  else
    # Use mathematical formula
    sqrt_val=$(echo "scale=4; sqrt(($n_colloc - 2) / 2)" | bc -l)
    num_t=$(echo "scale=0; $sqrt_val + 0.99" | bc)  # Ceiling function

    # IMPORTANT: Strip any decimal part before using in arithmetic operations
    num_t=${num_t%%.*}  # Remove decimal part if any
    
    # Ensure minimum values
    if [ $num_t -lt 2 ]; then
      num_t=2
    fi
    
    # Calculate num_x using 2:1 ratio
    num_x=$(( 2 * num_t ))
    
    # Calculate num_res from the total
    num_res=$(( n_colloc - num_x - 2*num_t ))
    
    # Verify grid size constraint
    grid_size=$(( (num_x-2)*(num_t-1) ))
    
    # If constraint violated, adjust slightly
    if [ $num_res -gt $grid_size ]; then
      echo "Adjusting points: num_res=$num_res exceeds grid_size=$grid_size"
      num_res=$grid_size
      # Redistribute excess points to boundaries
      excess=$(( n_colloc - num_res - num_x - 2*num_t ))
      num_x=$(( num_x + excess ))
    fi
  fi
  
  # Final verification that points add up to exactly n_colloc
  total_calculated=$(( num_res + num_x + 2*num_t ))
  if [ $total_calculated -ne $n_colloc ]; then
    echo "Final adjustment: got $total_calculated instead of $n_colloc"
    adjustment=$(( n_colloc - total_calculated ))
    num_x=$(( num_x + adjustment ))
  fi
  
  # Verify grid constraint one more time
  grid_size=$(( (num_x-2)*(num_t-1) ))
  if [ $num_res -gt $grid_size ]; then
    echo "Warning: num_res=$num_res still exceeds grid_size=$grid_size after adjustment"
    num_res=$grid_size
    num_x=$(( n_colloc - num_res - 2*num_t ))
  fi
  
  echo "Optimal point distribution for n_colloc=$n_colloc:"
  echo "  - Residual: $num_res points (grid_size: $grid_size)"
  echo "  - IC boundary: $num_x points"
  echo "  - BC boundaries: $num_t×2 points ($((2*num_t)) total)"
  echo "  - Total: $(( num_res + num_x + 2*num_t )) points"
  
  # Set PDE parameters
  local pde_params=""
  if [ "$pde" == "convection" ]; then
    # pde_params="--pde_params beta $beta diffusion_coefficient 0.1"
    pde_params="--pde_params beta $beta"
  elif [ "$pde" == "reaction" ]; then
    pde_params="--pde_params reaction_rate $beta"
  elif [ "$pde" == "wave" ]; then
    pde_params="--pde_params wave_speed $beta"
  fi
  
  # Define model path - using n_colloc in the filename
  local model_path="${model_dir}/stage1_${pde}_b${beta}_s${seed}_nc${n_colloc}.pt"
  local output_file="${output_dir}/${pde}_b${beta}_s${seed}_nc${n_colloc}_phase1.out"
  
  # Check if we already have Phase 1 results for this configuration
  if [ -f "$output_file" ] && grep -q "train/l2re" "$output_file"; then
    echo "Skipping ${pde}_b${beta}_s${seed}_nc${n_colloc} - Phase 1 results already exist"
    return
  fi
  
  # Check if we have Phase 2 results but missing Phase 1
  local phase2_file="${output_dir}/${pde}_b${beta}_s${seed}_nc${n_colloc}_phase2.out"
  if [ -f "$phase2_file" ] && grep -q "train/l2re" "$phase2_file" ]; then
    echo "Found Phase 2 results but missing Phase 1 for ${pde}_b${beta}_s${seed}_nc${n_colloc}"
  fi
  
  echo "Starting Phase 1 only: pde=$pde, seed=$seed, beta=$beta, n_colloc=$n_colloc on GPU $gpu"
  
  # Launch Phase 1 job
  WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \
    --seed "$seed" \
    --pde "$pde" \
    $pde_params \
    --opt "adam_lbfgs" \
    --opt_params switch_epochs 11000 adam_lr 1e-4 lbfgs_history_size 100 \
    --num_layers "$num_layers" \
    --num_neurons "$num_neurons" \
    --loss "mse" \
    --num_x "$num_x" \
    --num_t "$num_t" \
    --num_res "$num_res" \
    --epochs "$phase1_epochs" \
    --wandb_project "$wandb_phase1_project" \
    --device 0 \
    --save_model "$model_path" \
    > "$output_file" 2>&1 &
  
  # Store PID and increment GPU counter
  local pid=$!
  pids+=($pid)
  gpu_jobs[$gpu]=$((gpu_jobs[$gpu] + 1))
  
  # Create tracking file
  touch "/tmp/gpu_${gpu}_pid_${pid}"
  
  echo "Launched Phase 1 job: pde=$pde, seed=$seed, beta=$beta, n_colloc=$n_colloc on GPU $gpu (PID $pid)"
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
}

# Build a list of all configurations
configs=()
for pde in "${pdes[@]}"; do
  for seed in "${seeds[@]}"; do
    for beta in "${betas[@]}"; do
      for n_colloc in "${n_colloc_values[@]}"; do
        configs+=("$pde $seed $beta $n_colloc")
      done
    done
  done
done

# Initial cleanup
cleanup_jobs

# Count configurations
total_configs=${#configs[@]}
completed_configs=0
echo "Total configurations to check: $total_configs"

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
echo "Starting job allocation - one job per GPU..."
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
      launch_phase1_job "${config[0]}" "${config[1]}" "${config[2]}" "${config[3]}" "$gpu"
      completed_configs=$((completed_configs + 1))
      made_progress=true
    fi
  done
  
  # Wait if no progress made
  if [ "$made_progress" = false ]; then
    echo "Waiting for GPUs to free up... ($completed_configs/$total_configs complete)"
    sleep 13
  fi
done

# Wait for final jobs to complete
echo "All jobs allocated! Waiting for ${#pids[@]} jobs to finish..."
while [ ${#pids[@]} -gt 0 ]; do
  sleep 15
  cleanup_jobs
  echo "Still waiting for ${#pids[@]} jobs to finish..."
done

echo "All Phase 1 jobs completed successfully."