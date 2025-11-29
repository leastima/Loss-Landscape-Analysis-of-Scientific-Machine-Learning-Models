#!/bin/bash
# filepath: /jumbo/yaoqingyang/kenzhong/opt_for_pinns/parallel_two_stage_nncg.sh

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
    else
      echo "Found tracking file for running process: $tracking_file (PID $pid)"
    fi
  fi
done

# Parameters for the sweep
pdes=("convection")  # Focus on convection equation for beta parameter
seeds=(56)  # Multiple seeds for statistical robustness
# seeds=(23 56 79)  # Multiple seeds for statistical robustness
betas=(15 30 70)  # Beta values to test
# betas=(2 5 7 15 30 70)  # Beta values to test
# num_res_values=(8 16 128 1024 8192 16384)  # Collocation points
num_res_values=(8 16)  # Collocation points
num_layers=4
num_neurons=50
phase1_epochs=25000
phase2_epochs=10000
wandb_phase1_project="pinn_nncg_phase1"
wandb_phase2_project="pinn_nncg_phase2"

# ==========================================
# SPECIFY WHICH GPUS TO USE HERE
available_gpus=(2 4 6 7)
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

# Function to check if GPU is free (same as in parallel_sweep.sh)
# is_gpu_free() {
#   local gpu=$1
  
#   # For single task allocation, only use completely free GPUs
#   if [ "${gpu_jobs[$gpu]}" -ge 1 ]; then
#     return 1
#   fi
  
#   # Get GPU line from gpustat
#   local gpu_line=$(gpustat | grep "^\[$gpu\]")
  
#   # Check if GPU is completely empty
#   if echo "$gpu_line" | grep -q "0 / [0-9]* MB |$"; then
#     return 0  # GPU is free
#   fi
  
#   # Extract usernames from gpustat output
#   local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
  
#   # Your username
#   local your_username="f007zmd"
  
#   # Check if there are other users
#   local other_users=$(echo "$usernames" | grep -v "$your_username")
  
#   # If no users at all
#   if [ -z "$usernames" ]; then
#     return 0  # GPU has some memory usage but no users
#   fi
  
#   # If only our user is on this GPU with no processes
#   local our_count=$(echo "$usernames" | grep -c "$your_username")
#   if [ -z "$other_users" ] && [ "$our_count" -eq 0 ]; then
#     return 0
#   fi
  
#   return 1
# }
is_gpu_free() { # This function allows up to 2 jobs per GPU, checking if the GPU is free
  local gpu=$1
  
  # Allow up to 2 jobs per GPU
  if [ "${gpu_jobs[$gpu]}" -ge 2 ]; then
    return 1  # GPU already has 2 jobs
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

# Function to launch a two-stage job on a GPU
launch_two_stage_job() {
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
  
  # Define model path
  local model_path="${model_dir}/stage1_${pde}_b${beta}_s${seed}_r${num_res}.pt"
  
  echo "Starting two-stage training: pde=$pde, seed=$seed, beta=$beta, num_res=$num_res on GPU $gpu"
  
  # Create script for this job and execute it
  local job_script="${output_dir}/job_${pde}_b${beta}_s${seed}_r${num_res}.sh"
  
  cat > "$job_script" << EOL
#!/bin/bash
# Generate a script for this specific job to ensure proper sequential execution

cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

echo "Phase 1: Adam + L-BFGS training to get a good initialization point"
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \\
  --seed "$seed" \\
  --pde "$pde" \\
  $pde_params \\
  --opt "adam_lbfgs" \\
  --opt_params switch_epochs 10000 adam_lr 1e-3 lbfgs_history_size 100 \\
  --num_layers "$num_layers" \\
  --num_neurons "$num_neurons" \\
  --loss "mse" \\
  --num_x "$num_x" \\
  --num_t "$num_t" \\
  --num_res "$num_res" \\
  --epochs "$phase1_epochs" \\
  --wandb_project "$wandb_phase1_project" \\
  --device 0 \\
  --save_model "$model_path" \\
  > "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}_phase1.out" 2>&1

# Check if model exists before continuing to phase 2
if [ ! -f "$model_path" ]; then
  echo "ERROR: Phase 1 did not create model file at $model_path" \\
    >> "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}_error.log"
  exit 1
fi

echo "Phase 2: Starting NNCG from pre-trained model"
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \\
  --seed "$seed" \\
  --pde "$pde" \\
  $pde_params \\
  --opt "adam_lbfgs_nncg" \\
  --opt_params switch_epochs 0 adam_lr 1e-3 lbfgs_history_size 100 switch_epoch_lbfgs 0 switch_epoch_nncg 0 precond_update_freq 200 nncg_rank 30 nncg_mu 1 \\
  --num_layers "$num_layers" \\
  --num_neurons "$num_neurons" \\
  --loss "mse" \\
  --num_x "$num_x" \\
  --num_t "$num_t" \\
  --num_res "$num_res" \\
  --epochs "$phase2_epochs" \\
  --wandb_project "$wandb_phase2_project" \\
  --device 0 \\
  --load_model "$model_path" \\
  > "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}_phase2.out" 2>&1
q q q q
# Signal completion
touch "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}_completed"
rm -f /tmp/gpu_${gpu}_pid_\$\$
EOL

  # Make script executable
  chmod +x "$job_script"
  
  # Launch job script in background
  "$job_script" &
  
  # Store PID and increment GPU counter
  local pid=$!
  pids+=($pid)
  gpu_jobs[$gpu]=$((gpu_jobs[$gpu] + 1))
  
  # Create tracking file
  touch "/tmp/gpu_${gpu}_pid_${pid}"
  
  echo "Launched two-stage job: pde=$pde, seed=$seed, beta=$beta, num_res=$num_res on GPU $gpu (PID $pid)"
  echo "GPU $gpu now has ${gpu_jobs[$gpu]} jobs"
}

# Function to clean up and update job tracking (same as in parallel_sweep.sh)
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
  
  # Verify GPU counts against actual running processes
  verify_gpu_counts
}

# Function to verify and correct GPU counts (same as in parallel_sweep.sh)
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
      launch_two_stage_job "${config[0]}" "${config[1]}" "${config[2]}" "${config[3]}" "$gpu"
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