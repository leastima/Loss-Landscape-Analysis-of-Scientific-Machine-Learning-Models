#!/bin/bash
# opt_for_pinns/parallel_nncg_paper.sh

source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# ==========================================
# CORE EXPERIMENTAL PARAMETERS
# ==========================================

# Original paper betas
betas=(1 10 20 30 40 70)
# betas=(10 40)  # Uncomment for focused testing

# Your n_colloc values
n_colloc_values=(10 16 128 1024 8192 16384)
# n_colloc_values=(16 8192)  # Uncomment for focused testing

# Original paper seeds
seeds=(123 234 345)
# seeds=(123)  # Uncomment for focused testing

# NNCG parameters (from convection_adam_lbfgs_nncg_best.sh)
nncg_mus=(0.00001 0.0001 0.001 0.01 0.1)
# nncg_mus=(0.0001 0.001 0.01 0.1)
# nncg_mus=(0.01) # Uncomment for focused testing
nncg_rank=60
precond_update_freq=20

# ==========================================
# OTHER PARAMETERS FROM ORIGINAL PAPER
# ==========================================
pde="convection"
num_layers=4
loss="mse"
opt="adam_lbfgs_nncg"  # Changed from adam_lbfgs to adam_lbfgs_nncg
switch_epoch_lbfgs=11000  # When to switch from Adam to L-BFGS
switch_epoch_nncg=12500   # When to switch from L-BFGS to NNCG
adam_lr=0.0001  # Using value from convection_adam_lbfgs_nncg_best.sh
lbfgs_history_size=100
epochs=14500  # Increased from 12500 to accommodate NNCG phase
wandb_project="convection_nncg_experiment"

num_neurons=50  # Our experiments setup
# num_neurons=200   # Original paper's value

# ==========================================
# SPECIFY WHICH GPUS TO USE HERE
# ==========================================
# available_gpus=(0 1 2 3 4 5 6 7)  # Using all available GPUs
available_gpus=(3 5)  # Using specific GPUs

# ==========================================
# OUTPUT DIRECTORIES
# ==========================================
output_dir="/scratch/kenzhong/nncg_runs/two_stage"
model_dir="/scratch/kenzhong/nncg_runs/models"
mkdir -p $output_dir
mkdir -p $model_dir

# ==========================================
# JOB MANAGEMENT
# ==========================================
pids=()

# GPU tracking array
declare -A gpu_jobs
for gpu in "${available_gpus[@]}"; do
  gpu_jobs[$gpu]=0
done

# Function to check if GPU is free (from your script)
is_gpu_free() {
  local gpu=$1
  
  if [ "${gpu_jobs[$gpu]}" -ge 2 ]; then
    return 1  # GPU already has 2 jobs
  fi
  
  local gpu_line=$(gpustat | grep "^\[$gpu\]")
  
  if [ "${gpu_jobs[$gpu]}" -eq 1 ]; then
    local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
    local your_username="f007zmd"
    
    if echo "$usernames" | grep -v "$your_username" > /dev/null; then
      return 1  # Someone else is using this GPU
    else
      return 0  # Our user already has 1 job, can add a second
    fi
  fi
  
  if echo "$gpu_line" | grep -q "0 / [0-9]* MB |$"; then
    return 0  # GPU is completely free
  fi
  
  local usernames=$(echo "$gpu_line" | grep -o "[a-zA-Z0-9]*([0-9]*M)" | sed 's/(.*//')
  local your_username="f007zmd"
  
  if [ -z "$usernames" ] || ! echo "$usernames" | grep -v "$your_username" > /dev/null; then
    return 0  # GPU has no users or only our user
  fi
  
  return 1  # Other users are on this GPU
}

# Function to launch a job on a GPU
launch_job() {
  local beta=$1
  local n_colloc=$2
  local seed=$3
  local nncg_mu=$4
  local gpu=$5
  
  # Calculate point distribution based on n_colloc
  if [ $n_colloc -le 2 ]; then
    num_t=2
    num_x=3
    num_res=$(( n_colloc - num_x - 2*num_t ))
    if [ $num_res -lt 1 ]; then
      num_res=1
      num_x=$(( n_colloc - num_res - 2*num_t ))
    fi
    echo "Warning: n_colloc=$n_colloc is too small"
  else
    sqrt_val=$(echo "scale=4; sqrt(($n_colloc - 2) / 2)" | bc -l)
    num_t=$(echo "scale=0; $sqrt_val + 0.99" | bc)
    num_t=${num_t%%.*}
    
    if [ $num_t -lt 2 ]; then
      num_t=2
    fi
    
    num_x=$(( 2 * num_t ))
    num_res=$(( n_colloc - num_x - 2*num_t ))
    grid_size=$(( (num_x-2)*(num_t-1) ))
    
    if [ $num_res -gt $grid_size ]; then
      echo "Adjusting points: num_res=$num_res exceeds grid_size=$grid_size"
      num_res=$grid_size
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
    num_res=$grid_size
    num_x=$(( n_colloc - num_res - 2*num_t ))
  fi
  
  echo "Point distribution for n_colloc=$n_colloc: Residual=$num_res, IC=$num_x, BC=2×$num_t"
  
  # Define model path and output file - include NNCG mu parameter
  local model_path="${model_dir}/convection_b${beta}_s${seed}_nc${n_colloc}_mu${nncg_mu}.pt"
  local output_file="${output_dir}/convection_b${beta}_s${seed}_nc${n_colloc}_mu${nncg_mu}.out"
  
  # Skip if results exist (optional)
  if [ -f "$output_file" ] && grep -q "Epoch.*14499/14500" "$output_file"; then
    echo "Skipping beta=${beta}, seed=${seed}, n_colloc=${n_colloc}, mu=${nncg_mu} - results already exist"
    return
  fi
  
  echo "Starting job: beta=$beta, seed=$seed, n_colloc=$n_colloc, nncg_mu=$nncg_mu on GPU $gpu"
  
  # Launch job with NNCG parameters
  WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \
    --seed "$seed" \
    --pde "convection" \
    --pde_params beta $beta diffusion_coefficient 0.1 \
    --opt "$opt" \
    --opt_params switch_epoch_lbfgs $switch_epoch_lbfgs \
                 switch_epoch_nncg $switch_epoch_nncg \
                 adam_lr $adam_lr \
                 lbfgs_history_size $lbfgs_history_size \
                 precond_update_freq $precond_update_freq \
                 nncg_rank $nncg_rank \
                 nncg_mu $nncg_mu \
    --num_layers "$num_layers" \
    --num_neurons "$num_neurons" \
    --loss "$loss" \
    --num_x "$num_x" \
    --num_t "$num_t" \
    --num_res "$num_res" \
    --epochs "$epochs" \
    --wandb_project "$wandb_project" \
    --device 0 \
    --save_model "$model_path" \
    >| "$output_file" 2>&1 &
    # --pde_params beta $beta \
  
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

# Build a list of all configurations - now including NNCG mu values
configs=()
for beta in "${betas[@]}"; do
  for n_colloc in "${n_colloc_values[@]}"; do
    for seed in "${seeds[@]}"; do
      for mu in "${nncg_mus[@]}"; do
        configs+=("$beta $n_colloc $seed $mu")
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
echo "Starting job allocation..."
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
      launch_job "${config[0]}" "${config[1]}" "${config[2]}" "${config[3]}" "$gpu"
      completed_configs=$((completed_configs + 1))
      made_progress=true
    fi
  done
  
  # Wait if no progress made
  if [ "$made_progress" = false ]; then
    echo "Waiting for GPUs to free up... ($completed_configs/$total_configs complete)"
    sleep 15
  fi
done

# Wait for final jobs to complete
echo "All jobs allocated! Waiting for ${#pids[@]} jobs to finish..."
while [ ${#pids[@]} -gt 0 ]; do
  sleep 30
  cleanup_jobs
  echo "Still waiting for ${#pids[@]} jobs to finish..."
done

echo "All jobs completed successfully!"

echo "Cleaning up interim saves..."
find $model_dir -name '*_interim.pt' -delete
# Do NOT delete *_failed_at_epoch*.pt - keep them for failed runs
echo "Cleanup complete - interim files removed, failure saves preserved."

# echo "Running CKA and Mode Connectivity analysis..."
# for beta in "${betas[@]}"; do
#   for n_colloc in "${n_colloc_values[@]}"; do
#     # Calculate point distribution based on n_colloc
#     if [ $n_colloc -le 2 ]; then
#       num_t=2
#       num_x=3
#       num_res=$(( n_colloc - num_x - 2*num_t ))
#       if [ $num_res -lt 1 ]; then
#         num_res=1
#         num_x=$(( n_colloc - num_res - 2*num_t ))
#       fi
#     else
#       sqrt_val=$(echo "scale=4; sqrt(($n_colloc - 2) / 2)" | bc -l)
#       num_t=$(echo "scale=0; $sqrt_val + 0.99" | bc)
#       num_t=${num_t%%.*}
      
#       if [ $num_t -lt 2 ]; then
#         num_t=2
#       fi
      
#       num_x=$(( 2 * num_t ))
#       num_res=$(( n_colloc - num_x - 2*num_t ))
#       grid_size=$(( (num_x-2)*(num_t-1) ))
      
#       if [ $num_res -gt $grid_size ]; then
#         num_res=$grid_size
#         excess=$(( n_colloc - num_res - num_x - 2*num_t ))
#         num_x=$(( num_x + excess ))
#       fi
#     fi
    
#     # Final verification
#     total_calculated=$(( num_res + num_x + 2*num_t ))
#     if [ $total_calculated -ne $n_colloc ]; then
#       adjustment=$(( n_colloc - total_calculated ))
#       num_x=$(( num_x + adjustment ))
#     fi
    
#     grid_size=$(( (num_x-2)*(num_t-1) ))
#     if [ $num_res -gt $grid_size ]; then
#       num_res=$grid_size
#       num_x=$(( n_colloc - num_res - 2*num_t ))
#     fi
    
#     # Run analysis
#     python cka.py --pde convection --pde_params beta $beta --num_layers $num_layers --num_neurons $num_neurons --loss $loss --num_x $num_x --num_t $num_t --num_res $num_res --wandb_project $wandb_project --device 0 --save_path $output_dir
#     python mode_connectivity.py --pde convection --pde_params beta $beta --num_layers $num_layers --num_neurons $num_neurons --loss $loss --num_x $num_x --num_t $num_t --num_res $num_res --wandb_project $wandb_project --device 0 --save_path $output_dir
#   done
# done