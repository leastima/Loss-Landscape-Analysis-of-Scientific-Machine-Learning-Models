#!/bin/bash
# exactly_paper_setup.sh

source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# ==========================================
# PAPER'S ORIGINAL PARAMETERS
# ==========================================
pde="convection"
seed=345
loss="mse"
n_neurons=200  # Using paper's 200 neurons (not 50)
n_layers=4
num_x=257
num_t=101
num_res=10000
beta=40

# Optimizer settings
opt="adam_lbfgs_nncg"
switch_epoch_lbfgs=11000
switch_epoch_nncg=12500
adam_lr=0.0001
precond_update_freq=20
nncg_rank=60  # Using paper's rank 60 (not 120)
total_epochs=14500

# Test different regularization values (like the paper)
nncg_mus=(0.00001 0.0001 0.001 0.01 0.1)

# ==========================================
# OUTPUT DIRECTORIES
# ==========================================
output_dir="/scratch/kenzhong/nncg_runs/paper_full_run"
model_dir="/scratch/kenzhong/nncg_runs/paper_models"
mkdir -p $output_dir
mkdir -p $model_dir

# ==========================================
# AVAILABLE GPUS
# ==========================================
available_gpus=(4 5 7)  # Only using GPU 4, 5, and 7
max_parallel_jobs=2  # Run two at a time

# ==========================================
# JOB MANAGEMENT
# ==========================================
pids=()
gpu_jobs=0

# Launch jobs one at a time
for nncg_mu in "${nncg_mus[@]}"
do
    # Only use the first GPU
    gpu=${available_gpus[0]}
    
    # Naming format like your existing scripts
    output_file="${output_dir}/${pde}_b${beta}_s${seed}_mu${nncg_mu}_full.out"
    model_path="${model_dir}/${pde}_b${beta}_s${seed}_mu${nncg_mu}_full.pt"
    
    echo "Starting full paper run: beta=$beta, seed=$seed, mu=$nncg_mu, neurons=$n_neurons on GPU $gpu"
    
    # Launch with FULL 3-PHASE training (Adam -> L-BFGS -> NNCG)
    WANDB_MODE=offline CUDA_VISIBLE_DEVICES=$gpu python run_experiment.py \
      --seed $seed \
      --pde $pde \
      --pde_params beta $beta \
      --opt $opt \
      --opt_params switch_epoch_lbfgs $switch_epoch_lbfgs switch_epoch_nncg $switch_epoch_nncg \
                   adam_lr $adam_lr lbfgs_history_size 100 \
                   precond_update_freq $precond_update_freq nncg_rank $nncg_rank nncg_mu $nncg_mu \
      --num_layers $n_layers \
      --num_neurons $n_neurons \
      --loss $loss \
      --num_x $num_x \
      --num_t $num_t \
      --num_res $num_res \
      --epochs $total_epochs \
      --save_model $model_path \
      --device 0 > "$output_file" 2>&1 &
    
    # Store PID
    pid=$!
    pids+=($pid)
    
    echo "Launched job with PID $pid - waiting for completion before starting next job"
    
    # Wait for this job to finish before starting the next
    wait $pid
    echo "Job with PID $pid completed!"
done

echo "All full-run paper experiments completed!"