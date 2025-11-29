#!/bin/bash
# filepath: /jumbo/yaoqingyang/kenzhong/opt_for_pinns/two_stage_nncg.sh

source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# Parameters
pde="convection"
beta=5
# num_res=128  # High number of collocation points
num_res=16384  # High number of collocation points
seed=56
num_layers=4
num_neurons=50
num_x=200
num_t=100

# Create output and model directories
output_dir="/scratch/kenzhong/nncg_runs/two_stage"
model_dir="/scratch/kenzhong/nncg_runs/models"
mkdir -p $output_dir
mkdir -p $model_dir

# Define model paths
model_stage1="${model_dir}/stage1_${pde}_b${beta}_s${seed}_r${num_res}.pt"

echo "Phase 1: Adam + L-BFGS training to get a good initialization point"
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=2 python run_experiment.py \
  --seed "$seed" \
  --pde "$pde" \
  --pde_params beta $beta diffusion_coefficient 0.1 \
  --opt "adam_lbfgs" \
  --opt_params switch_epochs 10000 adam_lr 1e-3 lbfgs_history_size 100 \
  --num_layers "$num_layers" \
  --num_neurons "$num_neurons" \
  --loss "mse" \
  --num_x "$num_x" \
  --num_t "$num_t" \
  --num_res "$num_res" \
  --epochs 12500 \
  --wandb_project "pinn_nncg_phase1" \
  --device 0 \
  --save_model "$model_stage1" \
  > "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}_phase1.out" 2>&1

echo "Phase 1 completed. Model saved to: $model_stage1"

# Check if model file exists
if [ ! -f "$model_stage1" ]; then
    echo "ERROR: Model file was not created at $model_stage1"
    echo "Phase 1 may have failed. Check the log at ${output_dir}/phase1_${pde}_b${beta}_s${seed}_r${num_res}.out"
    exit 1
fi

echo "Phase 2: Starting NNCG from pre-trained model"
WANDB_MODE=offline CUDA_VISIBLE_DEVICES=2 python run_experiment.py \
  --seed "$seed" \
  --pde "$pde" \
  --pde_params beta $beta diffusion_coefficient 0.1 \
  --opt "adam_lbfgs_nncg" \
  --opt_params switch_epochs 0 adam_lr 1e-3 lbfgs_history_size 100 switch_epoch_lbfgs 0 switch_epoch_nncg 0 precond_update_freq 20 nncg_rank 60 nncg_mu 0.001 \
  --num_layers "$num_layers" \
  --num_neurons "$num_neurons" \
  --loss "mse" \
  --num_x "$num_x" \
  --num_t "$num_t" \
  --num_res "$num_res" \
  --epochs 2000 \
  --wandb_project "pinn_nncg_phase2" \
  --device 0 \
  --load_model "$model_stage1" \
  > "${output_dir}/${pde}_b${beta}_s${seed}_r${num_res}_phase2.out" 2>&1

echo "Two-stage training completed"