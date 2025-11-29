#!/bin/bash

source /jumbo/yaoqingyang/kenzhong/pinn_cuda12_env/bin/activate
cd /jumbo/yaoqingyang/kenzhong/opt_for_pinns

# Accept pre/post suffix and model folder as args
PHASE=$1  # 'pre' or 'post'
MODEL_FOLDER=$2

# Hardcode for your 4 locations
betas=(10 40)
n_colloc_values=(16 8192)

# Other params same as original
pde="convection"
num_layers=4
loss="mse"
wandb_project="convection_nncg_experiment"
num_neurons=50
output_dir="/scratch/kenzhong/nncg_runs/two_stage_${PHASE}"  # Add phase suffix


# Function to run analysis for a beta/n_colloc pair (CPU only)
run_analysis() {
  local beta=$1
  local n_colloc=$2
  
  # Calculate point distribution (same as before)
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
  
  total_calculated=$(( num_res + num_x + 2*num_t ))
  if [ $total_calculated -ne $n_colloc ]; then
    adjustment=$(( n_colloc - total_calculated ))
    num_x=$(( num_x + adjustment ))
  fi
  
  grid_size=$(( (num_x-2)*(num_t-1) ))
  if [ $num_res -gt $grid_size ]; then
    num_res=$grid_size
    num_x=$(( n_colloc - num_res - 2*num_t ))
  fi
  
  echo "Point distribution for n_colloc=$n_colloc: Residual=$num_res, IC=$num_x, BC=2×$num_t"
  
  local cka_output="${output_dir}/cka_convection_b${beta}_nc${n_colloc}.out"
  local mc_output="${output_dir}/mc_convection_b${beta}_nc${n_colloc}.out"
  
  # if [ -f "$cka_output" ] && [ -f "$mc_output" ]; then
  #   echo "Skipping beta=${beta}, n_colloc=${n_colloc} - results exist"
  #   return
  # fi
  
  echo "Running CKA and MC for beta=$beta, n_colloc=$n_colloc (CPU)"
  
  # Run CKA (CPU, no CUDA_VISIBLE_DEVICES)
  WANDB_MODE=offline python cka.py \
    --pde convection \
    --pde_params beta $beta diffusion_coefficient 0.1 \
    --num_layers $num_layers \
    --num_neurons $num_neurons \
    --loss $loss \
    --num_x $num_x \
    --num_t $num_t \
    --num_res $num_res \
    --n_colloc $n_colloc \
    --wandb_project $wandb_project \
    --save_path $output_dir \
    > "$cka_output" 2>&1
  
  # Run MC
  WANDB_MODE=offline python mode_connectivity.py \
    --pde convection \
    --pde_params beta $beta diffusion_coefficient 0.1 \
    --num_layers $num_layers \
    --num_neurons $num_neurons \
    --loss $loss \
    --num_x $num_x \
    --num_t $num_t \
    --num_res $num_res \
    --n_colloc $n_colloc \
    --wandb_project $wandb_project \
    --save_path $output_dir \
    > "$mc_output" 2>&1
}
    # --device cpu \  # Explicitly set to cpu if needed
    # --device cpu \

# Loop over the hardcoded combos
for beta in "${betas[@]}"; do
  for n_colloc in "${n_colloc_values[@]}"; do
    run_analysis "$beta" "$n_colloc"
  done
done

echo "All ${PHASE}-switch analyses completed!"