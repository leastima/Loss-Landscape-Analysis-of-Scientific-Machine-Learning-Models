# Loss Landscape Analysis of Scientific Machine Learning Models

This repository contains code for analyzing the loss landscape of Physics-Informed Neural Networks (PINNs) and comparing different optimization strategies, with a focus on the MultiAdam optimizer.

## Overview

This project integrates three main components:
1. **Original PINN implementation** - For analyzing loss landscapes and comparing various optimizers
2. **MultiAdam benchmark** - MultiAdam optimizer designed for multi-objective PDE problems
3. **RoPINN** - Region optimization for Physics-Informed Neural Networks

## Repository Layout

- Root: main entrypoints and project documentation
- `src/`, `config/`, `sh/`: core training and experiment code
- `scripts/analysis/`: one-off parsing, extraction, plotting, and comparison utilities
- `scripts/checks/`: validation and debugging helpers
- `data/`, `fig2/`: local data stores used by this project
- `artifacts/`: generated outputs, merged JSONs, reports, and logs

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- PyTorch 1.10+

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## PINN Experiment

### Train Models

Run the command to test the environment for PINN and ALM:
```bash
python run_experiment.py --save_path output --pde reaction --pde_params '{"rho":1}' --new_data --save_model --initial_seed 1 --hc none --L 1 --alm_L 100 --alm_beta 1.1 --alm_iter 100 --alm_weight_decay 0 --device 4 --num_res 250
```

Run the following commands to start training for different PDEs:
```bash
nohup bash sh/pinn/convection.sh > run_convection_pinn.out 2>&1 &
nohup bash sh/pinn/reaction.sh > run_reaction_pinn.out 2>&1 &
nohup bash sh/pinn/wave.sh > run_wave_pinn.out 2>&1 &
```

Important Parameters
```bash
device_ids: CUDA device IDs available for use.
seednum: Number of random seeds (recommended: 3–5).
MAX_JOBS: Maximum number of concurrent tasks (recommended: 2).
```

### Plot Phase Diagrams
```bash
python visualize_phaseplot.py --hc none 
```

Important Parameters
```bash
pde_configs: x and y values
show_values: show value or not
```

## ALM Experiment

### Train Models

Run the following commands to start training for different PDEs:
```bash
nohup bash sh/alm/convection.sh > run_convection_alm.out 2>&1 &
nohup bash sh/alm/reaction.sh > run_reaction_alm.out 2>&1 &
nohup bash sh/alm/wave.sh > run_wave_alm.out 2>&1 &
```

Important Parameters
```bash
device_ids: CUDA device IDs available for use.
seednum: Number of random seeds (recommended: 5-10).
MAX_JOBS: Maximum number of concurrent tasks (recommended: 2).
```

### Plot Phase Diagrams
```bash
python visualize_phaseplot.py --hc alm 
```

Important Parameters
```bash
pde_configs: x and y values
show_values: show value or not
```

## RoPINN Experiment

### Overview

RoPINN (Region-Optimized Physics-Informed Neural Networks) implements adaptive region optimization for PINNs to improve training efficiency and accuracy across different problem scales and complexities.

### Running Region Optimization Experiments

#### Single Experiment

Run a single region optimization experiment:

```bash
cd RoPINN

python convection_region_optimization.py \
    --model PINN \
    --device cuda:0 \
    --beta 5 \
    --n_colloc 1000 \
    --seed 123 \
    --initial_region 1e-5 \
    --sample_num 1 \
    --past_iterations 5
```

#### Parallel Sweep

Run a comprehensive parameter sweep across multiple GPUs:

```bash
cd RoPINN

# Edit parallel_sweep.sh to configure:
# - AVAILABLE_GPUS: List of GPU IDs to use
# - MAX_JOBS_PER_GPU: Maximum concurrent jobs per GPU (default: 2)
# - Parameter grids: betas, n_collocs, models, seeds

bash parallel_sweep.sh
```

Important Configuration in `parallel_sweep.sh`:
```bash
# Specify GPUs to use
AVAILABLE_GPUS=(0 1)

# Maximum jobs per GPU
MAX_JOBS_PER_GPU=2

# Parameter sweep grids
betas=(5 6 7 8 9 10 15 20 25 30 50 70 100 150)
n_collocs=(10 50 100 150 200 250 500 1000 2000 5000 10000 15000 20000 25000)
models=("PINN")  # Can add "KAN", "QRes"
seeds=(123)      # Random seeds for statistical robustness
initial_regions=(1e-5)
sample_nums=(1)
```

### Visualizing Results

After running the sweep, visualize the results with heatmaps:

```bash
cd RoPINN

python plot_sweep_seeds.py
```

This generates:
- `results/PINN_grid_study_training_loss.pdf` - Heatmap of training loss across β and collocation points
- `results/PINN_grid_study_test_error.pdf` - Heatmap of relative L2 error across parameters

### Key Parameters

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model type (PINN, KAN, QRes) | PINN |
| `--device` | GPU device | cuda:0 |
| `--beta` | Convection coefficient | 5 |
| `--n_colloc` | Number of collocation points | 1000 |
| `--seed` | Random seed | 123 |
| `--initial_region` | Initial region size | 1e-5 |
| `--sample_num` | Number of samples | 1 |
| `--past_iterations` | Past iterations to track | 5 |

### Output Structure

```
RoPINN/
├── scratch/
│   └── ropinn_runs/
│       ├── PINN_b5_n1000_s123_ir1e-5_sn1.out
│       ├── PINN_b10_n5000_s123_ir1e-5_sn1.out
│       └── ...
├── results/
│   ├── PINN_grid_study_training_loss.pdf
│   └── PINN_grid_study_test_error.pdf
```

### Monitoring Progress

```bash
# Check running experiments
ps aux | grep convection_region_optimization

# Monitor GPU usage
watch -n 2 gpustat

# View specific experiment log
tail -f RoPINN/scratch/ropinn_runs/PINN_b5_n1000_s123_ir1e-5_sn1.out

# Count completed experiments
ls -1 RoPINN/scratch/ropinn_runs/*.out | wc -l
```

### Features

1. **Automatic GPU Management**: The parallel sweep script intelligently manages GPU resources, distributing jobs across available GPUs
2. **Robust Execution**: Includes retry logic and job tracking to ensure all configurations complete
3. **Relative Paths**: All paths are relative to the script directory for easy distribution
4. **Statistical Analysis**: Supports multiple seeds for robust statistical analysis
5. **Comprehensive Visualization**: Automated heatmap generation for training loss and test error


## Running Experiments

### Single Experiment

Run a single experiment with specified parameters:

```bash
# Run MultiAdam optimizer
python run_experiment.py \
    --opt multiadam \
    --pde convection \
    --pde_params '{"beta":2.0}' \
    --num_res 10000 \
    --num_layers 4 \
    --num_neurons 50 \
    --epochs 20000 \
    --seed 1234 \
    --device 0 \
    --save_model \
    --save_path ./results

# Run other optimizers (LBFGS, Adam, etc.)
python run_experiment.py \
    --opt lbfgs \
    --pde convection \
    --pde_params '{"beta":2.0}' \
    --num_res 10000 \
    --epochs 20000 \
    --seed 1234 \
    --device 0
```

### Using MultiAdam Benchmark Directly

For more control over MultiAdam experiments:

```bash
cd multiadam

python benchmark.py \
    --method multiadam \
    --name my_experiment \
    --beta 2.0 \
    --n_colloc 10000 \
    --hidden-layers "50*4" \
    --lr 1e-3 \
    --iter 20000 \
    --data-seed 42 \
    --model-seed 1234 \
    --device 0 \
    --model-save-dir ./saved_models
```

## Parallel Sweep Experiments

### Overview

The parallel sweep functionality allows you to run multiple experiments across different hyperparameters simultaneously, automatically managing GPU resources.

### Configuration

Edit `multiadam/parallel_sweep.sh` to configure your sweep:

```bash
# Specify which GPUs to use
GPUS=(0 1 2 3)  # Use GPUs 0, 1, 2, 3

# Define parameter grid
betas=(2 5 7 15 30 70)                      # PDE coefficients
n_collocs=(2 16 128 1024 8192 16384)        # Number of collocation points
model_seeds=(123 456 789)                    # Different model initializations
data_seed=42                                 # Fixed data seed (same training data)
methods=("multiadam")                        # Optimizer(s) to test
hidden_layers="50*4"                         # Network architecture

# Output directories
MODEL_SAVE_DIR="/path/to/save/models"
OUTPUT_LOG_DIR="/path/to/save/logs"
```

### Running Parallel Sweep

```bash
cd multiadam
bash parallel_sweep.sh
```

### Features

The parallel sweep script provides:

1. **Automatic GPU Management**
   - Detects available GPUs from your specified list
   - Allocates up to 2 jobs per GPU
   - Tracks running processes and frees GPUs when jobs complete

2. **Organized Outputs**
   - Models saved to: `$MODEL_SAVE_DIR/{method}_b{beta}_n{n_colloc}_s{seed}/`
   - Logs saved to: `$OUTPUT_LOG_DIR/{method}_b{beta}_n{n_colloc}_s{seed}.out`

3. **Reproducibility**
   - Fixed `data_seed` ensures all models train on identical data
   - Different `model_seeds` enable CKA analysis across initializations

4. **Robust Execution**
   - Cleanup of orphaned tracking files
   - Process verification and monitoring
   - Graceful handling of GPU resource conflicts

### Example: Comprehensive Hyperparameter Sweep

```bash
# In parallel_sweep.sh, configure:
GPUS=(0 1 2 3 4 5 6 7)  # Use all 8 GPUs
betas=(2 5 7 15 30 70)
n_collocs=(2 16 128 1024 8192 16384)
model_seeds=(123 456 789 101112 131415)  # 5 seeds for robust statistics
methods=("multiadam" "lbfgs")

# This creates: 6 betas × 6 n_collocs × 5 seeds × 2 methods = 360 experiments
# With 8 GPUs running 2 jobs each, completes in ~1-2 hours
```

### Monitoring Progress

```bash
# Check running jobs
watch -n 5 'ps aux | grep benchmark.py | grep -v grep'

# Monitor GPU usage
watch -n 2 gpustat

# Check log files
tail -f /path/to/logs/multiadam_b2_n1024_s123.out

# Count completed experiments
ls -1 /path/to/models/ | wc -l
```

## Experiment Parameters

### PDE Types

- `convection` - Convection equation (parameter: `beta`)
- `reaction` - Reaction equation (parameter: `alpha`)
- `diffusion` - Diffusion equation (parameter: `tau`)
- `reaction_diffusion` - Reaction-diffusion system (parameters: `alpha`, `tau`)

### Optimizers

- `multiadam` - Multi-task Adam optimizer (uses benchmark implementation)
- `lbfgs` - L-BFGS optimizer
- `adam` - Standard Adam optimizer
- `sgd` - Stochastic gradient descent
- Other optimizers use the original training pipeline

### Key Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--pde` | PDE type | `convection` |
| `--pde_params` | PDE coefficients (e.g., `beta 2.0`) | - |
| `--opt` | Optimizer name | `lbfgs` |
| `--num_res` | Number of collocation points | 10000 |
| `--num_layers` | Network depth | 4 |
| `--num_neurons` | Neurons per layer | 50 |
| `--epochs` | Training iterations | 1000 |
| `--seed` | Random seed | 1234 |
| `--device` | GPU device ID | 0 |
| `--save_model` | Save trained model | False |
| `--save_path` | Directory for results | - |

## Output Structure

```
results/
├── system_convection/
│   ├── N_f_10000/
│   │   ├── beta_2.0/
│   │   │   ├── set_0/
│   │   │   │   ├── none/
│   │   │   │   │   └── seed_1234/
│   │   │   │   │       ├── model.pt
│   │   │   │   │       ├── losses.csv
│   │   │   │   │       └── predictions.npy
```

## Advanced Usage

### Reproducibility with Seeds

```bash
# Fixed data seed, varying model seeds (for CKA analysis)
for seed in 123 456 789; do
    python run_experiment.py \
        --opt multiadam \
        --pde convection \
        --pde_params beta 2.0 \
        --seed $seed \
        --set_idx 42  # Fixed data seed
done
```

### Custom Save Directory

```bash
# In benchmark.py
python benchmark.py \
    --method multiadam \
    --model-save-dir /custom/path/models \
    --data-seed 42 \
    --model-seed 123
```

### Comparing Optimizers

```bash
# Run the same problem with different optimizers
for opt in multiadam lbfgs adam; do
    python run_experiment.py \
        --opt $opt \
        --pde convection \
        --pde_params beta 5.0 \
        --num_res 10000 \
        --epochs 20000 \
        --save_model \
        --save_path ./comparison_results
done
```

## Troubleshooting

### GPU Memory Issues
```bash
# Reduce batch size by decreasing collocation points
python run_experiment.py --num_res 1000  # Instead of 10000

# Or use smaller network
python run_experiment.py --num_layers 3 --num_neurons 32
```

### Parallel Sweep Not Starting
```bash
# Check GPU availability
gpustat

# Verify GPUs are in allowed list
# Edit GPUS=(0 1 2 3) in parallel_sweep.sh

# Clean up orphaned tracking files manually
rm /tmp/gpu_*_pid_*
```

### Import Errors
```bash
# Ensure multiadam is in Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)/multiadam"

# Or use relative import in run_experiment.py
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{your_paper,
  title={Loss Landscape Analysis of Scientific Machine Learning Models},
  author={Your Name},
  journal={Journal Name},
  year={2024}
}
```

## License

[Your License Here]

## Contact

For questions or issues, please open an issue on GitHub or contact [your email].
