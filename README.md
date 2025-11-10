# Loss Landscape Analysis of Scientific Machine Learning Models

## PINN Experiment

### Train Models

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
seednum: Number of random seeds (recommended: 3–5).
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