# Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models

## ALM Experiment

### Train Models

Run the following commands to start training for different PDEs:
```bash
nohup bash sh/alm/convection.sh > run_convection.out 2>&1 &
nohup bash sh/alm/reaction.sh > run_reaction.out 2>&1 &
nohup bash sh/alm/wave.sh > run_wave.out 2>&1 &
```

### Important Parameters
```bash
device_ids: CUDA device IDs available for use.
seednum: Number of random seeds (recommended: 3–5).
MAX_JOBS: Maximum number of concurrent tasks per GPU (recommended: 2).
```

### Plot Phase Diagrams
```bash
python visualize_phaseplot.py
```
