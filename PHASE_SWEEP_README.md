# Convection PINN Phase Plot Sweep

This document describes the batch experiment sweep for analyzing loss landscape properties of convection PINNs across optimizer, architecture, and PDE parameter configurations.

---

## Environment Setup

```bash
# Clone (if not already done) and install dependencies
pip install -r requirements.txt
```

---

## What was added

| File | Change |
|---|---|
| `src/train_utils.py` | Added SGD optimizer; made `log_freq` a `train()` parameter; added post-training computation of **k** (ZD dominant subspace dim) and **avg/min/full cross-component Hessian overlap** |
| `run_experiment.py` | Added `--log_freq` argument (default 20; set >epochs to skip mid-training Hessian) |
| `sh/pinn/convection_phase_sweep.sh` | New batch sweep script |
| `visualize_phaseplot_v2.py` | New phase-plot visualization script |

---

## Running the Sweep

### 1. numres sweep — beta × N_f (fixed width=50, depth=4)

```bash
bash sh/pinn/convection_phase_sweep.sh numres
```

- **X-axis**: β ∈ {10, 20, 30, 50, 70}
- **Y-axis**: N_f ∈ {100, 500, 1000, 2000, 5000, 10000}
- 3 seeds × 3 optimizers = **270 runs**

### 2. arch sweep — width × depth (fixed N_f=10000, β ∈ {10, 30, 50})

```bash
bash sh/pinn/convection_phase_sweep.sh arch
```

- **X-axis**: width ∈ {10, 50, 100, 200}
- **Y-axis**: depth ∈ {2, 4, 6, 8}
- 3 beta × 3 seeds × 3 optimizers = **432 runs**

### Optimizer settings

| Optimizer | Epochs | opt_params |
|---|---|---|
| SGD | 20000 | `lr=1e-3` |
| Adam | 20000 | `lr=1e-3` |
| L-BFGS | 100 | `lr=1.0, max_iter=100, history_size=100` |

Mid-training Hessian is **disabled** (`--log_freq 99999`) — only pre/post-training Hessian snapshots are computed.

### Parallelism
Up to **6 jobs run simultaneously** (`MAX_JOBS=6`). On a multi-GPU machine the script auto-selects the least-loaded GPU (<50% memory usage) per job.

---

## Output Structure

```
output/
├── sgd/
│   ├── system_convection/N_f_{Nf}/beta_{beta}/set_0/none/
│   │   ├── base_metrics.npy      # all scalar metrics (loss, test error, Hessian, k, overlap)
│   │   ├── model_before.pt       # checkpoint before training
│   │   ├── model_after.pt        # checkpoint after training
│   │   ├── density_data.npz      # Hessian spectral density (SLQ) for all 4 loss components
│   │   └── record.npy            # epoch-level loss/Hessian trace curve (if mid-logging enabled)
│   └── w{W}_d{D}/system_convection/...   (arch sweep)
├── adam/  (same structure)
└── lbfgs/ (same structure)
```

### `base_metrics.npy` keys

| Key | Description |
|---|---|
| `loss` | Training loss values (one per seed run) |
| `test/l2re` | Test L2 relative error |
| `hessian_top_eigenvalue` | Max Hessian eigenvalue after training |
| `hessian_trace` | Hessian trace after training |
| `k` | ZD dominant subspace dimension |
| `avg_cross_overlap` | Mean off-diagonal entry of the 4×4 cross-component overlap matrix |
| `min_cross_overlap` | Min off-diagonal entry |
| `cross_overlap_matrix` | Full 4×4 matrix — rows/cols = [total, res, bc, ic] |
| `before` | Dict of Hessian metrics before training (trace, max_eigenvalue per component) |
| `after` | Dict of Hessian metrics after training |
| `density_data.npz` | SLQ eigenvalues + weights for spectral density plotting |

---

## Visualizing Results

After all experiments complete:

```bash
# Both sweeps
python visualize_phaseplot_v2.py --mode all

# Single sweep
python visualize_phaseplot_v2.py --mode numres
python visualize_phaseplot_v2.py --mode arch

# Show numeric values in cells
python visualize_phaseplot_v2.py --mode all --show_values 1
```

### Output PDFs

```
output/phase_plot_v2/
├── numres/
│   ├── training_loss.pdf
│   ├── test_error.pdf
│   ├── max_hessian_eigenvalue.pdf
│   ├── k.pdf
│   └── avg_cross_overlap.pdf
└── arch/
    ├── beta10/  {same 5 PDFs}
    ├── beta30/  {same 5 PDFs}
    └── beta50/  {same 5 PDFs}
```

Each PDF is a **1×3 panel** (SGD | Adam | L-BFGS), with a shared colorbar.

---

## Hessian Spectrum Plots

The pre/post training Hessian spectral density is stored in `density_data.npz`. To plot the spectrum for a single run:

```python
import numpy as np
import matplotlib.pyplot as plt
from src.pick_k import generate_density

data = np.load('output/lbfgs/system_convection/N_f_10000/beta_30.0/set_0/none/density_data.npz')

# Total Hessian spectrum
eigs = data['eigen_total'].reshape(-1, 1) if data['eigen_total'].ndim == 1 else data['eigen_total']
ws   = data['weight_total'].reshape(-1, 1) if data['weight_total'].ndim == 1 else data['weight_total']
density, grid = generate_density(eigs.reshape(1, -1), ws.reshape(1, -1))

plt.semilogy(grid, density + 1e-20)
plt.xlabel('Eigenvalue')
plt.ylabel('Density')
plt.title('Hessian spectral density (total loss)')
plt.savefig('hessian_spectrum.pdf')
```

---

## Estimated Runtime

| Hardware | Per run | Total (702 runs, 6 parallel) |
|---|---|---|
| CPU | ~20–30 min | ~1.7–3.5 days |
| GPU (single) | ~4–6 min | ~8–12 hours |

The bottleneck is the post-training Hessian computation (density SLQ × 4 components + cross-overlap eigenvectors).
