#!/usr/bin/env python3
"""
check_bulk_outlier_v2.py
========================
Re-do bulk/outlier detection with the correct intent:
  "a few HUGE eigenvalues" vs "a long bulk of small ones"

Insight: doing GMM/MAD on log(λ) of top-200 produced k* ≈ 77 because the
bulk reference was at logλ ≈ -25 (heavy tail), so logλ ≈ -4 looked "far
from bulk".  But in LINEAR λ, λ=0.01 is squarely inside the bulk peak.

Better approaches:
  T1. fixed RELATIVE threshold:   λ ≥ λ_max × ε   (ε ∈ {1e-2, 1e-3})
  T2. fixed ABSOLUTE threshold:   λ ≥ 1           (linthresh of symlog)
  T3. SLQ density "valley":       find local min between bulk and outlier
                                   spikes in symlog density
  T4. Max log-gap restricted to top-50 only (avoid the rank-0 dominance,
       and avoid extending into the bulk)
  T5. Kneedle on rank vs LINEAR λ (top-200), in symlog y
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
warnings.filterwarnings('ignore')

torch.set_default_dtype(torch.float64)


# ── load model + cached eigenvalues ──────────────────────────────────────
RD = 'output/exp_d4_w50/convection_beta_30.0_nf1000_w50_d4_seed0_original'
with open(os.path.join(RD,'model_config.json')) as f: mc = json.load(f)
hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 4)))
DEV = 'cpu'
model = PINN(2, hd, 1, nl).to(DEV)
ckpt = sorted(glob.glob(os.path.join(RD,'model_e*.pt')))[-1]
sd = {k: v.double() for k, v in torch.load(ckpt, map_location=DEV).items()}
model.load_state_dict(sd); model.double().to(DEV).eval()
x_range,t_range,loss_func,_,_ = get_pde('convection',
                                          json.dumps({'beta':30.0}),'mse')
set_random_seed(0)
x,t,_ = get_data(x_range,t_range,257,101,random=True,
                  num_res_samples=1000,device=DEV)
x = tuple(xi.double() for xi in x); t = tuple(ti.double() for ti in t)
xr = x[0].detach().requires_grad_(True); tr = t[0].detach().requires_grad_(True)
xf = (xr,x[1],x[2],x[3]); tf = (tr,t[1],t[2],t[3])
h = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
P = sum(p.numel() for p in h.params)
eigs = np.load(os.path.join(RD, 'eigs_dense_f64.npy'))
pos  = eigs[eigs > 0]; lmax = pos[0]
print(f'Model: {nl}×{hd}, P={P}, λ_max={lmax:.3e}\n')


# ── methods ──────────────────────────────────────────────────────────────
methods = {}

# T1a:  relative threshold ε = 1e-2
eps = 1e-2
k = int((pos >= lmax * eps).sum())
methods['T1a  λ ≥ λ_max·1e-2'] = (k, lmax * eps)

# T1b:  relative threshold ε = 1e-3
eps = 1e-3
k = int((pos >= lmax * eps).sum())
methods['T1b  λ ≥ λ_max·1e-3'] = (k, lmax * eps)

# T2:  absolute threshold λ ≥ 1
methods['T2   λ ≥ 1 (symlog edge)'] = (int((pos >= 1).sum()), 1.0)

# T4:  max log-gap restricted to top-50 (excluding rank 0 jump)
TR = 50
log_top = np.log(pos[:TR])
gaps = log_top[:-1] - log_top[1:]
gaps[0] = 0   # disable rank-0→1 gap (it always wins)
k = int(np.argmax(gaps)) + 1
methods['T4   max log-gap (top-50, excl. rank 0)'] = (k, pos[k-1])

# T5:  Kneedle in symlog y space (rank vs λ, normalised on log+1 scale)
TR5 = 200
top = pos[:TR5]
y = np.log(top)
x_ = np.arange(TR5).astype(float)
xn = (x_ - x_.min()) / (x_.max() - x_.min())
yn = (y - y.min()) / (y.max() - y.min())
dist = (1 - xn) - yn
k = int(np.argmax(dist)) + 1
methods['T5   Kneedle (top-200, log y)'] = (k, pos[k-1])


# ── SLQ density: try to find the "valley" between bulk and outliers ────
print('Running pyhessian.density() ...', flush=True)
torch.manual_seed(0)
eigen_list, weight_list = h.density(num_iter=100, num_run=3)
slq_eigs_arr = np.array([np.array(e).real for e in eigen_list])
slq_w_arr    = np.array([np.array(w).real for w in weight_list])

def generate_density(ev, w, num_grid=int(1e5), sigma_squared=5e-5, margin=1e-3):
    ev = np.array(ev).real; w = np.array(w).real
    nr, ne = ev.shape
    lmax = np.mean(np.max(ev, 1)) + margin
    lmin = np.mean(np.min(ev, 1)) - margin
    g = np.linspace(lmin, lmax, num_grid)
    gl = (lmax - lmin) / (num_grid - 1)
    sig = sigma_squared * max(1, lmax - lmin)
    d = np.zeros((nr, num_grid))
    for i in range(nr):
        for j in range(num_grid):
            cv = np.exp(-(ev[i,:] - g[j])**2 / (2*sig)) / np.sqrt(2*np.pi*sig)
            d[i,j] = float(np.sum(cv * w[i,:]))
    d = d.mean(0); d /= d.sum() * gl
    return d, g

slq_density, slq_grid = generate_density(slq_eigs_arr, slq_w_arr,
                                          num_grid=int(1e5),
                                          sigma_squared=5e-5,
                                          margin=1e-3)

# T3: SLQ valley — for λ > 0, find smallest λ where density first drops
#      to below ε of bulk-peak max
peak = float(slq_density.max())
peak_idx = int(np.argmax(slq_density))
peak_lambda = float(slq_grid[peak_idx])
# walk RIGHT of peak; first index where density drops below 1% of peak
right = slq_density[peak_idx:]
right_grid = slq_grid[peak_idx:]
below = right < 0.01 * peak
if below.any():
    valley_lambda = float(right_grid[np.argmax(below)])
else:
    valley_lambda = float(right_grid[-1])
k = int((pos >= valley_lambda).sum())
methods[f'T3   SLQ density valley (1% of peak)'] = (k, valley_lambda)


# ── print ─────────────────────────────────────────────────────────────────
print('='*82)
print('Bulk/outlier boundary  (focus: "few HUGE λ vs many small λ")')
print('='*82)
print(f'{"method":<46s}{"k*":>6s}{"λ_(k*)":>14s}{"λ/λ_max":>14s}')
print('-'*82)
for name, (k, lam) in methods.items():
    print(f'{name:<46s}{k:>6d}{lam:>14.3e}{lam/lmax:>14.2e}')
print()
print(f'(For reference: previous "wrong" methods on log space gave k* = 50–79)')


# ── plot in standard spectral-density style ──────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
linthr = 1.0
y_cutoff = 1e-10
palette = {'T1a': 'red', 'T1b': 'darkorange', 'T2': 'green',
           'T3':  'blue', 'T4':  'purple',     'T5': 'navy'}

# panel 1: SLQ density
ax = axes[0]
ax.semilogy(slq_grid, slq_density + 1e-30, '-', color='steelblue', lw=1.4,
             label='SLQ density (n_iter=100, n_run=3)')
for name, (k, lam) in methods.items():
    short = name.split()[0]
    ax.axvline(lam, color=palette[short], lw=1.5, alpha=0.8,
                label=f'{name}  k*={k}')
ax.set_xscale('symlog', linthresh=linthr)
ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
xidx = np.argwhere(slq_density >= y_cutoff)[[0,-1]].flatten()
ax.set_xlim(left=float(slq_grid[xidx[0]])*1.1 if slq_grid[xidx[0]]<0
                  else float(slq_grid[xidx[0]])*0.9,
             right=float(slq_grid[xidx[1]])*1.1)
ax.set_ylim(bottom=y_cutoff)
ax.set_xlabel('Eigenvalue (symlog)')
ax.set_ylabel('Density')
ax.set_title('Hessian SLQ density + bulk/outlier cuts')
ax.legend(fontsize=7, loc='upper left')
ax.grid(alpha=0.3, which='both')

# panel 2: top-100 eigenvalues with cuts (symlog y)
ax = axes[1]
TR_plot = 100
ax.plot(np.arange(TR_plot), pos[:TR_plot], '-o', ms=3, color='black', lw=1)
for name, (k, lam) in methods.items():
    short = name.split()[0]
    if k <= TR_plot:
        ax.axvline(k, color=palette[short], lw=1.5, alpha=0.8,
                    label=f'{name}  k*={k}')
ax.set_yscale('symlog', linthresh=linthr)
ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
ax.set_xlabel('rank i')
ax.set_ylabel(r'$\lambda_i$  (symlog)')
ax.set_title(f'Top-{TR_plot} eigenvalues with cut lines')
ax.legend(fontsize=7, loc='upper right')
ax.grid(alpha=0.3, which='both')

plt.suptitle(f'Bulk/outlier separation v2 — 4×50 PINN, P={P}, λ_max={lmax:.2e}',
             y=1.02, fontsize=12)
plt.tight_layout()
out_png = 'output/exp_d4_w50/bulk_outlier_v2.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f'\n  → saved {out_png}')
