#!/usr/bin/env python3
"""
check_bulk_outlier_v3.py
========================
DATA-DRIVEN bulk/outlier separation only — no λ_max·ε style thresholds.

Methods (each is parameter-free or only depends on the spectrum itself):

  M1  Max log-gap excluding rank 0 → 1
        Find  argmax_i  log(λ_i / λ_{i+1})  for i ≥ 1.
        Data picks the boundary; rank-0 gap is excluded because λ₀
        is always anomalously large in PINN.

  M2  Max log-gap excluding top few (top-50, exclude i = 0..1)
        Same as M1 but skip first 2 to avoid the dominant 0→1 / 1→2 gaps.

  M3  Two-segment piecewise linear fit of  log(λ_i) vs i
        Fit  log(λ_i) ≈ a₁ + b₁ i  for i < k*
              log(λ_i) ≈ a₂ + b₂ i  for i ≥ k*
        Pick k* minimising SSR.  This finds the natural inflection.

  M4  SLQ density local minimum right of bulk peak
        Compute SLQ density on linear λ.  Find  λ* = first local minimum
        after the bulk peak.  k* = #(λ_i ≥ λ*).

  M5  Kneedle on rank vs log(λ) (no normalisation tricks)
        Convex-hull distance method.

Output: a single comparison plot + table.
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
from scipy.signal import argrelextrema
warnings.filterwarnings('ignore')

torch.set_default_dtype(torch.float64)


# ── load model + cached eigenvalues ─────────────────────────────────────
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


# ── show top-15 log-gaps for transparency ─────────────────────────────────
print('Top-15 log-gaps in the spectrum:')
print(f'{"rank i→i+1":>12s}{"λ_i":>14s}{"λ_{i+1}":>14s}{"log gap":>14s}')
print('-'*54)
log_lam = np.log(pos)
gaps = log_lam[:-1] - log_lam[1:]
order = np.argsort(gaps[:50])[::-1][:15]
for i in order:
    print(f'  {i}→{i+1:<7d}{pos[i]:>14.4e}{pos[i+1]:>14.4e}{gaps[i]:>14.3f}')


# ── method M1: max log-gap excluding the rank-0 jump ─────────────────────
g = gaps[:200].copy(); g[0] = 0
k_M1 = int(np.argmax(g)) + 1


# ── method M2: max log-gap excluding top-2 jumps ─────────────────────────
g = gaps[:200].copy(); g[0] = 0; g[1] = 0
k_M2 = int(np.argmax(g)) + 1


# ── method M3: two-segment piecewise linear fit of log(λ) vs rank ────────
TR_fit = 200
y_fit = log_lam[:TR_fit]
xs    = np.arange(TR_fit, dtype=np.float64)
def ssr_two_seg(k):
    # fit y = a1 + b1*x  for i < k  AND  y = a2 + b2*x for i ≥ k
    if k < 3 or k > TR_fit - 3: return np.inf
    p1 = np.polyfit(xs[:k], y_fit[:k], 1)
    p2 = np.polyfit(xs[k:], y_fit[k:], 1)
    r1 = y_fit[:k] - np.polyval(p1, xs[:k])
    r2 = y_fit[k:] - np.polyval(p2, xs[k:])
    return float(np.sum(r1*r1) + np.sum(r2*r2))

ssr_curve = np.array([ssr_two_seg(k) for k in range(TR_fit)])
k_M3 = int(np.argmin(ssr_curve))


# ── method M4: SLQ density local minimum right of bulk peak ─────────────
print('\nRunning pyhessian.density() ...', flush=True)
torch.manual_seed(0)
eigen_list, weight_list = h.density(num_iter=100, num_run=3)
slq_eigs_arr = np.array([np.array(e).real for e in eigen_list])
slq_w_arr    = np.array([np.array(w).real for w in weight_list])

def generate_density(ev, w, num_grid=int(1e5), sigma_squared=5e-5, margin=1e-3):
    ev = np.array(ev).real; w = np.array(w).real
    nr, ne = ev.shape
    lmax_s = np.mean(np.max(ev, 1)) + margin
    lmin_s = np.mean(np.min(ev, 1)) - margin
    g = np.linspace(lmin_s, lmax_s, num_grid)
    gl = (lmax_s - lmin_s) / (num_grid - 1)
    sig = sigma_squared * max(1, lmax_s - lmin_s)
    d = np.zeros((nr, num_grid))
    for i in range(nr):
        for j in range(num_grid):
            cv = np.exp(-(ev[i,:] - g[j])**2 / (2*sig)) / np.sqrt(2*np.pi*sig)
            d[i,j] = float(np.sum(cv * w[i,:]))
    d = d.mean(0); d /= d.sum() * gl
    return d, g

slq_density, slq_grid = generate_density(slq_eigs_arr, slq_w_arr)

# work on a log-eigenvalue grid (cleaner valleys), only λ > 0
mask = slq_grid > 1e-3
log_grid_pos = np.log(slq_grid[mask])
density_pos  = slq_density[mask]
# smooth slightly so we don't pick up SLQ ringing
from scipy.ndimage import gaussian_filter1d
density_smooth = gaussian_filter1d(density_pos, sigma=200.0)
peak_idx = int(np.argmax(density_smooth))
peak_log_lam = log_grid_pos[peak_idx]
right_density = density_smooth[peak_idx:]
right_log     = log_grid_pos[peak_idx:]
# first local minimum after the peak
local_min_idx = argrelextrema(right_density, np.less, order=300)[0]
if len(local_min_idx) > 0:
    valley_log_lam = float(right_log[local_min_idx[0]])
else:
    valley_log_lam = float(right_log[-1])
valley_lam = np.exp(valley_log_lam)
k_M4 = int((pos >= valley_lam).sum())


# ── method M5: Kneedle on rank vs log(λ) (top-200) ───────────────────────
TR5 = 200
y = log_lam[:TR5]; x_ = np.arange(TR5).astype(float)
xn = (x_-x_.min()) / (x_.max()-x_.min())
yn = (y-y.min()) / (y.max()-y.min())
dist = (1 - xn) - yn
k_M5 = int(np.argmax(dist)) + 1


# ── print summary ────────────────────────────────────────────────────────
print('\n' + '='*82)
print('Bulk/outlier  k*  (data-driven only)')
print('='*82)
methods = [
    ('M1  max log-gap  (excl. rank 0→1)',         k_M1),
    ('M2  max log-gap  (excl. top-2 jumps)',      k_M2),
    ('M3  two-segment piecewise linear fit',      k_M3),
    ('M4  SLQ density local min (right of peak)', k_M4),
    ('M5  Kneedle  (rank vs log λ)',              k_M5),
]
print(f'{"method":<48s}{"k*":>6s}{"λ_(k*)":>14s}{"λ/λ_max":>14s}')
print('-'*82)
for n, k in methods:
    if k > 0 and k <= len(pos):
        print(f'{n:<48s}{k:>6d}{pos[k-1]:>14.3e}{pos[k-1]/lmax:>14.2e}')
    else:
        print(f'{n:<48s}{k:>6d}{"-":>14s}{"-":>14s}')


# ── plot ─────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
linthr = 1.0
y_cutoff = 1e-10
palette = {'M1': 'red', 'M2': 'darkorange', 'M3': 'green',
           'M4': 'blue', 'M5': 'navy'}

# panel 1: SLQ density (standard style)
ax = axes[0]
ax.semilogy(slq_grid, slq_density + 1e-30, '-', color='steelblue', lw=1.4,
             label='SLQ density (n_iter=100, n_run=3)')
for n, k in methods:
    if k <= 0 or k > len(pos): continue
    short = n.split()[0]
    lam = pos[k-1]
    ax.axvline(lam, color=palette[short], lw=1.5, alpha=0.8,
                label=f'{n}\n   k*={k}, λ={lam:.2e}')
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
ax.set_title('Hessian SLQ density + cuts')
ax.legend(fontsize=7, loc='upper left')
ax.grid(alpha=0.3, which='both')

# panel 2: log(λ) vs rank with cuts
ax = axes[1]
TR = 200
ax.plot(np.arange(TR), pos[:TR], '-o', ms=3, color='black', lw=1)
for n, k in methods:
    if k <= 0 or k > TR: continue
    short = n.split()[0]
    ax.axvline(k, color=palette[short], lw=1.5, alpha=0.8,
                label=f'{n}  k*={k}')
ax.set_yscale('symlog', linthresh=linthr)
ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
ax.set_xlabel('rank i')
ax.set_ylabel(r'$\lambda_i$  (symlog)')
ax.set_title(f'Top-{TR} eigenvalues with cuts')
ax.legend(fontsize=7, loc='upper right')
ax.grid(alpha=0.3, which='both')

# panel 3: log-gap distribution + 2-segment SSR curve
ax = axes[2]
ax_b = ax.twinx()
ax.bar(np.arange(50), gaps[:50], color='gray', alpha=0.6, label='log-gap[i] = log(λ_i/λ_{i+1})')
ax.set_xlabel('rank i')
ax.set_ylabel('log gap')
ax.set_title('log-gaps + 2-segment fit residual')
for n, k in methods[:2]:
    short = n.split()[0]
    if k <= 0 or k > 50: continue
    ax.axvline(k, color=palette[short], lw=1.5, alpha=0.85,
                label=f'{n}  k*={k}')
ax_b.plot(np.arange(len(ssr_curve)), ssr_curve, '-', color='green', lw=1.5,
           label='M3: 2-seg SSR(k)')
ax_b.axvline(k_M3, color='green', lw=1.5, alpha=0.85, ls='--',
              label=f'M3 argmin k*={k_M3}')
ax_b.set_ylabel('SSR (M3)', color='green')
ax_b.tick_params(axis='y', labelcolor='green')
ax_b.set_xlim(0, 50)
lines, labels = ax.get_legend_handles_labels()
lines_b, labels_b = ax_b.get_legend_handles_labels()
ax.legend(lines + lines_b, labels + labels_b, fontsize=7, loc='upper right')

plt.suptitle(f'Bulk/outlier — DATA DRIVEN — 4×50 PINN, P={P}, λ_max={lmax:.2e}',
             y=1.02, fontsize=12)
plt.tight_layout()
out_png = 'output/exp_d4_w50/bulk_outlier_v3.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f'\n  → saved {out_png}')
