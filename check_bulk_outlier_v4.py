#!/usr/bin/env python3
"""
check_bulk_outlier_v4.py
========================
Bulk/outlier separation — DATA-DRIVEN methods, all in one figure.

Methods divided into two families:

  GEOMETRIC (curve-shape based, parameter-free):
    M1  max log-gap excluding rank 0→1
    M3  two-segment piecewise linear fit on log(λ) vs i
    M4  SLQ density local minimum right of bulk peak
    M5  Kneedle  rank vs log(λ)

  STATISTICAL (clustering / outlier detection on LOG-GAPS top-50):
    O1  MAD outlier on log-gaps (z = (g - median)/MAD > 3)
    O2  Tukey IQR outlier   (g > Q3 + 1.5·IQR)
    C1  KMeans (K=2) on log-gaps
    C2  GMM    (K=2) on log-gaps

  For statistical methods on log-gaps:
    flagged-as-outlier gap[i] means "λ_i → λ_{i+1} is an anomalous drop"
    → bulk/outlier boundary k* = max(i+1) over all flagged gaps.
"""
import os, sys, json, glob, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
from scipy.signal import argrelextrema
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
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
log_lam = np.log(pos)
gaps = log_lam[:-1] - log_lam[1:]    # gaps[i] = log(λ_i / λ_{i+1})
print(f'Model: {nl}×{hd}, P={P}, λ_max={lmax:.3e}\n')


# ────────────────────────────────────────────────────────────────────────
# GEOMETRIC METHODS
# ────────────────────────────────────────────────────────────────────────

# M1: max log-gap excluding rank 0→1
g = gaps[:200].copy(); g[0] = 0
k_M1 = int(np.argmax(g)) + 1

# M3: two-segment piecewise linear fit on log(λ) vs rank
TR_fit = 200
y_fit = log_lam[:TR_fit]; xs = np.arange(TR_fit, dtype=np.float64)
def ssr_two_seg(k):
    if k < 3 or k > TR_fit - 3: return np.inf
    p1 = np.polyfit(xs[:k], y_fit[:k], 1)
    p2 = np.polyfit(xs[k:], y_fit[k:], 1)
    r1 = y_fit[:k] - np.polyval(p1, xs[:k])
    r2 = y_fit[k:] - np.polyval(p2, xs[k:])
    return float(np.sum(r1*r1) + np.sum(r2*r2))
ssr_curve = np.array([ssr_two_seg(k) for k in range(TR_fit)])
k_M3 = int(np.argmin(ssr_curve))

# M5: Kneedle on rank vs log(λ)
TR5 = 200
y = log_lam[:TR5]; x_ = np.arange(TR5).astype(float)
xn = (x_-x_.min())/(x_.max()-x_.min()); yn = (y-y.min())/(y.max()-y.min())
k_M5 = int(np.argmax((1-xn)-yn)) + 1


# ────────────────────────────────────────────────────────────────────────
# SLQ DENSITY (used by M4 and for plotting)
# ────────────────────────────────────────────────────────────────────────
print('Running pyhessian.density() ...', flush=True)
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

# M4: SLQ density local min right of bulk peak (in log-λ space, smoothed)
mask = slq_grid > 1e-3
log_grid_pos = np.log(slq_grid[mask]); density_pos = slq_density[mask]
density_smooth = gaussian_filter1d(density_pos, sigma=200.0)
peak_idx = int(np.argmax(density_smooth))
right_density = density_smooth[peak_idx:]; right_log = log_grid_pos[peak_idx:]
local_min_idx = argrelextrema(right_density, np.less, order=300)[0]
valley_log_lam = float(right_log[local_min_idx[0]]) if len(local_min_idx)>0 \
                 else float(right_log[-1])
k_M4 = int((pos >= np.exp(valley_log_lam)).sum())


# ────────────────────────────────────────────────────────────────────────
# STATISTICAL METHODS  (on LOG-GAPS, top-50 window)
# ────────────────────────────────────────────────────────────────────────
TR_stat = 50
g_top = gaps[:TR_stat]                           # candidate gaps
g_for_stat = g_top.copy(); g_for_stat[0] = np.median(g_top)   # neutralise rank-0 jump

def k_from_flag(flagged):
    """flagged is bool array of length TR_stat. k* = max(i)+1 over flagged i, or 0."""
    idx = np.where(flagged)[0]
    return int(idx.max()) + 1 if len(idx) > 0 else 0

# O1: MAD outlier  z = |g - median| / (1.4826·MAD) > 3
med = np.median(g_for_stat)
mad = np.median(np.abs(g_for_stat - med)) * 1.4826 + 1e-12
z = (g_for_stat - med) / mad
k_O1 = k_from_flag(z > 3.0)

# O2: Tukey IQR  g > Q3 + 1.5·IQR
q1, q3 = np.percentile(g_for_stat, [25, 75])
fence = q3 + 1.5 * (q3 - q1)
k_O2 = k_from_flag(g_for_stat > fence)

# C1: KMeans (K=2) on log-gaps; "large" cluster = higher centre
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(g_for_stat.reshape(-1,1))
labels_km  = km.labels_
big_km     = int(np.argmax(km.cluster_centers_.ravel()))
k_C1 = k_from_flag(labels_km == big_km)

# C2: GMM (K=2) on log-gaps
gm = GaussianMixture(n_components=2, n_init=5, random_state=0).fit(g_for_stat.reshape(-1,1))
labels_gm  = gm.predict(g_for_stat.reshape(-1,1))
big_gm     = int(np.argmax(gm.means_.ravel()))
k_C2 = k_from_flag(labels_gm == big_gm)


# ── print summary ───────────────────────────────────────────────────────
print('\n' + '='*78)
print('Bulk/outlier  k*  (geometric + statistical, all data-driven)')
print('='*78)
methods = [
    ('M1   max log-gap (excl. 0→1)',        k_M1, 'red'),
    ('M3   2-seg piecewise fit',             k_M3, 'olive'),
    ('M4   SLQ density local min',           k_M4, 'blue'),
    ('M5   Kneedle  rank vs log λ',          k_M5, 'purple'),
    ('O1   MAD outlier on log-gaps',         k_O1, 'darkorange'),
    ('O2   IQR outlier on log-gaps',         k_O2, 'gold'),
    ('C1   KMeans(K=2) on log-gaps',         k_C1, 'teal'),
    ('C2   GMM(K=2) on log-gaps',            k_C2, 'magenta'),
]
print(f'{"method":<40s}{"k*":>6s}{"λ_(k*)":>14s}{"λ/λ_max":>14s}')
print('-'*78)
for n, k, _ in methods:
    if 0 < k <= len(pos):
        print(f'{n:<40s}{k:>6d}{pos[k-1]:>14.3e}{pos[k-1]/lmax:>14.2e}')
    else:
        print(f'{n:<40s}{k:>6d}{"-":>14s}{"-":>14s}')

# diagnostic of statistical methods: which gap indices got flagged
print('\nDiagnostic — flagged gap indices in top-50 (i means λ_i → λ_{i+1}):')
def fmt_flag(flag): return ', '.join(str(i) for i in np.where(flag)[0])
print(f'  O1 MAD :  [{fmt_flag(z > 3.0)}]')
print(f'  O2 IQR :  [{fmt_flag(g_for_stat > fence)}]')
print(f'  C1 KM  :  [{fmt_flag(labels_km == big_km)}]')
print(f'  C2 GMM :  [{fmt_flag(labels_gm == big_gm)}]')


# ────────────────────────────────────────────────────────────────────────
# SINGLE COMBINED PLOT — SLQ density  (spectral_densities.py style)
# ────────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

fig, axes = plt.subplots(1, 2, figsize=(20, 7.5),
                          gridspec_kw={'width_ratios':[1.7, 1]})
linthr = 1.0
y_cutoff = 1e-10

# -- left: SLQ density with all cuts ------------------------------------
ax = axes[0]
ax.semilogy(slq_grid, slq_density + 1e-30, '-', color='steelblue', lw=1.4,
             label='SLQ density (n_iter=100, n_run=3)')

# group methods by family for the legend
geo_handles = []; stat_handles = []
for n, k, color in methods:
    if k <= 0 or k > len(pos): continue
    short = n.split()[0]
    lam = pos[k-1]
    ls = '-' if short.startswith('M') else '--'
    h_ = ax.axvline(lam, color=color, lw=1.6, alpha=0.85, ls=ls,
                     label=f'{n}\n   k*={k}  λ={lam:.2e}')
    if short.startswith('M'): geo_handles.append(h_)
    else:                     stat_handles.append(h_)

ax.set_xscale('symlog', linthresh=linthr)
ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
xidx = np.argwhere(slq_density >= y_cutoff)[[0,-1]].flatten()
ax.set_xlim(left = float(slq_grid[xidx[0]])*1.1 if slq_grid[xidx[0]]<0
                  else float(slq_grid[xidx[0]])*0.9,
             right = float(slq_grid[xidx[1]])*1.1)
ax.set_ylim(bottom=y_cutoff)
ax.set_xlabel('Eigenvalue (symlog, linthresh=1)')
ax.set_ylabel('Density')
ax.set_title('Hessian SLQ density + ALL bulk/outlier cuts')
leg = ax.legend(fontsize=7, loc='upper left', ncol=1, framealpha=0.92)
ax.grid(alpha=0.3, which='both')

# -- right: log-gap bar chart with all method cuts ----------------------
ax = axes[1]
ax.bar(np.arange(50), gaps[:50], color='gray', alpha=0.55,
        label='log-gap[i] = log(λ_i / λ_{i+1})')
for n, k, color in methods:
    short = n.split()[0]
    if k <= 0 or k > 50: continue
    ls = '-' if short.startswith('M') else '--'
    ax.axvline(k, color=color, lw=1.5, alpha=0.85, ls=ls,
                label=f'{short}  k*={k}')
ax.axhline(med + 3*mad, color='darkorange', lw=1, ls=':', alpha=0.7,
            label=f'O1 MAD threshold  ({med+3*mad:.2f})')
ax.axhline(fence, color='gold', lw=1, ls=':', alpha=0.7,
            label=f'O2 IQR fence  ({fence:.2f})')
ax.set_xlabel('rank i')
ax.set_ylabel('log gap')
ax.set_title('log-gaps top-50 + all cuts')
ax.legend(fontsize=7, loc='upper right')
ax.grid(alpha=0.3)

plt.suptitle(f'Bulk/outlier — DATA DRIVEN — geometric (M*) + statistical (O*/C*) — '
              f'4×50 PINN, P={P}, λ_max={lmax:.2e}', y=1.005, fontsize=12)
plt.tight_layout()
out_png = 'output/exp_d4_w50/bulk_outlier_v4.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f'\n  → saved {out_png}')
