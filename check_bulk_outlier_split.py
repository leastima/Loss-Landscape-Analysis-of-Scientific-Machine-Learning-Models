#!/usr/bin/env python3
"""
check_bulk_outlier_split.py
============================
Find the k* that separates the "outlier / dominant" eigenvalues from the
"bulk" of the Hessian spectrum, using two families of methods:

  (A) outlier detection in log-space
        A1. max gap          — largest log(λ_i) − log(λ_{i+1})
        A2. MAD outlier      — log(λ_i) > median + 3·MAD

  (B) clustering in log-space
        B1. 2-component GMM
        B2. KMeans with K=2

We overlay the four k* cuts on top of the SLQ spectral density curve and
on the rank-vs-log(λ) curve.

Model: 4×50 PINN, convection β=30, num_res=1000  (P=5301)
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


# ── load model (float64) ─────────────────────────────────────────────────
RD = 'output/exp_d4_w50/convection_beta_30.0_nf1000_w50_d4_seed0_original'
with open(os.path.join(RD,'model_config.json')) as f: mc = json.load(f)
hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 4)))
DEV = 'cpu'
model = PINN(2, hd, 1, nl).to(DEV)
ckpt = sorted(glob.glob(os.path.join(RD,'model_e*.pt')))[-1]
sd = {k: v.double() for k, v in torch.load(ckpt, map_location=DEV).items()}
model.load_state_dict(sd); model.double().to(DEV).eval()

x_range, t_range, loss_func, _, _ = get_pde('convection',
                                              json.dumps({'beta': 30.0}), 'mse')
set_random_seed(0)
x, t, _ = get_data(x_range, t_range, 257, 101, random=True,
                   num_res_samples=1000, device=DEV)
x = tuple(xi.double() for xi in x); t = tuple(ti.double() for ti in t)
xr = x[0].detach().requires_grad_(True); tr = t[0].detach().requires_grad_(True)
xf = (xr,x[1],x[2],x[3]); tf = (tr,t[1],t[2],t[3])
h  = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
P  = sum(p.numel() for p in h.params)
print(f'\nModel: depth={nl}, width={hd}, P={P}', flush=True)

shapes = [p.shape for p in h.params]; sizes = [p.numel() for p in h.params]
def hvp(v_np):
    vs, idx = [], 0
    for shp, n in zip(shapes, sizes):
        vs.append(torch.from_numpy(np.asarray(v_np[idx:idx+n], dtype=np.float64))
                  .reshape(shp).to(DEV)); idx += n
    Hv = torch.autograd.grad(h.gradsH, h.params, grad_outputs=vs,
                              only_inputs=True, retain_graph=True)
    return np.concatenate([H_i.detach().cpu().numpy().flatten()
                            for H_i in Hv]).astype(np.float64)


# ── ground truth spectrum  (cached if already computed) ──────────────────
cache = os.path.join(RD, 'eigs_dense_f64.npy')
if os.path.exists(cache):
    eigs = np.load(cache)
    print(f'  loaded cached eigenvalues from {cache}')
else:
    print(f'  building dense Hessian via {P} HVPs ...', flush=True)
    t0 = time.time()
    H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
    for j in range(P):
        e[:] = 0; e[j] = 1.0; H[:, j] = hvp(e)
    H = 0.5 * (H + H.T)
    eigs = np.sort(np.linalg.eigvalsh(H))[::-1]
    np.save(cache, eigs)
    print(f'  done in {time.time()-t0:.0f}s')

print(f'\nλ_max = {eigs[0]:.4e},  λ_min = {eigs[-1]:.4e}\n')


# ── only consider POSITIVE eigenvalues for log-space analysis ────────────
# (negative tail is mostly numerical noise)
pos = eigs[eigs > 0]
log_lam = np.log(pos)
N_pos = len(pos)
print(f'  {N_pos}/{P} eigenvalues are positive\n')

# Restrict bulk/outlier analysis to TOP_RANGE eigenvalues — the spectrum
# is heavy-tailed, applying clustering globally just gives "head vs tail"
# at λ ≈ noise floor.  We want the boundary inside the dominant zone.
TOP_RANGE = 200
log_top   = log_lam[:TOP_RANGE]


# ── method A1: largest log-gap inside top-RANGE ───────────────────────────
gaps_top = log_top[:-1] - log_top[1:]
k_gap = int(np.argmax(gaps_top)) + 1


# ── method A2: MAD outlier on log(λ) of top-RANGE ─────────────────────────
# Compute robust statistics using the BOTTOM half of the top-200 (assumed
# to be near-bulk).  Anything > median + 3·MAD is an outlier.
ref = log_top[TOP_RANGE//2:]               # robust reference: bottom half
med = np.median(ref); mad = np.median(np.abs(ref - med))
thr = med + 3.0 * 1.4826 * mad
mask = log_top > thr
k_mad = int(mask.sum())


# ── method B1: 2-component Gaussian Mixture on top-RANGE ─────────────────
from sklearn.mixture import GaussianMixture
data = log_top.reshape(-1, 1)
gmm = GaussianMixture(n_components=2, random_state=0,
                      covariance_type='full', n_init=5).fit(data)
hi = int(np.argmax(gmm.means_.ravel()))
labels = gmm.predict(data)
k_gmm = 0
for i in range(TOP_RANGE):
    if labels[i] == hi: k_gmm = i + 1
    else: break


# ── method B2: KMeans K=2 on top-RANGE ───────────────────────────────────
from sklearn.cluster import KMeans
km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(data)
hi_km = int(np.argmax(km.cluster_centers_.ravel()))
labels_km = km.predict(data)
k_km = 0
for i in range(TOP_RANGE):
    if labels_km[i] == hi_km: k_km = i + 1
    else: break


# ── method C: Kneedle / elbow on rank vs log(λ) curve ─────────────────────
# Find the point of maximum curvature on the rank vs log(λ) curve.
# Use the standard "max distance from line" definition (Kneedle).
x = np.arange(TOP_RANGE).astype(float)
y = log_top.astype(float)
# normalise both axes to [0,1] before measuring distance
xn = (x - x.min()) / (x.max() - x.min())
yn = (y - y.min()) / (y.max() - y.min())
# straight line from (0, y_max) to (1, y_min) — the "convex hull" baseline.
# point-to-line distance:  for each (xn[i], yn[i]):
#   dist_i = | yn[i] - (1 - xn[i]) |   (since line is y = 1 - x in normalised)
dist = (1 - xn) - yn        # positive when curve is below the line (concave)
k_knee = int(np.argmax(dist)) + 1


# ── density() spectral curve via SLQ — using standard generate_density ──
# (matches the visualization in spectral_densities.py: linear λ grid +
#  Gaussian KDE + symlog x-axis. NO logging of λ here.)
print('Running pyhessian.density() for SLQ spectral curve ...', flush=True)
torch.manual_seed(0)
eigen_list, weight_list = h.density(num_iter=100, num_run=3)
# pack into arrays of shape (num_run, num_iter), keep complex parts implicitly
slq_eigs_arr = np.array([np.array(e) for e in eigen_list])
slq_w_arr    = np.array([np.array(w) for w in weight_list])

def generate_density(eigenvalues, weights,
                     num_grid_points=int(1e5),
                     sigma_squared=5e-5,
                     boundary_margin=1e-3):
    """SLQ density on a LINEAR eigenvalue grid via Gaussian convolution.
    Mirrors spectral_densities.generate_density exactly.
    """
    eigenvalues = np.array(eigenvalues).real
    weights     = np.array(weights).real
    num_runs, num_eigvals = eigenvalues.shape

    lambda_max = np.mean(np.max(eigenvalues, axis=1)) + boundary_margin
    lambda_min = np.mean(np.min(eigenvalues, axis=1)) - boundary_margin

    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1)
    sigma = sigma_squared * max(1, (lambda_max - lambda_min))

    densities = np.zeros((num_runs, num_grid_points), dtype=np.float64)
    for i in range(num_runs):
        for j in range(num_grid_points):
            x = grid_points[j]
            convs = np.exp(-(eigenvalues[i,:] - x)**2 / (2.0 * sigma)) \
                    / np.sqrt(2 * np.pi * sigma)
            densities[i, j] = float(np.sum(convs * weights[i,:]))
    densities = np.mean(densities, axis=0)
    densities = densities / (np.sum(densities) * grid_length)
    return densities, grid_points

slq_density, slq_grid = generate_density(slq_eigs_arr, slq_w_arr,
                                          num_grid_points=int(1e5),
                                          sigma_squared=5e-5,
                                          boundary_margin=1e-3)


# ── print summary ─────────────────────────────────────────────────────────
print('\n' + '='*72)
print(f'Bulk / outlier boundary  k*   (analysis on top-{TOP_RANGE} eigenvalues)')
print('='*72)
print(f'  A1  max log-gap                k* = {k_gap}')
print(f'        gap = {gaps_top[k_gap-1]:.3f}  '
      f'between λ_{k_gap-1}={pos[k_gap-1]:.3e} and λ_{k_gap}={pos[k_gap]:.3e}')
print(f'  A2  MAD outlier (>med+3·MAD)   k* = {k_mad}')
print(f'        threshold log(λ) > {thr:.3f}  ⇔  λ > {np.exp(thr):.3e}')
print(f'  B1  GMM (2-component)          k* = {k_gmm}')
print(f'        means: {gmm.means_.ravel()},  weights: {gmm.weights_}')
print(f'  B2  KMeans (K=2)               k* = {k_km}')
print(f'        centers: {km.cluster_centers_.ravel()}')
print(f'  C   Kneedle (max-distance knee) k* = {k_knee}')
print(f'        knee at λ_{k_knee-1}={pos[k_knee-1]:.3e}')


# ── plot in standard spectral-density style (symlog x + log y) ───────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

palette = {'A1 max-gap': 'red', 'A2 MAD outlier': 'darkorange',
           'B1 GMM-2':   'green', 'B2 KMeans-2':   'purple',
           'C  Kneedle':  'navy'}
cuts = [('A1 max-gap', k_gap), ('A2 MAD outlier', k_mad),
        ('B1 GMM-2', k_gmm), ('B2 KMeans-2', k_km), ('C  Kneedle', k_knee)]

# panel 1: SLQ density curve in standard style
ax = axes[0]
y_cutoff = 1e-10
fixed_linthresh = 1
ax.semilogy(slq_grid, slq_density + 1e-30, '-', color='steelblue', lw=1.5,
             label='SLQ density (pyhessian.density n_iter=100, n_run=3)')

# overlay vertical cut lines at λ_{k*} (in eigenvalue space, not log)
for name, k in cuts:
    if k <= 0 or k > N_pos: continue
    lam_cut = 0.5*(pos[k-1] + pos[k]) if k < N_pos else pos[k-1]
    ax.axvline(lam_cut, color=palette[name], lw=1.6, alpha=0.85,
                label=f'{name}  k*={k}  (λ={lam_cut:.2e})')

# x-axis style: symlog with linthresh=1
ax.set_xscale('symlog', linthresh=fixed_linthresh)
ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=fixed_linthresh))
ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=fixed_linthresh))
ax.set_ylim(bottom=y_cutoff)

# trim x range to where density is meaningful
xidx = np.argwhere(slq_density >= y_cutoff)[[0, -1]].flatten()
xlo, xhi = float(slq_grid[xidx[0]]), float(slq_grid[xidx[1]])
ax.set_xlim(left=xlo*1.1 if xlo<0 else xlo*0.9, right=xhi*1.1)

ax.set_xlabel('Eigenvalue')
ax.set_ylabel('Density')
ax.set_title(f'Hessian SLQ density  (convection β=30, w50, d4)')
ax.legend(fontsize=8, loc='upper left')
ax.grid(alpha=0.3, which='both')

# panel 2: rank vs λ (symlog y) — focus on top portion
ax = axes[1]
ax.plot(np.arange(TOP_RANGE), pos[:TOP_RANGE], '-o', ms=3, color='black', lw=1.2)
for name, k in cuts:
    if k <= 0 or k > TOP_RANGE: continue
    ax.axvline(k, color=palette[name], lw=1.6, alpha=0.85,
                label=f'{name}  k*={k}')
ax.set_yscale('symlog', linthresh=fixed_linthresh)
ax.yaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=fixed_linthresh))
ax.yaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=fixed_linthresh))
ax.set_xlabel('rank i')
ax.set_ylabel(r'$\lambda_i$  (symlog)')
ax.set_title(rf'Top-{TOP_RANGE} eigenvalues')
ax.legend(fontsize=8, loc='upper right')
ax.grid(alpha=0.3, which='both')

plt.suptitle(f'Bulk / outlier separation — 4×50 PINN, P={P}', y=1.02, fontsize=12)
plt.tight_layout()
out_png = 'output/exp_d4_w50/bulk_outlier_split.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f'\n  → saved {out_png}')
