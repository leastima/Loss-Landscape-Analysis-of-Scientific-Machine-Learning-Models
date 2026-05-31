#!/usr/bin/env python3
"""
Reproduce Figures 1–3 from "Gradient Descent Happens in a Tiny Subspace"
(Gur-Ari, Roberts & Dyer, 2018) using our trained PINN models.

Figure 1  – Hessian spectral density  (before vs after training)
Figure 2  – f_top(k): fraction of gradient in top-k Hessian subspace
Figure 3  – Subspace stability S(k): overlap of top-k subspace before→after

All results are for Convection PDE, Nf=10000, set_idx=15, seed=0.
"""

import os, sys, json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict

# ── Config ──────────────────────────────────────────────────────────────────
BETAS       = [5, 10, 20, 30, 50, 75, 100, 150]
COMP_NAMES  = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']
COMP_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
COMP_LS     = ['-', '--', '-.', ':']
BASE        = 'output/system_convection/N_f_10000'
SEED        = 0
OUT_DIR     = 'output/stratification/fig1_3'
FONT_SIZE   = 12
K_MAX       = 50

# Gaussian KDE params (matching spectral_densities.ipynb)
SIGMA_SQ    = 5e-5
NUM_GRID    = int(1e4)
Y_CUTOFF    = 1e-10
LINTHRESH   = 1.0

os.makedirs(OUT_DIR, exist_ok=True)
mpl.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ── Helpers ──────────────────────────────────────────────────────────────────

def folder(beta):
    return f'{BASE}/beta_{beta}.0/set_15/none'


def subspace_folder(beta):
    return f'{folder(beta)}/subspace_analysis_seed_{SEED}'


def load_model(beta, device='cpu'):
    set_random_seed(SEED)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': beta}), 'mse')
    x, t, _ = get_data(x_range, t_range, 257, 101,
                       random=True, num_res_samples=10000, device=device)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(device)
    ckpt = os.path.join(folder(beta), f'seed_{SEED}.pt')
    if not os.path.exists(ckpt):
        ckpt = os.path.join(folder(beta), 'model_after.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model, predict, loss_func, x, t


def compute_gradient(model, predict, loss_func, x, t, loss_comp=None):
    """Flattened gradient for the given loss component."""
    model.zero_grad()
    preds = predict(x, t, model)
    loss_res, loss_bc, loss_ic = loss_func(x, t, preds)
    _select = {None: loss_res + loss_bc + loss_ic,
               'res': loss_res, 'bc': loss_bc, 'ic': loss_ic}
    loss = _select[loss_comp]
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, create_graph=False,
                                allow_unused=True)
    g = np.concatenate(
        [(gi.detach().cpu().numpy().flatten()
          if gi is not None else np.zeros(p.numel()))
         for gi, p in zip(grads, params)])
    return g


def ftop_curve(V50, g):
    """f_top(k) for k=1..50 given orthonormal V50 (n×50) and gradient g."""
    V50 = np.where(np.isfinite(V50), V50.astype(np.float64), 0.0)
    g   = np.where(np.isfinite(g),   g.astype(np.float64),   0.0)
    curve = np.zeros(K_MAX)
    gn2 = float(np.dot(g, g)) + 1e-30
    with np.errstate(all='ignore'):
        projs = V50.T @ g   # shape (50,) – all projections at once
    projs = np.where(np.isfinite(projs), projs, 0.0)
    cumsum_sq = np.cumsum(projs ** 2)
    curve = np.minimum(cumsum_sq / gn2, 1.0)
    return curve


def subspace_overlap_curve(V1, V2):
    """S(k) = (1/k) ||V1_k^T V2_k||_F^2  for k=1..50."""
    # Sanitize non-finite values before matmul
    V1 = np.where(np.isfinite(V1), V1.astype(np.float64), 0.0)
    V2 = np.where(np.isfinite(V2), V2.astype(np.float64), 0.0)
    with np.errstate(all='ignore'):
        M = V1.T @ V2           # (50, 50)
    M = np.where(np.isfinite(M), M, 0.0)
    curve = np.zeros(K_MAX)
    for k in range(1, K_MAX + 1):
        Mk = M[:k, :k]
        curve[k - 1] = float(np.linalg.norm(Mk, 'fro') ** 2) / k
    return curve


# ── Density helpers (from notebook) ─────────────────────────────────────────

def generate_density(eigenvalues, weights,
                     num_grid_points=NUM_GRID,
                     sigma_squared=SIGMA_SQ,
                     boundary_margin=1e-3):
    def gaussian(x, x0, variance):
        return np.exp(-(x0 - x) ** 2 / (2.0 * variance)) / \
               np.sqrt(2 * np.pi * variance)

    eigenvalues = np.array(eigenvalues).real.astype(np.float64)
    weights = np.array(weights).real.astype(np.float64)
    num_runs, num_eigvals = eigenvalues.shape

    lmax = np.mean(np.max(eigenvalues, axis=1)) + boundary_margin
    lmin = np.mean(np.min(eigenvalues, axis=1)) - boundary_margin
    grid = np.linspace(lmin, lmax, num=num_grid_points)
    dl = (lmax - lmin) / (num_grid_points - 1)
    sigma = sigma_squared * max(1.0, lmax - lmin)

    dens = np.zeros((num_runs, num_grid_points))
    for i in range(num_runs):
        for j in range(num_grid_points):
            conv = gaussian(eigenvalues[i], grid[j], sigma)
            dens[i, j] = np.sum(conv * weights[i])
    dens = np.mean(dens, axis=0)
    total = np.sum(dens) * dl
    if total > 0:
        dens /= total
    return dens, grid


def density_from_npz(npz_path, comp):
    """Load SLQ density from file, reshape and return (dens, grid)."""
    d = np.load(npz_path, allow_pickle=True)
    ek = f'eigen_{comp}'; wk = f'weight_{comp}'
    if ek not in d:
        return None, None
    e = np.asarray(d[ek]).flatten()
    w = np.asarray(d[wk]).flatten()
    if np.iscomplexobj(e): e = e.real
    if np.iscomplexobj(w): w = w.real
    n = len(e)
    for nr in [5, 10, 1]:
        if n % nr == 0:
            e = e.reshape(nr, n // nr)
            w = w.reshape(nr, n // nr)
            break
    return generate_density(e, w)


def density_from_top50(eigenvalues_1d, sigma_sq=1e-3):
    """Approximate density from the saved top-50 eigenvalues (uniform weights)."""
    ev = np.sort(eigenvalues_1d.real)[::-1]
    # treat each eigenvalue as its own "Rademacher run" of width 1
    e = ev.reshape(1, -1)
    w = np.ones_like(e) / len(ev)
    return generate_density(e, w, sigma_squared=sigma_sq)


# ════════════════════════════════════════════════════════════════════════════
# Figure 1 – Spectral density  (before vs after, per beta, total loss)
# ════════════════════════════════════════════════════════════════════════════
print('── Figure 1: Spectral density before vs after ──')

# Choose 4 representative betas for a 2×2 layout (matches paper's 2-panel layout)
FIG1_BETAS = [5, 30, 75, 150]

fig1, axes1 = plt.subplots(2, 2, figsize=(10, 7))
axes1 = axes1.flatten()

for idx, beta in enumerate(FIG1_BETAS):
    ax = axes1[idx]
    npz_after = os.path.join(folder(beta), 'density_data.npz')
    ev_before_npz = os.path.join(subspace_folder(beta), 'eigenvectors_before.npz')

    # After: SLQ density
    dens_after, grid_after = density_from_npz(npz_after, 'total')

    # Before: top-50 eigenvalue KDE
    dv = np.load(ev_before_npz, allow_pickle=True)
    ev_before = np.asarray(dv['total_eigenvalues']).flatten()
    dens_before, grid_before = density_from_top50(ev_before)

    for dens, grid, lbl, col, ls in [
        (dens_before, grid_before, 'Before training', '#888888', '--'),
        (dens_after,  grid_after,  'After training',  COMP_COLORS[0], '-'),
    ]:
        if dens is None:
            continue
        d_plot = np.where(dens >= Y_CUTOFF, dens, np.nan)
        ax.semilogy(grid, d_plot, color=col, linestyle=ls, linewidth=1.8,
                    label=lbl)

    ax.set_xscale('symlog', linthresh=LINTHRESH)
    ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))
    ax.set_ylim(bottom=Y_CUTOFF)
    ax.axvline(0, color='black', linewidth=0.5, alpha=0.4)
    ax.grid(True, which='both', alpha=0.2)
    ax.set_xlabel('Eigenvalue', fontsize=FONT_SIZE - 1)
    ax.set_ylabel('Density', fontsize=FONT_SIZE - 1)
    ax.set_title(rf'Convection  $\beta={beta}$, $N_f=10000$', fontsize=FONT_SIZE)
    ax.tick_params(labelsize=FONT_SIZE - 2)

handles1 = [
    plt.Line2D([0], [0], color='#888888', ls='--', lw=1.8, label='Before training'),
    plt.Line2D([0], [0], color=COMP_COLORS[0], ls='-', lw=1.8, label='After training'),
]
fig1.legend(handles=handles1, loc='lower center', ncol=2, fontsize=FONT_SIZE,
            bbox_to_anchor=(0.5, 0.0))
fig1.suptitle('Figure 1  –  Hessian Spectral Density\n'
              '(Before training: top-50 eigenvalue KDE; '
              'After training: SLQ density)', fontsize=FONT_SIZE + 1)
fig1.tight_layout(rect=[0, 0.06, 1, 0.94])
fig1.savefig(os.path.join(OUT_DIR, 'fig1_spectral_density.pdf'), bbox_inches='tight')
plt.close(fig1)
print('  Saved fig1_spectral_density.pdf')


# ════════════════════════════════════════════════════════════════════════════
# Figure 2 – f_top(k): fraction of gradient in top-k Hessian subspace
# ════════════════════════════════════════════════════════════════════════════
print('── Figure 2: f_top(k) for before and after training ──')

# One panel per loss component; multiple betas as lines
FIG2_BETAS = BETAS
K_VALS = np.arange(1, K_MAX + 1)

# Collect data
ftop_before_all = {c: {} for c in COMP_NAMES}
ftop_after_all  = {c: {} for c in COMP_NAMES}

device = 'cpu'
for beta in FIG2_BETAS:
    print(f'  beta={beta}: computing gradients ...')
    try:
        model, pred_fn, loss_func, x, t = load_model(beta, device)
        db = np.load(os.path.join(subspace_folder(beta), 'eigenvectors_before.npz'), allow_pickle=True)
        da = np.load(os.path.join(subspace_folder(beta), 'eigenvectors_after.npz'),  allow_pickle=True)

        for comp, comp_arg in [('total', None), ('res', 'res'), ('bc', 'bc'), ('ic', 'ic')]:
            g = compute_gradient(model, pred_fn, loss_func, x, t, loss_comp=comp_arg)
            Vb = db[f'{comp}_eigenvectors']  # (5301, 50)
            Va = da[f'{comp}_eigenvectors']
            ftop_before_all[comp][beta] = ftop_curve(Vb, g)
            ftop_after_all[comp][beta]  = ftop_curve(Va, g)
    except Exception as e:
        print(f'    skip beta={beta}: {e}')

# Plot: 2 rows × 2 cols (4 components), each panel: before (dashed) + after (solid)
# Use a colormap for betas
beta_cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(FIG2_BETAS)))

fig2, axes2 = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
axes2 = axes2.flatten()

for ci, (comp, label) in enumerate(zip(COMP_NAMES, COMP_LABELS)):
    ax = axes2[ci]
    for bi, beta in enumerate(FIG2_BETAS):
        col = beta_cmap[bi]
        if beta in ftop_after_all[comp]:
            ax.plot(K_VALS, ftop_after_all[comp][beta],
                    color=col, lw=1.6, linestyle='-')
        if beta in ftop_before_all[comp]:
            ax.plot(K_VALS, ftop_before_all[comp][beta],
                    color=col, lw=1.2, linestyle='--', alpha=0.6)

    ax.set_xlim(1, K_MAX)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color='black', lw=0.6, alpha=0.3, linestyle=':')
    ax.set_xlabel('k  (number of top eigenvectors)', fontsize=FONT_SIZE - 1)
    ax.set_ylabel(r'$f_\mathrm{top}(k)$', fontsize=FONT_SIZE - 1)
    ax.set_title(f'{label} loss', fontsize=FONT_SIZE)
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=FONT_SIZE - 2)

# Colorbar for betas
sm = plt.cm.ScalarMappable(cmap='viridis',
     norm=mpl.colors.Normalize(vmin=min(FIG2_BETAS), vmax=max(FIG2_BETAS)))
sm.set_array([])
cbar = fig2.colorbar(sm, ax=axes2, shrink=0.6, pad=0.02)
cbar.set_label(r'$\beta$', fontsize=FONT_SIZE)
cbar.set_ticks(FIG2_BETAS)

# Legend for line styles
handles2 = [
    plt.Line2D([0], [0], color='grey', ls='-',  lw=1.8, label='After training'),
    plt.Line2D([0], [0], color='grey', ls='--', lw=1.2, label='Before training', alpha=0.7),
]
fig2.legend(handles=handles2, loc='upper left',
            bbox_to_anchor=(0.01, 0.99), fontsize=FONT_SIZE - 1)
fig2.suptitle(r'Figure 2  –  $f_\mathrm{top}(k)$: Fraction of gradient in top-$k$ Hessian subspace'
              '\n(solid=after, dashed=before; color=β)',
              fontsize=FONT_SIZE + 1)
fig2.tight_layout(rect=[0, 0, 0.88, 0.93])
fig2.savefig(os.path.join(OUT_DIR, 'fig2_ftop.pdf'), bbox_inches='tight')
plt.close(fig2)
print('  Saved fig2_ftop.pdf')


# ════════════════════════════════════════════════════════════════════════════
# Figure 3 – Subspace stability S(k): overlap of top-k subspace before→after
# ════════════════════════════════════════════════════════════════════════════
print('── Figure 3: Subspace stability before → after ──')

overlap_all = {c: {} for c in COMP_NAMES}

for beta in FIG2_BETAS:
    try:
        db = np.load(os.path.join(subspace_folder(beta), 'eigenvectors_before.npz'), allow_pickle=True)
        da = np.load(os.path.join(subspace_folder(beta), 'eigenvectors_after.npz'),  allow_pickle=True)
        for comp in COMP_NAMES:
            Vb = db[f'{comp}_eigenvectors']
            Va = da[f'{comp}_eigenvectors']
            overlap_all[comp][beta] = subspace_overlap_curve(Vb, Va)
    except Exception as e:
        print(f'  skip beta={beta}: {e}')

fig3, axes3 = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
axes3 = axes3.flatten()

for ci, (comp, label) in enumerate(zip(COMP_NAMES, COMP_LABELS)):
    ax = axes3[ci]
    for bi, beta in enumerate(FIG2_BETAS):
        col = beta_cmap[bi]
        if beta in overlap_all[comp]:
            ax.plot(K_VALS, overlap_all[comp][beta],
                    color=col, lw=1.8, linestyle='-')

    ax.set_xlim(1, K_MAX)
    ax.set_ylim(0, 1.05)
    ax.axhline(1.0, color='black', lw=0.6, alpha=0.3, linestyle=':')
    ax.set_xlabel('k  (subspace dimension)', fontsize=FONT_SIZE - 1)
    ax.set_ylabel(r'$S(k) = \frac{1}{k}\|V_{\rm before}^{(k)\top} V_{\rm after}^{(k)}\|_F^2$',
                  fontsize=FONT_SIZE - 2)
    ax.set_title(f'{label} loss', fontsize=FONT_SIZE)
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=FONT_SIZE - 2)

sm2 = plt.cm.ScalarMappable(cmap='viridis',
      norm=mpl.colors.Normalize(vmin=min(FIG2_BETAS), vmax=max(FIG2_BETAS)))
sm2.set_array([])
cbar2 = fig3.colorbar(sm2, ax=axes3, shrink=0.6, pad=0.02)
cbar2.set_label(r'$\beta$', fontsize=FONT_SIZE)
cbar2.set_ticks(FIG2_BETAS)

fig3.suptitle('Figure 3  –  Subspace Stability  $S(k)$\n'
              r'(overlap of top-$k$ Hessian eigenvector subspace: before → after training)',
              fontsize=FONT_SIZE + 1)
fig3.tight_layout(rect=[0, 0, 0.88, 0.93])
fig3.savefig(os.path.join(OUT_DIR, 'fig3_subspace_stability.pdf'), bbox_inches='tight')
plt.close(fig3)
print('  Saved fig3_subspace_stability.pdf')


# ── Extra: combined 1-row figure for quick overview ──────────────────────────
print('── Combined overview (1 row × 3 panels) ──')

# Use total loss, β=50 as representative single case for Fig2+3 overview
beta_rep = 50
fig_ov, (ax_d, ax_f, ax_s) = plt.subplots(1, 3, figsize=(15, 4.5))

# Panel A: density before vs after  (β=50, total)
npz_after = os.path.join(folder(beta_rep), 'density_data.npz')
ev_before_npz = os.path.join(subspace_folder(beta_rep), 'eigenvectors_before.npz')
da50, ga50 = density_from_npz(npz_after, 'total')
dv50 = np.load(ev_before_npz, allow_pickle=True)
db50, gb50 = density_from_top50(dv50['total_eigenvalues'].flatten())
for dens, grid, lbl, col, ls in [
    (db50, gb50, 'Before', '#888888', '--'),
    (da50, ga50, 'After',  COMP_COLORS[0], '-'),
]:
    if dens is not None:
        ax_d.semilogy(grid, np.where(dens >= Y_CUTOFF, dens, np.nan),
                      color=col, ls=ls, lw=2, label=lbl)
ax_d.set_xscale('symlog', linthresh=LINTHRESH)
ax_d.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
ax_d.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))
ax_d.set_ylim(bottom=Y_CUTOFF)
ax_d.axvline(0, color='black', lw=0.5, alpha=0.4)
ax_d.grid(True, which='both', alpha=0.2)
ax_d.set_xlabel('Eigenvalue'); ax_d.set_ylabel('Density')
ax_d.set_title(rf'(a) Spectral Density  $\beta={beta_rep}$')
ax_d.legend(fontsize=FONT_SIZE - 2)

# Panel B: f_top(k) for all 4 components, before+after, β=50
for ci, (comp, label, col, ls) in enumerate(zip(COMP_NAMES, COMP_LABELS, COMP_COLORS, COMP_LS)):
    if beta_rep in ftop_after_all[comp]:
        ax_f.plot(K_VALS, ftop_after_all[comp][beta_rep],
                  color=col, ls='-', lw=2, label=f'{label}')
    if beta_rep in ftop_before_all[comp]:
        ax_f.plot(K_VALS, ftop_before_all[comp][beta_rep],
                  color=col, ls='--', lw=1.2, alpha=0.6)
ax_f.set_xlim(1, K_MAX); ax_f.set_ylim(0, 1.05)
ax_f.axhline(1.0, color='black', lw=0.5, alpha=0.3, ls=':')
ax_f.set_xlabel('k'); ax_f.set_ylabel(r'$f_\mathrm{top}(k)$')
ax_f.set_title(rf'(b) $f_\mathrm{{top}}(k)$  (solid=after, dashed=before,  $\beta={beta_rep}$)')
ax_f.legend(fontsize=FONT_SIZE - 2); ax_f.grid(True, alpha=0.2)

# Panel C: subspace stability for all 4 components, β=50
for comp, label, col, ls in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS, COMP_LS):
    if beta_rep in overlap_all[comp]:
        ax_s.plot(K_VALS, overlap_all[comp][beta_rep],
                  color=col, ls='-', lw=2, label=label)
ax_s.set_xlim(1, K_MAX); ax_s.set_ylim(0, 1.05)
ax_s.axhline(1.0, color='black', lw=0.5, alpha=0.3, ls=':')
ax_s.set_xlabel('k')
ax_s.set_ylabel(r'$S(k)$')
ax_s.set_title(rf'(c) Subspace Stability $S(k)$  ($\beta={beta_rep}$, before→after)')
ax_s.legend(fontsize=FONT_SIZE - 2); ax_s.grid(True, alpha=0.2)

fig_ov.suptitle(r'PINN Convection $N_f=10000$  –  Analogs of Gur-Ari et al. Fig 1–3',
                fontsize=FONT_SIZE + 1)
fig_ov.tight_layout()
fig_ov.savefig(os.path.join(OUT_DIR, 'fig1_3_overview.pdf'), bbox_inches='tight')
plt.close(fig_ov)
print('  Saved fig1_3_overview.pdf')

print('\nAll figures saved to', OUT_DIR)
