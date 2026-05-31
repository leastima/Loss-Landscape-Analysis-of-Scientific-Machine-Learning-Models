#!/usr/bin/env python3
"""
Faithful reproduction of Figures 1-3 from
"Gradient Descent Happens in a Tiny Subspace" (Gur-Ari, Roberts & Dyer, 2018).

Training protocol
-----------------
  PDE  : Convection (beta=PDE_BETA, Nf=NUM_RES)
  Model: 4-layer PINN, hidden=50
  Opt  : L-BFGS  lr=1.0, history=100, max_iter=20
  Total: TOTAL_EPOCHS epochs

At each checkpoint epoch we compute (total-loss Hessian only):
  - SLQ spectral density  (NUM_SLQ_RUNS x NUM_SLQ_ITER Lanczos)
  - top-k eigenvectors    (k = TOP_K)
  - f_top(k) for k=1..TOP_K

Outputs saved to OUT_DIR:
  data/checkpoint_NNNN.npz
  fig1_density_evolution.pdf
  fig2_ftop_trajectory.pdf
  fig3_subspace_stability.pdf
  fig1_3_panel.pdf
"""

import os, sys, json, time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import (get_pde, get_data, set_random_seed, predict, get_opt)
from src.pyhessian import hessian

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
PDE_BETA     = 50
NUM_RES      = 10000
SEED         = 42
TOTAL_EPOCHS = 1000
CHECKPOINTS  = [0, 200, 400, 600, 800, 1000]

TOP_K        = 50
NUM_SLQ_RUNS = 3     # SLQ runs (3 x 100 = 300 Rademacher samples)
NUM_SLQ_ITER = 100   # Lanczos iters per run

SIGMA_SQ     = 5e-5
NUM_GRID     = 2000  # density grid points (vectorised KDE, fast enough)
Y_CUTOFF     = 1e-10
LINTHRESH    = 1.0

FONT_SIZE    = 12
OUT_DIR      = 'output/stratification/paper_repro'
DATA_DIR     = os.path.join(OUT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

mpl.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})

# MPS lacks linalg_eig; keep CPU
device = 'cpu'
print(f'Device: {device}')

# --------------------------------------------------------------------------
# Data / model setup
# --------------------------------------------------------------------------
set_random_seed(SEED)
x_range, t_range, loss_func, _, _ = get_pde(
    'convection', json.dumps({'beta': PDE_BETA}), 'mse')
x, t, _ = get_data(x_range, t_range, 257, 101,
                   random=True, num_res_samples=NUM_RES, device=device)

model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(device)
opt_cfg   = {'lr': 1.0, 'history_size': 100, 'max_iter': 20}
optimizer = get_opt('lbfgs', opt_cfg, model.parameters())
print(f'Parameters: {sum(p.numel() for p in model.parameters())}')


def total_loss_val(mdl):
    # Re-create x_res as a fresh leaf with requires_grad=True each call.
    # pyhessian's create_graph=True may leave x[0] tied to a freed graph,
    # making it appear to have no grad_fn; detach+re-attach avoids this.
    x_res_fresh = x[0].detach().requires_grad_(True)
    x_fresh = (x_res_fresh, x[1], x[2], x[3])
    preds = predict(x_fresh, t, mdl)
    lr, lb, li = loss_func(x_fresh, t, preds)
    return lr + lb + li


# --------------------------------------------------------------------------
# Vectorised Gaussian KDE  (matches notebook's generate_density)
# --------------------------------------------------------------------------
def generate_density(eigenvalues, weights):
    """
    eigenvalues, weights : ndarray shape (num_runs, num_iter)
    Returns (dens, grid)  both shape (NUM_GRID,)
    """
    eigenvalues = np.asarray(eigenvalues).real.astype(np.float64)
    weights     = np.asarray(weights).real.astype(np.float64)
    nr, ne = eigenvalues.shape

    lmax = np.mean(np.max(eigenvalues, axis=1)) + 1e-3
    lmin = np.mean(np.min(eigenvalues, axis=1)) - 1e-3
    grid = np.linspace(lmin, lmax, NUM_GRID)
    dl   = (lmax - lmin) / max(NUM_GRID - 1, 1)
    sigma = SIGMA_SQ * max(1.0, lmax - lmin)

    # grid (G,1,1) - eigenvalues (1, nr, ne) -> (G, nr, ne)
    diff  = grid[:, None, None] - eigenvalues[None, :, :]
    gauss = np.exp(-diff**2 / (2.0 * sigma)) / np.sqrt(2.0 * np.pi * sigma)
    dens  = np.mean(np.sum(gauss * weights[None, :, :], axis=2), axis=1)
    tot   = np.sum(dens) * dl
    if tot > 0:
        dens /= tot
    return dens, grid


# --------------------------------------------------------------------------
# Single Hessian object: SLQ density + top-k eigenvectors
# --------------------------------------------------------------------------
def snapshot_hessian(mdl, k=TOP_K):
    """One pyhessian instance -> SLQ density AND top-k eigenvectors."""
    h = hessian(mdl, predict, loss_func, data=(x, t),
                loss_comp=None, device=device)

    # SLQ spectral density
    print(f'    SLQ density ({NUM_SLQ_RUNS} runs x {NUM_SLQ_ITER} iter)...', flush=True)
    el, wl = h.density(num_iter=NUM_SLQ_ITER, num_run=NUM_SLQ_RUNS)
    e = np.concatenate([np.asarray(r).flatten() for r in el])
    w = np.concatenate([np.asarray(r).flatten() for r in wl])
    if np.iscomplexobj(e): e = e.real
    if np.iscomplexobj(w): w = w.real
    e_mat = e.reshape(NUM_SLQ_RUNS, -1)
    w_mat = w.reshape(NUM_SLQ_RUNS, -1)

    # Top-k eigenvectors (reuse same h object -> saves one HVP setup)
    print(f'    top-{k} eigenvectors...', flush=True)
    eigenvalues, eigenvectors, _ = h.eigenvalues(top_n=k)
    V = np.stack([np.concatenate([v.flatten() for v in ev])
                  for ev in eigenvectors], axis=1)
    V = np.where(np.isfinite(V), V.astype(np.float64), 0.0)
    Q, _ = np.linalg.qr(V, mode='reduced')
    eigenvalues_arr = np.array([float(ev) for ev in eigenvalues])

    return e_mat, w_mat, eigenvalues_arr, Q


# --------------------------------------------------------------------------
# Gradient + f_top curve
# --------------------------------------------------------------------------
def get_gradient(mdl):
    mdl.zero_grad()
    loss = total_loss_val(mdl)
    params = [p for p in mdl.parameters() if p.requires_grad]
    grads  = torch.autograd.grad(loss, params,
                                  create_graph=False, allow_unused=True)
    g = np.concatenate(
        [(gi.detach().cpu().numpy().flatten()
          if gi is not None else np.zeros(p.numel()))
         for gi, p in zip(grads, params)])
    return np.where(np.isfinite(g), g, 0.0)


def compute_ftop_curve(V, g):
    V = np.where(np.isfinite(V), V.astype(np.float64), 0.0)
    g = np.where(np.isfinite(g), g.astype(np.float64), 0.0)
    with np.errstate(all='ignore'):
        projs = V.T @ g
    projs = np.where(np.isfinite(projs), projs, 0.0)
    gn2   = np.dot(g, g) + 1e-30
    return np.minimum(np.cumsum(projs**2) / gn2, 1.0)


# --------------------------------------------------------------------------
# Snapshot function
# --------------------------------------------------------------------------
def snapshot(ep):
    print(f'\n  [snapshot epoch={ep}]', flush=True)
    e_mat, w_mat, eigenvals, V = snapshot_hessian(model)
    dens, grid = generate_density(e_mat, w_mat)

    print(f'    gradient + f_top...', flush=True)
    g    = get_gradient(model)
    ftop = compute_ftop_curve(V, g)

    with torch.no_grad():
        lv = float(total_loss_val(model).item())

    data = dict(epoch=ep,
                loss=lv,
                density=dens, grid=grid,
                eigen_raw=e_mat, weight_raw=w_mat,
                eigenvalues=eigenvals, eigenvectors=V,
                ftop=ftop,
                gradient_norm=float(np.linalg.norm(g)))
    np.savez(os.path.join(DATA_DIR, f'checkpoint_{ep:04d}.npz'), **data)
    ckpt_data[ep] = data
    print(f'    => loss={lv:.4e}  ||g||={data["gradient_norm"]:.3e}'
          f'  f_top(1)={ftop[0]:.3f}  f_top(5)={ftop[4]:.3f}'
          f'  f_top(50)={ftop[49]:.3f}'
          f'  elapsed={time.time()-t0:.1f}s', flush=True)


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
ckpt_data       = {}
loss_log        = []
CHECKPOINTS_SET = set(CHECKPOINTS)

print(f'\n=== Training  beta={PDE_BETA}  Nf={NUM_RES}  SEED={SEED} ===', flush=True)
t0 = time.time()

if 0 in CHECKPOINTS_SET:
    snapshot(0)

for ep in range(1, TOTAL_EPOCHS + 1):
    def closure():
        optimizer.zero_grad()
        loss = total_loss_val(model)
        loss.backward()
        return loss
    optimizer.step(closure)

    if ep % 100 == 0:
        with torch.no_grad():
            lv = float(total_loss_val(model).item())
        loss_log.append((ep, lv))
        print(f'  epoch {ep:4d}/{TOTAL_EPOCHS}  loss={lv:.4e}  '
              f'elapsed={time.time()-t0:.1f}s', flush=True)

    if ep in CHECKPOINTS_SET:
        snapshot(ep)

np.save(os.path.join(DATA_DIR, 'loss_log.npy'), np.array(loss_log))
print(f'\nTraining done in {time.time()-t0:.1f}s', flush=True)


# --------------------------------------------------------------------------
# Plotting helpers
# --------------------------------------------------------------------------
checkpoints_present = sorted(ckpt_data.keys())
T      = len(checkpoints_present)
K_VALS = np.arange(1, TOP_K + 1)
K_SHOW = [1, 2, 5, 10, 20, 50]

cmap_ckpt = plt.cm.plasma(np.linspace(0.1, 0.9, T))
k_colors  = plt.cm.Blues(np.linspace(0.3, 1.0, len(K_SHOW)))
labels    = ['Before' if ep == 0 else str(ep) for ep in checkpoints_present]


# --------------------------------------------------------------------------
# Figure 1 - Spectral density evolution
# --------------------------------------------------------------------------
print('\n-- Plotting Figure 1 --', flush=True)
fig1, ax1 = plt.subplots(figsize=(7, 4.5))

for ti, ep in enumerate(checkpoints_present):
    d    = ckpt_data[ep]
    lbl  = 'Before training' if ep == 0 else f'Epoch {ep}'
    ax1.semilogy(d['grid'],
                 np.where(d['density'] >= Y_CUTOFF, d['density'], np.nan),
                 color=cmap_ckpt[ti], lw=1.8, label=lbl)

ax1.set_xscale('symlog', linthresh=LINTHRESH)
ax1.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
ax1.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))
ax1.set_ylim(bottom=Y_CUTOFF)
ax1.axvline(0, color='black', lw=0.5, alpha=0.4)
ax1.grid(True, which='both', alpha=0.2)
ax1.set_xlabel('Eigenvalue', fontsize=FONT_SIZE)
ax1.set_ylabel('Density', fontsize=FONT_SIZE)
ax1.set_title(f'Figure 1 - Hessian Spectral Density (beta={PDE_BETA}, Nf={NUM_RES})',
              fontsize=FONT_SIZE)
ax1.legend(fontsize=FONT_SIZE - 2, loc='upper left')
fig1.tight_layout()
fig1.savefig(os.path.join(OUT_DIR, 'fig1_density_evolution.pdf'), bbox_inches='tight')
plt.close(fig1)
print('  Saved fig1_density_evolution.pdf', flush=True)


# --------------------------------------------------------------------------
# Figure 2 - f_top(k) trajectory
# --------------------------------------------------------------------------
print('-- Plotting Figure 2 --', flush=True)
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(12, 4.5))
epochs_arr = np.array(checkpoints_present)

# (a) f_top(k=fixed) vs epoch
for ki, k in enumerate(K_SHOW):
    traj = [ckpt_data[ep]['ftop'][k - 1] for ep in checkpoints_present]
    ax2a.plot(epochs_arr, traj, color=k_colors[ki], lw=2,
              marker='o', ms=5, label=f'k={k}')
ax2a.set_xlim(epochs_arr[0] - 20, epochs_arr[-1] + 20)
ax2a.set_ylim(0, 1.05)
ax2a.axhline(1.0, color='black', lw=0.5, ls=':', alpha=0.4)
ax2a.set_xlabel('Training epoch', fontsize=FONT_SIZE)
ax2a.set_ylabel('f_top(k)', fontsize=FONT_SIZE)
ax2a.set_title('(a) f_top trajectory (fixed k)', fontsize=FONT_SIZE)
ax2a.legend(fontsize=FONT_SIZE - 2)
ax2a.grid(True, alpha=0.2)

# (b) f_top(k) vs k for each checkpoint
for ti, ep in enumerate(checkpoints_present):
    lbl = 'Before' if ep == 0 else f'Epoch {ep}'
    ax2b.plot(K_VALS, ckpt_data[ep]['ftop'], color=cmap_ckpt[ti], lw=1.8, label=lbl)
ax2b.set_xlim(1, TOP_K)
ax2b.set_ylim(0, 1.05)
ax2b.axhline(1.0, color='black', lw=0.5, ls=':', alpha=0.4)
ax2b.set_xlabel('k (number of top eigenvectors)', fontsize=FONT_SIZE)
ax2b.set_ylabel('f_top(k)', fontsize=FONT_SIZE)
ax2b.set_title('(b) f_top(k) curve at each checkpoint', fontsize=FONT_SIZE)
ax2b.legend(fontsize=FONT_SIZE - 2)
ax2b.grid(True, alpha=0.2)

fig2.suptitle(f'Figure 2 - Gradient in Hessian Subspace (beta={PDE_BETA}, Nf={NUM_RES})',
              fontsize=FONT_SIZE + 1)
fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, 'fig2_ftop_trajectory.pdf'), bbox_inches='tight')
plt.close(fig2)
print('  Saved fig2_ftop_trajectory.pdf', flush=True)


# --------------------------------------------------------------------------
# Figure 3 - Subspace stability T x T heatmap
# --------------------------------------------------------------------------
print('-- Plotting Figure 3 --', flush=True)
K_FIG3    = [1, 5, 10, 20, 50]
n_panels  = len(K_FIG3)
fig3, axes3 = plt.subplots(1, n_panels, figsize=(3.5 * n_panels, 4))

for pi, k in enumerate(K_FIG3):
    ax  = axes3[pi]
    S   = np.zeros((T, T))
    for i, ep_i in enumerate(checkpoints_present):
        Vi = np.where(np.isfinite(ckpt_data[ep_i]['eigenvectors'][:, :k]),
                      ckpt_data[ep_i]['eigenvectors'][:, :k].astype(np.float64), 0.0)
        for j, ep_j in enumerate(checkpoints_present):
            Vj = np.where(np.isfinite(ckpt_data[ep_j]['eigenvectors'][:, :k]),
                          ckpt_data[ep_j]['eigenvectors'][:, :k].astype(np.float64), 0.0)
            with np.errstate(all='ignore'):
                M = Vi.T @ Vj
            M = np.where(np.isfinite(M), M, 0.0)
            S[i, j] = float(np.linalg.norm(M, 'fro')**2) / k

    im = ax.imshow(S, vmin=0, vmax=1, cmap='viridis', aspect='auto')
    ax.set_xticks(range(T))
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=FONT_SIZE - 3)
    ax.set_yticks(range(T))
    ax.set_yticklabels(labels, fontsize=FONT_SIZE - 3)
    ax.set_title(f'k={k}', fontsize=FONT_SIZE)
    for i in range(T):
        for j in range(T):
            ax.text(j, i, f'{S[i,j]:.2f}', ha='center', va='center',
                    fontsize=6, color='white' if S[i, j] < 0.6 else 'black')

plt.colorbar(im, ax=axes3, shrink=0.7, label='S(k)')
fig3.suptitle(
    f'Figure 3 - Subspace Stability S(k)  (beta={PDE_BETA}, Nf={NUM_RES})\n'
    r'S(k) = (1/k) ||V_i^k^T V_j^k||_F^2  between all checkpoint pairs',
    fontsize=FONT_SIZE + 1)
fig3.tight_layout(rect=[0, 0, 0.92, 0.92])
fig3.savefig(os.path.join(OUT_DIR, 'fig3_subspace_stability.pdf'), bbox_inches='tight')
plt.close(fig3)
print('  Saved fig3_subspace_stability.pdf', flush=True)


# --------------------------------------------------------------------------
# Combined 1-row panel
# --------------------------------------------------------------------------
print('-- Plotting combined panel --', flush=True)
fig_ov, (ax_d, ax_f, ax_s) = plt.subplots(1, 3, figsize=(16, 4.5))

for ti, ep in enumerate(checkpoints_present):
    d   = ckpt_data[ep]
    lbl = 'Before' if ep == 0 else f'Epoch {ep}'
    ax_d.semilogy(d['grid'],
                  np.where(d['density'] >= Y_CUTOFF, d['density'], np.nan),
                  color=cmap_ckpt[ti], lw=1.8, label=lbl)
ax_d.set_xscale('symlog', linthresh=LINTHRESH)
ax_d.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
ax_d.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))
ax_d.set_ylim(bottom=Y_CUTOFF)
ax_d.axvline(0, color='black', lw=0.5, alpha=0.4)
ax_d.grid(True, which='both', alpha=0.2)
ax_d.set_xlabel('Eigenvalue')
ax_d.set_ylabel('Density')
ax_d.set_title('(a) Spectral density evolution')
ax_d.legend(fontsize=8)

for ki, k in enumerate(K_SHOW):
    traj = [ckpt_data[ep]['ftop'][k - 1] for ep in checkpoints_present]
    ax_f.plot(epochs_arr, traj, color=k_colors[ki], lw=2, marker='o', ms=5,
              label=f'k={k}')
ax_f.set_ylim(0, 1.05)
ax_f.axhline(1.0, color='black', lw=0.5, ls=':')
ax_f.set_xlabel('Epoch')
ax_f.set_ylabel('f_top(k)')
ax_f.set_title('(b) Gradient in top-k subspace')
ax_f.legend(fontsize=8)
ax_f.grid(True, alpha=0.2)

k_s = 5
S5  = np.zeros((T, T))
for i, ep_i in enumerate(checkpoints_present):
    Vi = np.where(np.isfinite(ckpt_data[ep_i]['eigenvectors'][:, :k_s]),
                  ckpt_data[ep_i]['eigenvectors'][:, :k_s].astype(np.float64), 0.0)
    for j, ep_j in enumerate(checkpoints_present):
        Vj = np.where(np.isfinite(ckpt_data[ep_j]['eigenvectors'][:, :k_s]),
                      ckpt_data[ep_j]['eigenvectors'][:, :k_s].astype(np.float64), 0.0)
        with np.errstate(all='ignore'):
            M = Vi.T @ Vj
        M = np.where(np.isfinite(M), M, 0.0)
        S5[i, j] = float(np.linalg.norm(M, 'fro')**2) / k_s
im_s = ax_s.imshow(S5, vmin=0, vmax=1, cmap='viridis', aspect='auto')
ax_s.set_xticks(range(T))
ax_s.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
ax_s.set_yticks(range(T))
ax_s.set_yticklabels(labels, fontsize=8)
ax_s.set_title(f'(c) Subspace stability (k={k_s})')
for i in range(T):
    for j in range(T):
        ax_s.text(j, i, f'{S5[i,j]:.2f}', ha='center', va='center',
                  fontsize=7, color='white' if S5[i, j] < 0.6 else 'black')
plt.colorbar(im_s, ax=ax_s, shrink=0.8)
fig_ov.suptitle(
    f'PINN Convection beta={PDE_BETA}, Nf={NUM_RES} - Paper Fig 1-3 Reproduction',
    fontsize=FONT_SIZE + 1)
fig_ov.tight_layout()
fig_ov.savefig(os.path.join(OUT_DIR, 'fig1_3_panel.pdf'), bbox_inches='tight')
plt.close(fig_ov)
print('  Saved fig1_3_panel.pdf', flush=True)

print(f'\nAll outputs in {OUT_DIR}', flush=True)
