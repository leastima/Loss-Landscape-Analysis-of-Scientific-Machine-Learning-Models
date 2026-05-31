#!/usr/bin/env python3
"""
analyze_k_selection.py
======================
For beta=(10,30,50), seed=(0,1,2), k=(20,40,60,80,100):

  Panel A: f_top (g_total → Q_total) vs epoch, one curve per k
  Panel B: Overlap stability vs k — std of overlap(t1=100, t2) curve
  Panel C: Hessian eigenvalue distribution (ritz_eigs) at epoch 0,100,300
  Panel D: Cumulative eigenvalue coverage (how much variance top-k explains)

Output: output/k_selection/  (one combined PNG per beta, plus a summary PNG)
"""

import os, glob, warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'font.size': 10, 'font.family': 'serif'})

# ── Config ─────────────────────────────────────────────────────────────────
BETAS     = [10, 30, 50]
SEEDS     = [0, 1, 2]
K_VALUES  = [20, 40, 60, 80, 100]
BASE      = 'output/ftop_dense'
OUT_DIR   = 'output/k_selection'
T1_STAB   = 100   # reference epoch for stability analysis

K_COLORS = {20: '#1f77b4', 40: '#ff7f0e', 60: '#2ca02c',
            80: '#d62728', 100: '#9467bd'}
SEED_ALPHA = [1.0, 0.55, 0.3]

os.makedirs(OUT_DIR, exist_ok=True)


# ── Helpers ────────────────────────────────────────────────────────────────
def load_snaps(beta, seed):
    d = f'{BASE}/convection_beta_{float(beta)}_seed{seed}_original'
    snaps = sorted(glob.glob(f'{d}/snap_e*.npz'))
    epochs, losses, Qs, eigs_all = [], [], [], []
    for sp in snaps:
        data = np.load(sp, allow_pickle=True)
        Q = data['ritz_vecs_qr'].astype(np.float64)
        if not np.all(np.isfinite(Q)):
            continue
        epochs.append(int(data['epoch']))
        losses.append(float(data['losses'][0]))
        Qs.append(Q)
        eigs_all.append(np.abs(data['ritz_eigs'].astype(np.float64)))
    return np.array(epochs), np.array(losses), Qs, eigs_all


def ftop_from_snap(beta, seed):
    """
    Compute f_top(g_total, Q_total, k) for k in K_VALUES at every epoch,
    using saved ritz_vecs_qr and ftop_vals from snap files.
    For k values in ftop_vals, read directly; for others, read from ritz_vecs_qr
    + load model gradient.
    Returns: dict k -> array(T,)  and  epochs array(T,)
    """
    import sys, json, torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict

    d = f'{BASE}/convection_beta_{float(beta)}_seed{seed}_original'
    snaps = sorted(glob.glob(f'{d}/snap_e*.npz'))
    if not snaps:
        return None, None

    # setup data (same as training)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    set_random_seed(0)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=10000, device='cpu')

    epochs = []
    ft = {k: [] for k in K_VALUES}

    for sp in snaps:
        data = np.load(sp, allow_pickle=True)
        ep   = int(data['epoch'])
        Q    = data['ritz_vecs_qr'].astype(np.float64)  # (P, n_ritz)
        if not np.all(np.isfinite(Q)):
            continue

        # Check if ftop_vals already covers what we need
        k_list   = list(data['k_list'])
        fvals    = data['ftop_vals']
        existing = {int(k_list[i]): float(fvals[i]) for i in range(len(k_list))}

        # load model to compute gradient if needed
        mf = os.path.join(d, f'model_e{ep:04d}.pt')
        g_total = None
        if os.path.exists(mf):
            model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4)
            model.load_state_dict(torch.load(mf, map_location='cpu'))
            model.eval()
            model.zero_grad()
            xr = x[0].detach().requires_grad_(True)
            tr = t[0].detach().requires_grad_(True)
            out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
            lr, lb, li = loss_func((xr, x[1], x[2], x[3]),
                                   (tr, t[1], t[2], t[3]), out)
            (lr + lb + li).backward()
            g_total = np.concatenate([
                p.grad.detach().numpy().flatten() if p.grad is not None
                else np.zeros(p.numel())
                for p in model.parameters()
            ]).astype(np.float64)
            model.zero_grad()
            del model

        epochs.append(ep)
        g2 = float(np.dot(g_total, g_total)) if g_total is not None else None
        for k in K_VALUES:
            if k in existing and g_total is None:
                ft[k].append(existing[k])
            elif g_total is not None and g2 > 1e-30:
                k_eff = min(k, Q.shape[1])
                p = Q[:, :k_eff].T @ g_total
                ft[k].append(float(min(np.dot(p, p) / g2, 1.0)))
            else:
                ft[k].append(np.nan)

        print(f'  β={beta} s={seed} ep={ep}', flush=True)

    return np.array(epochs), {k: np.array(v) for k, v in ft.items()}


def subspace_overlap(Q1, Q2, k):
    k_eff = min(k, Q1.shape[1], Q2.shape[1])
    A = Q1[:, :k_eff].T @ Q2[:, :k_eff]
    v = float(np.sum(A**2)) / k_eff
    return v if np.isfinite(v) else np.nan


def overlap_from_t1(Qs, epochs, t1_target, k):
    t1_idx = min(range(len(epochs)), key=lambda i: abs(epochs[i]-t1_target))
    Q1 = Qs[t1_idx]
    return epochs[t1_idx:], np.array([
        subspace_overlap(Q1, Qs[i], k) for i in range(t1_idx, len(epochs))
    ])


# ── Per-beta combined figure ───────────────────────────────────────────────
def make_beta_figure(beta):
    print(f'\n[beta={beta}]', flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f'Convection β={beta}, num_res=10000  |  k-selection analysis',
                 fontsize=12)

    ax_ft   = axes[0, 0]   # f_top vs epoch
    ax_stab = axes[0, 1]   # stability vs k
    ax_eig  = axes[1, 0]   # eigenvalue spectrum
    ax_cum  = axes[1, 1]   # cumulative coverage

    stab_means = {k: [] for k in K_VALUES}
    stab_stds  = {k: [] for k in K_VALUES}

    all_eigs_by_epoch = {0: [], 100: [], 300: []}

    for si, seed in enumerate(SEEDS):
        epochs, losses, Qs, eigs_all = load_snaps(beta, seed)
        alpha = SEED_ALPHA[si]

        # ── (a) f_top from snap ftop_vals (use existing k values) ──────────
        # Use ftop_vals for the k values that exist; supplement from model files
        d = f'{BASE}/convection_beta_{float(beta)}_seed{seed}_original'
        snap_files = sorted(glob.glob(f'{d}/snap_e*.npz'))
        ep_arr, k_list_ex, ft_dict = [], None, {}
        for sp in snap_files:
            data = np.load(sp, allow_pickle=True)
            Q = data['ritz_vecs_qr'].astype(np.float64)
            if not np.all(np.isfinite(Q)):
                continue
            ep_arr.append(int(data['epoch']))
            kl = [int(x) for x in data['k_list']]
            fv = list(data['ftop_vals'])
            if k_list_ex is None:
                k_list_ex = kl
                ft_dict = {k: [] for k in K_VALUES}
            # For each desired k, find nearest available k or use Q directly
            for k in K_VALUES:
                if k in kl:
                    ft_dict[k].append(fv[kl.index(k)])
                else:
                    # find nearest available k and use its value
                    nearest = min(kl, key=lambda x: abs(x-k))
                    ft_dict[k].append(fv[kl.index(nearest)])

        ep_arr = np.array(ep_arr)
        for k in K_VALUES:
            ax_ft.plot(ep_arr, ft_dict[k],
                       color=K_COLORS[k], lw=1.2, alpha=alpha,
                       label=f'k={k}' if si == 0 else '_')

        # ── (b) stability: std of overlap(t1=100, t2) ──────────────────────
        for k in K_VALUES:
            ep_t2, ovs = overlap_from_t1(Qs, epochs, T1_STAB, k)
            tail = ovs[1:]   # skip the t1 point itself
            stab_stds[k].append(np.nanstd(tail))
            stab_means[k].append(np.nanmean(tail))

        # ── collect eigenvalues at specific epochs ──────────────────────────
        for target_ep in [0, 100, 300]:
            idx = min(range(len(epochs)), key=lambda i: abs(epochs[i]-target_ep))
            all_eigs_by_epoch[target_ep].extend(eigs_all[idx].tolist())

    # ── draw (a) f_top ──────────────────────────────────────────────────────
    ax_ft.set_xlabel('Epoch')
    ax_ft.set_ylabel(r'$f_{\rm top}$  (g_total → Q_total)')
    ax_ft.set_title('(a) f_top vs epoch')
    ax_ft.set_ylim(-0.05, 1.05)
    handles = [plt.Line2D([0],[0], color=K_COLORS[k], lw=1.8, label=f'k={k}')
               for k in K_VALUES]
    ax_ft.legend(handles=handles, fontsize=9, ncol=2)
    ax_ft.grid(True, alpha=0.3)

    # ── draw (b) stability ─────────────────────────────────────────────────
    mean_stds = [np.mean(stab_stds[k]) for k in K_VALUES]
    mean_means = [np.mean(stab_means[k]) for k in K_VALUES]
    ax_stab.plot(K_VALUES, mean_stds,  'o-', color='#d62728', lw=2, label='std (oscillation)')
    ax_stab.plot(K_VALUES, mean_means, 's--', color='#1f77b4', lw=2, label='mean level')
    ax_stab.set_xlabel('k')
    ax_stab.set_ylabel('Overlap (from t₁=100)')
    ax_stab.set_title(f'(b) Stability vs k  (t₁={T1_STAB})')
    ax_stab.set_xticks(K_VALUES)
    ax_stab.legend(fontsize=9)
    ax_stab.grid(True, alpha=0.3)
    # mark best k (lowest std)
    best_k = K_VALUES[int(np.argmin(mean_stds))]
    ax_stab.axvline(best_k, color='gray', ls=':', lw=1.5,
                    label=f'best k={best_k}')
    ax_stab.legend(fontsize=9)

    # ── draw (c) eigenvalue distribution ──────────────────────────────────
    ep_colors = {0: '#1f77b4', 100: '#d62728', 300: '#2ca02c'}
    for target_ep, eigs in all_eigs_by_epoch.items():
        eigs = np.array(eigs)
        eigs = eigs[eigs > 1e-10]
        if len(eigs) == 0:
            continue
        log_eigs = np.log10(eigs)
        bins = np.linspace(log_eigs.min()-0.5, log_eigs.max()+0.5, 40)
        ax_eig.hist(log_eigs, bins=bins, alpha=0.5,
                    color=ep_colors[target_ep], label=f'epoch {target_ep}')
    ax_eig.set_xlabel('log₁₀|eigenvalue|')
    ax_eig.set_ylabel('Count')
    ax_eig.set_title('(c) Hessian eigenvalue distribution')
    ax_eig.legend(fontsize=9)
    ax_eig.grid(True, alpha=0.3)

    # ── draw (d) cumulative eigenvalue coverage ───────────────────────────
    # Use epoch=100 (seed avg) as representative
    idx100 = min(range(len(epochs)), key=lambda i: abs(epochs[i]-100))
    all_eigs_100 = []
    for seed in SEEDS:
        epochs2, _, _, eigs_all2 = load_snaps(beta, seed)
        idx2 = min(range(len(epochs2)), key=lambda i: abs(epochs2[i]-100))
        all_eigs_100.append(np.sort(np.abs(eigs_all2[idx2]))[::-1])

    for si, eigs in enumerate(all_eigs_100):
        cum = np.cumsum(eigs) / (np.sum(eigs) + 1e-30)
        ax_cum.plot(range(1, len(cum)+1), cum,
                    color=['#1f77b4','#d62728','#2ca02c'][si],
                    alpha=0.7, lw=1.5, label=f'seed {si}')
    for k in K_VALUES:
        ax_cum.axvline(k, color=K_COLORS[k], ls=':', lw=1.2,
                       label=f'k={k}')
    ax_cum.set_xlabel('Number of top eigenvalues (k)')
    ax_cum.set_ylabel('Cumulative |eigenvalue| fraction')
    ax_cum.set_title('(d) Eigenvalue cumulative coverage (epoch≈100)')
    ax_cum.legend(fontsize=7, ncol=3)
    ax_cum.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, f'k_selection_beta{beta}.png')
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'  Saved → {path}', flush=True)
    return best_k, mean_stds, mean_means


# ── Summary figure: stability vs k across all betas ────────────────────────
def make_summary(results):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle('k-selection: Overlap stability across β  (t₁=100, seeds avg)',
                 fontsize=12)
    beta_colors = {10: '#1f77b4', 30: '#d62728', 50: '#2ca02c'}

    for beta, (best_k, stds, means) in results.items():
        c = beta_colors[beta]
        ax1.plot(K_VALUES, stds,  'o-', color=c, lw=2, label=f'β={beta}')
        ax2.plot(K_VALUES, means, 's-', color=c, lw=2, label=f'β={beta}')

    ax1.set_xlabel('k'); ax1.set_ylabel('Std of overlap(t₁=100)')
    ax1.set_title('(a) Oscillation strength vs k  (lower = more stable)')
    ax1.set_xticks(K_VALUES); ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('k'); ax2.set_ylabel('Mean overlap(t₁=100)')
    ax2.set_title('(b) Mean overlap level vs k')
    ax2.set_xticks(K_VALUES); ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, 'k_selection_summary.png')
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'\nSummary saved → {path}')


# ── Main ───────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    results = {}
    for beta in BETAS:
        best_k, stds, means = make_beta_figure(beta)
        results[beta] = (best_k, stds, means)
        print(f'  beta={beta}: best k={best_k}  (stds={[f"{s:.3f}" for s in stds]})')
    make_summary(results)
    print('\nAll done.')
