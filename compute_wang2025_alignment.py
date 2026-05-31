#!/usr/bin/env python3
"""
compute_wang2025_alignment.py
==============================
Wang et al., "Gradient Alignment in Physics-informed Neural Networks: A
Second-Order Optimization Perspective" (arXiv:2502.00604):
https://arxiv.org/abs/2502.00604

**What the paper logs (全程)**  
- *Intra-step* alignment at step k:  A_intra^k = A(g_1^k, …, g_n^k)   (Eq. 3.3)  
- *Inter-step* alignment:             A_inter^k = A(g^{k-1}, g^k)       (Eq. 3.4)  
Both are evaluated **throughout training** (e.g. their Fig. 2, 5).

**What we can do with this repo’s checkpoints (结尾)**  
After `--keep-last-only`, we only keep the **final** weights `model_e0500.pt`.  
We therefore compute **one** intra-step score at the **terminal** parameters θ_T:

    A_terminal = A(∇L_pde, ∇L_bc, ∇L_ic)

using **Definition 1** (Eq. 3.1) with n=3:

    A(v_1,…,v_n) = 2 * || (1/n) * Σ_i v_i/||v_i|| ||^2 - 1   ∈ [-1, 1]

This matches jaxpi / the paper’s *formula* for intra-step conflict among loss
terms, but **not** the full training *trajectory*. Inter-step A(g^{k-1},g^k)
would require saved previous-step gradients or checkpoints — we do not keep them.

**Outputs** (same β × arch grid as run_phase_arch.py, seeds 0–2 averaged):
  output/arch_width/wang2025_alignment_width.csv
  output/arch_depth/wang2025_alignment_depth.csv
  output/arch_width/phase_plot_wang2025_width.pdf  (+ .png)
  output/arch_depth/phase_plot_wang2025_depth.pdf   (+ .png)

Usage
-----
  python compute_wang2025_alignment.py
  python compute_wang2025_alignment.py --plot-only
"""

import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma

import compute_grad_cosine as cg

ROOT = cg.ROOT
BETAS = cg.BETAS_ORIG
NUM_RES = cg.NUM_RES
SEEDS = cg.SEEDS
WIDTH_VALS = cg.WIDTH_VALS
DEPTH_VALS = cg.DEPTH_VALS
OUT_BASE_WIDTH = cg.OUT_BASE_WIDTH
OUT_BASE_DEPTH = cg.OUT_BASE_DEPTH


def wang_alignment_score(*vectors):
    """
    Eq. (3.1), arXiv:2502.00604: A(v_1,…,v_n) = 2||mean_i (v_i/||v_i||)||^2 - 1.
    For n=2 this equals cosine similarity (Prop. 1).
    """
    n = len(vectors)
    normed = []
    for v in vectors:
        v = np.asarray(v, dtype=np.float64).ravel()
        nv = float(np.linalg.norm(v))
        if nv < 1e-30:
            return np.nan
        normed.append(v / nv)
    mean_u = np.mean(np.stack(normed, axis=0), axis=0)
    return float(2.0 * np.dot(mean_u, mean_u) - 1.0)


def run_dir(mode, beta, arch_val, seed):
    return cg.run_dir(mode, beta, arch_val, seed)


def model_path(mode, beta, arch_val, seed):
    return cg.model_path(mode, beta, arch_val, seed)


def compute_one_run(mode, beta, arch_val, seed):
    mp = model_path(mode, beta, arch_val, seed)
    rd = run_dir(mode, beta, arch_val, seed)
    mz = os.path.join(rd, 'run_metrics.npz')
    if not os.path.exists(mp) or not os.path.exists(mz):
        return None
    try:
        torch, PINN, *_ = cg._imports()
        hd = arch_val if mode == 'width' else cg.FIXED_HIDDEN_DIM
        nl = cg.FIXED_NUM_LAYERS if mode == 'width' else arch_val
        model = PINN(in_dim=2, hidden_dim=hd, out_dim=1, num_layer=nl).to(cg.DEVICE)
        model.load_state_dict(torch.load(mp, map_location=cg.DEVICE))
        x, t, loss_func = cg._setup_data('convection', float(beta), NUM_RES)
        gp = cg._grad_for_comp(model, x, t, loss_func, 'pde')
        gb = cg._grad_for_comp(model, x, t, loss_func, 'bc')
        gi = cg._grad_for_comp(model, x, t, loss_func, 'ic')
        A = wang_alignment_score(gp, gb, gi)
        m = np.load(mz, allow_pickle=True)
        return {
            'A_intra_terminal': A,
            'train_loss': float(m['train_loss_total']),
            'test_l2re': float(m['test_l2_rel_error']),
        }
    except Exception as e:
        print(f'  [WARN] {mode} β={beta} arch={arch_val} seed={seed}: {e}', flush=True)
        return None


def collect_aggregate(mode, betas, arch_vals, seeds):
    rows = []
    for beta in betas:
        for av in arch_vals:
            per_seed = []
            for seed in seeds:
                print(f'  [{mode} β={beta} arch={av} seed={seed}] ...', end=' ', flush=True)
                r = compute_one_run(mode, beta, av, seed)
                if r is not None:
                    per_seed.append(r)
                    print('OK', flush=True)
                else:
                    print('skip', flush=True)
            if not per_seed:
                continue
            row = {'beta': beta, 'arch_val': av, 'n_seeds': len(per_seed)}
            for key in per_seed[0]:
                vals = [p[key] for p in per_seed if not np.isnan(p.get(key, np.nan))]
                row[key] = float(np.mean(vals)) if vals else np.nan
            rows.append(row)
    return rows


def _matrix(rows, metric, betas, arch_values):
    Z = np.full((len(betas), len(arch_values)), np.nan)
    for row in rows:
        try:
            bi = betas.index(int(float(row['beta'])))
            ai = arch_values.index(int(float(row['arch_val'])))
        except ValueError:
            continue
        Z[bi, ai] = row.get(metric, np.nan)
    return Z


def plot_phase(rows, mode, out_path):
    arch_values = WIDTH_VALS if mode == 'width' else DEPTH_VALS
    y_label = 'hidden_dim (width)' if mode == 'width' else 'num_layers (depth)'

    specs = [
        ('train_loss', 'Training loss (final)', 'viridis_r', False),
        ('test_l2re', 'Test L2 rel. error (final)', 'viridis_r', False),
        ('A_intra_terminal',
         r'$\mathcal{A}_{\mathrm{intra}}$ at final $\theta$ (Wang et al. Eq. 3.1, n=3)',
         'RdBu_r', True),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (metric, title, cmap_name, diverging) in zip(axes, specs):
        Z = _matrix(rows, metric, BETAS, arch_values)
        Zp = Z.T
        Zm = ma.masked_invalid(Zp)
        if diverging:
            vabs = max(abs(np.nanmin(Zp)), abs(np.nanmax(Zp)), 0.05)
            vmin, vmax = -vabs, vabs
        else:
            vmin = float(np.nanmin(Zp)) if not np.all(np.isnan(Zp)) else 0
            vmax = float(np.nanmax(Zp)) if not np.all(np.isnan(Zp)) else 1

        im = ax.imshow(Zm, aspect='auto', origin='lower', cmap=cmap_name,
                       vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(BETAS)))
        ax.set_xticklabels([str(b) for b in BETAS])
        ax.set_yticks(range(len(arch_values)))
        ax.set_yticklabels([str(v) for v in arch_values])
        ax.set_xlabel('β')
        ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=9)
        plt.colorbar(im, ax=ax, pad=0.02)
        for ai in range(len(arch_values)):
            for bi in range(len(BETAS)):
                val = Zp[ai, bi]
                if not np.isnan(val):
                    mid = (vmin + vmax) / 2
                    ax.text(bi, ai, f'{val:.3f}', ha='center', va='center',
                            fontsize=7,
                            color='white' if abs(val - mid) > (vmax - vmin) * 0.25
                            else 'black')

    fig.suptitle(
        f'Wang et al. 2025 intra-step alignment (terminal checkpoint only)\n'
        f'{mode} sweep  β∈{BETAS}  num_res={NUM_RES}  seeds={SEEDS}  '
        f'(paper logs this each step; we have final θ only)',
        fontsize=10, y=1.06)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT] → {out_path}', flush=True)


def write_csv(rows, path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'[CSV] → {path}', flush=True)


def load_csv(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            d = {}
            for k, v in row.items():
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = v
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()

    if args.plot_only:
        for mode, base in [('width', OUT_BASE_WIDTH), ('depth', OUT_BASE_DEPTH)]:
            rows = load_csv(os.path.join(base, f'wang2025_alignment_{mode}.csv'))
            if rows:
                for ext in ('pdf', 'png'):
                    plot_phase(rows, mode,
                               os.path.join(base, f'phase_plot_wang2025_{mode}.{ext}'))
        return

    print('\n=== WIDTH ===', flush=True)
    rw = collect_aggregate('width', BETAS, WIDTH_VALS, SEEDS)
    write_csv(rw, os.path.join(OUT_BASE_WIDTH, 'wang2025_alignment_width.csv'))
    for ext in ('pdf', 'png'):
        plot_phase(rw, 'width',
                   os.path.join(OUT_BASE_WIDTH, f'phase_plot_wang2025_width.{ext}'))

    print('\n=== DEPTH ===', flush=True)
    rd = collect_aggregate('depth', BETAS, DEPTH_VALS, SEEDS)
    write_csv(rd, os.path.join(OUT_BASE_DEPTH, 'wang2025_alignment_depth.csv'))
    for ext in ('pdf', 'png'):
        plot_phase(rd, 'depth',
                   os.path.join(OUT_BASE_DEPTH, f'phase_plot_wang2025_depth.{ext}'))


if __name__ == '__main__':
    main()
