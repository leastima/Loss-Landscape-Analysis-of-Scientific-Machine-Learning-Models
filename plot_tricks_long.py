#!/usr/bin/env python3
"""
plot_tricks_long.py
===================
Long-run comparison plot (50k Adam + LBFGS chase) for the three "tricks"
the user asked us to extend:

  - ``curriculum`` (β warm-up, δ=0.1 ⇒ 300 segments)
  - ``fourier_x``  (Gaussian FF on x only, σ=(1, 10), mapping=64)
  - ``pikan``      (Chebyshev-KAN, 64×4, deg=5)

For each variant we plot two consecutive bars (per metric): post-Adam and
post-LBFGS.  We also overlay reference horizontals from the existing cell
history (Adam-40k, SOAP, vanilla L-BFGS).
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_one(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        payload = json.load(f)
    if not payload.get('results'):
        return None
    return payload['results'][0]


def main():
    files = {
        'curriculum (δ=0.1)': os.path.join(ROOT, 'output', 'tricks_long',
                                           'curriculum_d0p1.json'),
        'fourier_x':          os.path.join(ROOT, 'output', 'tricks_long',
                                           'fourier_x.json'),
        'pikan':              os.path.join(ROOT, 'output', 'tricks_long',
                                           'pikan.json'),
    }
    rows: list[tuple[str, dict]] = []
    for name, fp in files.items():
        r = _load_one(fp)
        if r is None:
            print(f'  (missing) {name}')
            continue
        rows.append((name, r))

    if not rows:
        raise SystemExit('No long-run results found.')

    print(f'\n{"variant":<22s} {"phase":<8s} {"L_tot":>10s} {"L_pde":>10s} '
          f'{"L_bc":>10s} {"L_ic":>10s} {"test L²RE":>10s} {"wall(s)":>9s}')
    for nm, r in rows:
        print(f'{nm:<22s} {"adam":<8s} {r["train_loss_total"]:>10.3e} '
              f'{r["loss_pde"]:>10.3e} {r["loss_bc"]:>10.3e} {r["loss_ic"]:>10.3e} '
              f'{r["test_l2re"]:>10.4f} {r["wall_s"]:>9.1f}')
        if r.get('test_l2re_lbfgs') is not None:
            print(f'{"":<22s} {"+lbfgs":<8s} {r["train_loss_total_lbfgs"]:>10.3e} '
                  f'{r["loss_pde_lbfgs"]:>10.3e} {r["loss_bc_lbfgs"]:>10.3e} '
                  f'{r["loss_ic_lbfgs"]:>10.3e} {r["test_l2re_lbfgs"]:>10.4f} '
                  f'{r["lbfgs_wall_s"]:>9.1f}')

    # Reference numbers from the existing cell.
    cell = os.path.join(ROOT, 'output', 'exp_conv_d4_midcurve',
                        'convection_beta_30.0_nf5000_w64_d4_seed1')
    refs: dict[str, float] = {}
    for mode in ('adam', 'lbfgs', 'soap'):
        hp = os.path.join(cell, mode, 'history.npz')
        if os.path.isfile(hp):
            z = np.load(hp)
            refs[mode] = float(z['test_l2re'][-1])

    # Plot: 4 panels — train-loss components (log), train-total, test L²RE.
    names = [nm for nm, _ in rows]
    n = len(rows)
    idx = np.arange(n)
    w = 0.4

    L_tot_a = np.array([r['train_loss_total'] for _, r in rows])
    L_tot_b = np.array([r['train_loss_total_lbfgs'] if r.get('train_loss_total_lbfgs')
                        is not None else np.nan for _, r in rows])
    L_pde_a = np.array([r['loss_pde'] for _, r in rows])
    L_pde_b = np.array([r['loss_pde_lbfgs'] if r.get('loss_pde_lbfgs')
                        is not None else np.nan for _, r in rows])
    L_bc_a  = np.array([r['loss_bc']  for _, r in rows])
    L_bc_b  = np.array([r['loss_bc_lbfgs'] if r.get('loss_bc_lbfgs')
                        is not None else np.nan for _, r in rows])
    L_ic_a  = np.array([r['loss_ic']  for _, r in rows])
    L_ic_b  = np.array([r['loss_ic_lbfgs'] if r.get('loss_ic_lbfgs')
                        is not None else np.nan for _, r in rows])
    te_a    = np.array([r['test_l2re'] for _, r in rows])
    te_b    = np.array([r['test_l2re_lbfgs'] if r.get('test_l2re_lbfgs')
                        is not None else np.nan for _, r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    def _grouped(ax, vals_a, vals_b, title):
        ax.bar(idx - w / 2, vals_a, w, color='#1f77b4', label='post-Adam')
        ax.bar(idx + w / 2, vals_b, w, color='#d62728', label='+LBFGS')
        ax.set_yscale('log')
        ax.set_xticks(idx)
        ax.set_xticklabels(names, rotation=15, ha='right')
        ax.set_title(title)
        ax.grid(True, axis='y', which='both', alpha=0.3)
        ax.legend()

    _grouped(axes[0][0], L_tot_a, L_tot_b, 'train_loss (total)')
    _grouped(axes[0][1], L_pde_a, L_pde_b, 'L_pde')
    _grouped(axes[1][0], L_bc_a,  L_bc_b,  'L_bc')

    ax = axes[1][1]
    ax.bar(idx - w / 2, te_a, w, color='#1f77b4', label='post-Adam')
    ax.bar(idx + w / 2, te_b, w, color='#d62728', label='+LBFGS')
    for i, (a, b) in enumerate(zip(te_a, te_b)):
        ax.text(i - w / 2, a, f'{a:.3f}', ha='center', va='bottom', fontsize=8)
        if not np.isnan(b):
            ax.text(i + w / 2, b, f'{b:.4f}', ha='center', va='bottom', fontsize=8)
    color_map = {'adam': '#888', 'soap': '#2ca02c', 'lbfgs': '#9467bd'}
    label_map = {'adam': 'Adam(40k) ref', 'soap': 'SOAP(10k) ref',
                 'lbfgs': 'LBFGS-only ref'}
    for k, v in refs.items():
        ax.axhline(v, linestyle='--', color=color_map.get(k, 'k'), alpha=0.7,
                   label=f'{label_map[k]} = {v:.3f}')
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_ylabel('test L²RE')
    ax.set_title('test L²RE  (lower = better)')
    ax.set_ylim(0, max(1.6, float(np.nanmax(np.concatenate([te_a, te_b]))) * 1.1))
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend(fontsize=9, loc='upper right')

    fig.suptitle('PINN tricks @ convection β=30, w=64, d=4, n_f=5000, seed=1 — '
                 'long run (50k Adam + LBFGS chase)',
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(ROOT, 'output', 'tricks_long', 'tricks_long_summary.png')
    fig.savefig(out, dpi=140)
    print(f'\n→ {out}')


if __name__ == '__main__':
    main()
