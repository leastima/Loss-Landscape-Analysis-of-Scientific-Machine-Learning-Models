#!/usr/bin/env python3
"""
plot_tricks_smoke.py
====================
Merge the JSON outputs of ``tricks_smoke_beta30.py`` (multi-variant + the
``fourier_x`` follow-up) into one summary table + a bar chart of final
``train_loss`` components and ``test L²RE``.
"""
from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path) as f:
        return json.load(f).get('results', [])


def main():
    files = [
        os.path.join(ROOT, 'output', 'tricks_smoke_beta30.json'),
        os.path.join(ROOT, 'output', 'tricks_smoke_beta30_fx.json'),
    ]
    rows: list[dict] = []
    seen = set()
    for fp in files:
        for r in _load(fp):
            if r['name'] in seen:
                continue
            seen.add(r['name'])
            rows.append(r)

    # Stable order: baseline, fourier, fourier_x, pikan, lr_anneal, curriculum.
    order = ['baseline', 'fourier', 'fourier_x', 'pikan', 'lr_anneal', 'curriculum']
    rows.sort(key=lambda r: order.index(r['name']) if r['name'] in order else 99)

    # Print table.
    print(f'\n{"variant":<14s} {"L_tot":>10s} {"L_pde":>10s} {"L_bc":>10s} '
          f'{"L_ic":>10s} {"test L²RE":>10s} {"wall(s)":>8s}')
    for r in rows:
        print(f'{r["name"]:<14s} {r["train_loss_total"]:>10.3e} '
              f'{r["loss_pde"]:>10.3e} {r["loss_bc"]:>10.3e} {r["loss_ic"]:>10.3e} '
              f'{r["test_l2re"]:>10.4f} {r["wall_s"]:>8.1f}')

    # Plot — two stacked panels: (1) loss components on log scale, (2) test L²RE.
    names = [r['name'] for r in rows]
    L_pde = np.array([r['loss_pde'] for r in rows])
    L_bc  = np.array([r['loss_bc']  for r in rows])
    L_ic  = np.array([r['loss_ic']  for r in rows])
    L_tot = np.array([r['train_loss_total'] for r in rows])
    te    = np.array([r['test_l2re'] for r in rows])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7),
                             gridspec_kw={'height_ratios': [1.4, 1.0]})

    # 1. grouped bar of loss components (log scale)
    ax = axes[0]
    n = len(names)
    idx = np.arange(n)
    w = 0.21
    ax.bar(idx - 1.5 * w, L_tot, w, label='L_total', color='#222', alpha=0.85)
    ax.bar(idx - 0.5 * w, L_pde, w, label='L_pde', color='#1f77b4')
    ax.bar(idx + 0.5 * w, L_bc,  w, label='L_bc',  color='#ff7f0e')
    ax.bar(idx + 1.5 * w, L_ic,  w, label='L_ic',  color='#2ca02c')
    ax.set_yscale('log')
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=20, ha='right')
    ax.set_ylabel('train loss (log)')
    ax.set_title('PINN tricks @ convection β=30, w=64, d=4, n_f=5000, seed=1, '
                 'Adam=10k, lr=1e-3')
    ax.grid(True, axis='y', which='both', alpha=0.3)
    ax.legend(ncol=4, loc='upper right')

    # 2. test L²RE bars + a horizontal reference at baseline
    ax = axes[1]
    colors = ['#888' if n_ != min(names, key=lambda nm: te[names.index(nm)]) else '#d62728'
              for n_ in names]
    bars = ax.bar(idx, te, 0.6, color=colors)
    base_te = float(te[names.index('baseline')]) if 'baseline' in names else None
    if base_te is not None:
        ax.axhline(base_te, color='k', linestyle='--', alpha=0.45,
                   label=f'baseline ({base_te:.3f})')
        ax.legend(loc='upper right')
    ax.set_xticks(idx)
    ax.set_xticklabels(names, rotation=20, ha='right')
    ax.set_ylabel('test L²RE')
    for b, v in zip(bars, te):
        ax.text(b.get_x() + b.get_width() / 2, v, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)
    ax.set_ylim(0, max(1.05, float(te.max()) * 1.05))

    fig.tight_layout()
    out = os.path.join(ROOT, 'output', 'tricks_smoke_beta30.png')
    fig.savefig(out, dpi=140)
    print(f'\n→ {out}')


if __name__ == '__main__':
    main()
