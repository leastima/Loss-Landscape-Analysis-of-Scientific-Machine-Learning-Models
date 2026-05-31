#!/usr/bin/env python3
"""
Plot Hessian eigenvalue stratification for all completed Convection Nf=10000 models.

Eigenvalues are sorted by VALUE descending (positive first, then negative).
Y-axis uses symlog so both positive and negative eigenvalues are visible
with their actual sign — no absolute-value tricks.

Output (output/stratification/):
  spectrum_all_betas_{before|after}.pdf   -- 4×8 grid, symlog y-axis
  ratio_curve_after.pdf                   -- consecutive ratio |λᵢ|/|λᵢ₊₁|
  before_after_{total|res|bc|ic}.pdf      -- before vs after overlay
  knee_heatmap_{before|after}.pdf         -- k* summary heatmap
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BETAS       = [5, 10, 20, 30, 50, 75, 100, 150]
COMP_NAMES  = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']
COMP_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
TAGS        = ['before', 'after']
BASE        = 'output/system_convection/N_f_10000'
SEED        = 0
OUT_DIR     = 'output/stratification'
os.makedirs(OUT_DIR, exist_ok=True)


# ─── helpers ────────────────────────────────────────────────────────────────

def load_eigenvalues(beta, tag):
    """
    Load signed eigenvalues sorted by VALUE descending
    (large positive first, then negative).
    """
    sub  = f'{BASE}/beta_{beta}.0/set_15/none/subspace_analysis_seed_{SEED}'
    path = os.path.join(sub, f'eigenvectors_{tag}.npz')
    if not os.path.exists(path):
        return {}
    d = np.load(path, allow_pickle=True)
    result = {}
    for name in COMP_NAMES:
        key = f'{name}_eigenvalues'
        if key in d:
            ev = np.array(d[key]).flatten()
            result[name] = np.sort(ev)[::-1]   # descending by value
    return result


def find_knee(ev_signed, min_ratio=3.0):
    """
    Detect the top/bulk boundary k* using consecutive ratio of |eigenvalue|.
    ev_signed is sorted by value (descending); we extract positive magnitudes.
    Returns 1-based k* (number of 'top' eigenvalues).
    """
    mag = np.abs(ev_signed[ev_signed > 1e-15])  # only positive part
    if len(mag) < 3:
        return len(mag)
    ratios = mag[:-1] / (mag[1:] + 1e-30)
    above = np.where(ratios > min_ratio)[0]
    if len(above):
        return int(above[0]) + 1
    # fallback: largest log-drop
    drops = np.log(mag[:-1] + 1e-30) - np.log(mag[1:] + 1e-30)
    return int(np.argmax(drops)) + 1


def _symlog_threshold(ev):
    """Auto-choose linthresh for symlog: 1% of max |eigenvalue|."""
    m = np.nanmax(np.abs(ev))
    return max(m * 0.01, 1e-3)


def _plot_signed_spectrum(ax, ev_signed, color, show_knee=True):
    """
    Draw signed eigenvalue spectrum on ax (symlog y-axis).
    Positive → component color circles; negative → grey downward triangles.
    """
    ranks = np.arange(1, len(ev_signed) + 1)
    pos_m = ev_signed > 0
    neg_m = ev_signed < 0

    ax.scatter(ranks[pos_m], ev_signed[pos_m],
               color=color, s=18, zorder=3)
    ax.scatter(ranks[neg_m], ev_signed[neg_m],
               color='#888888', s=18, marker='v', zorder=3)

    linthresh = _symlog_threshold(ev_signed)
    ax.set_yscale('symlog', linthresh=linthresh)
    ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)

    if show_knee:
        knee = find_knee(ev_signed)
        if 1 <= knee < len(ev_signed):
            ax.axvline(knee + 0.5, color='red', linewidth=1.5,
                       linestyle='--', alpha=0.8)
            # label position: just below top eigenvalue
            top_y = ev_signed[ev_signed > 0].max() if pos_m.any() else 1
            ax.text(knee + 0.8, top_y * 0.5, f'k*={knee}',
                    color='red', fontsize=7, va='top')
    return find_knee(ev_signed)


# ─── Figure 1: spectrum grid (4 comp × 8 betas) ─────────────────────────────

for tag in TAGS:
    n_c, n_b = len(COMP_NAMES), len(BETAS)
    fig, axes = plt.subplots(n_c, n_b,
                              figsize=(2.5 * n_b, 3.5 * n_c), sharey=False)

    knee_matrix = np.full((n_c, n_b), np.nan)

    for ci, (name, label, color) in enumerate(zip(COMP_NAMES, COMP_LABELS, COMP_COLORS)):
        for bi, beta in enumerate(BETAS):
            ax = axes[ci, bi]
            ev_dict = load_eigenvalues(beta, tag)
            if name not in ev_dict:
                ax.set_visible(False)
                continue
            ev = ev_dict[name]
            k = _plot_signed_spectrum(ax, ev, color)
            knee_matrix[ci, bi] = k

            ax.set_xlim(0, len(ev) + 1)
            ax.tick_params(labelsize=7)
            ax.grid(True, which='both', alpha=0.2)
            if ci == 0:
                ax.set_title(f'β={beta}', fontsize=9)
            if bi == 0:
                ax.set_ylabel(label, fontsize=9)
            if ci == n_c - 1:
                ax.set_xlabel('Rank', fontsize=7)

    fig.suptitle(
        f'Hessian Eigenvalue Spectrum ({tag})  |  Convection Nf=10000\n'
        f'● positive  ▼ negative (grey)  — symlog y-axis  — red dashed = k*',
        fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(OUT_DIR, f'spectrum_all_betas_{tag}.pdf')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')

    # knee heatmap
    fig2, ax2 = plt.subplots(figsize=(9, 4))
    im = ax2.imshow(knee_matrix, aspect='auto', cmap='YlOrRd', vmin=1, vmax=15)
    plt.colorbar(im, ax=ax2, label='k*')
    ax2.set_xticks(range(n_b)); ax2.set_xticklabels([str(b) for b in BETAS])
    ax2.set_yticks(range(n_c)); ax2.set_yticklabels(COMP_LABELS)
    ax2.set_xlabel('β')
    ax2.set_title(f'Estimated top/bulk boundary k*  ({tag})', fontsize=12)
    for ci in range(n_c):
        for bi in range(n_b):
            v = knee_matrix[ci, bi]
            if np.isfinite(v):
                ax2.text(bi, ci, f'{int(v)}', ha='center', va='center', fontsize=11)
    fig2.tight_layout()
    out2 = os.path.join(OUT_DIR, f'knee_heatmap_{tag}.pdf')
    fig2.savefig(out2, bbox_inches='tight')
    plt.close(fig2)
    print(f'Saved → {out2}')


# ─── Figure 2: before vs after overlay ──────────────────────────────────────

for ci, (name, label, color) in enumerate(zip(COMP_NAMES, COMP_LABELS, COMP_COLORS)):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    axes = axes.flatten()
    for bi, beta in enumerate(BETAS):
        ax = axes[bi]
        for tag, ls, alpha in [('before', '--', 0.5), ('after', '-', 0.9)]:
            ev_dict = load_eigenvalues(beta, tag)
            if name not in ev_dict:
                continue
            ev = ev_dict[name]
            ranks = np.arange(1, len(ev) + 1)
            # positive part solid, negative dashed-grey
            pos_m = ev > 0; neg_m = ev < 0
            ax.plot(ranks[pos_m], ev[pos_m], color=color,
                    linestyle=ls, alpha=alpha, linewidth=1.5,
                    marker='o', markersize=3,
                    label=f'{tag} (+)' if bi == 0 else None)
            if neg_m.any():
                ax.plot(ranks[neg_m], ev[neg_m], color='#888888',
                        linestyle=ls, alpha=alpha, linewidth=1.5,
                        marker='v', markersize=3,
                        label=f'{tag} (-)' if bi == 0 else None)
            knee = find_knee(ev)
            if 1 <= knee < len(ev):
                ax.axvline(knee + 0.5, color='red', linewidth=1,
                           linestyle=':', alpha=0.7)

        linthresh = _symlog_threshold(
            np.concatenate([load_eigenvalues(beta, t).get(name, [np.nan])
                            for t in TAGS]))
        ax.set_yscale('symlog', linthresh=max(linthresh, 1e-3))
        ax.axhline(0, color='black', linewidth=0.5, alpha=0.4)
        ax.set_title(f'β={beta}', fontsize=10)
        ax.grid(True, which='both', alpha=0.2)
        ax.tick_params(labelsize=7)
        if bi in [0, 4]:
            ax.set_ylabel('Eigenvalue', fontsize=8)
        ax.set_xlabel('Rank', fontsize=7)
        if bi == 0:
            ax.legend(fontsize=6)

    fig.suptitle(
        f'{label} Hessian  |  before (dashed) vs after (solid)\n'
        f'grey ▼ = negative eigenvalues  |  red dotted = k*',
        fontsize=11)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f'before_after_{name}.pdf')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')


# ─── Figure 3: consecutive ratio |λᵢ|/|λᵢ₊₁|  ──────────────────────────────

tag = 'after'
fig, axes = plt.subplots(len(COMP_NAMES), len(BETAS),
                          figsize=(2.5 * len(BETAS), 3.0 * len(COMP_NAMES)))
for ci, (name, label, color) in enumerate(zip(COMP_NAMES, COMP_LABELS, COMP_COLORS)):
    for bi, beta in enumerate(BETAS):
        ax = axes[ci, bi]
        ev_dict = load_eigenvalues(beta, tag)
        if name not in ev_dict:
            ax.set_visible(False)
            continue
        ev = ev_dict[name]
        # ratio based on positive eigenvalues only (meaningful for curvature)
        pos_ev = ev[ev > 1e-15]
        if len(pos_ev) < 3:
            ax.set_visible(False)
            continue
        ratios = pos_ev[:-1] / (pos_ev[1:] + 1e-30)
        ax.bar(np.arange(1, len(ratios) + 1), ratios,
               color=color, alpha=0.75, width=0.8)
        ax.axhline(3.0, color='red', linewidth=1, linestyle='--', alpha=0.7,
                   label='ratio=3')
        # mark k*
        above = np.where(ratios > 3.0)[0]
        if len(above):
            k_star = int(above[0]) + 1
            ax.axvline(k_star + 0.5, color='red', linewidth=1.5,
                       linestyle=':', alpha=0.9)
            ax.text(k_star + 0.6, ratios.max() * 0.8,
                    f'k*={k_star}', color='red', fontsize=7)
        ax.set_yscale('log')
        ax.set_xlim(0, len(ratios) + 1)
        ax.tick_params(labelsize=7)
        ax.grid(True, which='both', alpha=0.2)
        if ci == 0:
            ax.set_title(f'β={beta}', fontsize=9)
        if bi == 0:
            ax.set_ylabel(f'{label}\n|λᵢ|/|λᵢ₊₁|', fontsize=8)
        if ci == len(COMP_NAMES) - 1:
            ax.set_xlabel('Rank i', fontsize=7)

fig.suptitle(
    'Consecutive Eigenvalue Ratio |λᵢ|/|λᵢ₊₁|  (after training, positive eigenvalues only)\n'
    'red dashed = ratio 3 threshold  |  red dotted = k*', fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(OUT_DIR, 'ratio_curve_after.pdf')
fig.savefig(out, bbox_inches='tight')
plt.close(fig)
print(f'Saved → {out}')

print(f'\nAll done. Files in {OUT_DIR}')
