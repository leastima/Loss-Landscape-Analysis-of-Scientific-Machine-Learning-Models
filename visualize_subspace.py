"""
Visualize subspace analysis results for PINNs.

Usage examples:
  # Single experiment folder
  python visualize_subspace.py --folder output/system_convection/N_f_1000/beta_50.0/set_15/lbfgs

  # Phase-plot mode: aggregate over beta / num_res grids
  python visualize_subspace.py --phase \
      --pde convection --hc lbfgs \
      --beta_list 5 30 50 100 150 \
      --numres_list 100 1000 10000 \
      --set_idx_list 15 \
      --output_dir output/phase_plot/convection/lbfgs
"""

import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
import seaborn as sns  # optional; falls back gracefully

COMP_NAMES = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']
COMP_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


# ============================================================================ #
#  Helpers
# ============================================================================ #

def load_npz(path):
    if not os.path.exists(path):
        return None
    return dict(np.load(path, allow_pickle=True))


def load_npy(path):
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)


def _safe_log(v, eps=1e-20):
    return np.log(np.maximum(np.asarray(v, dtype=float), eps))


def _tight_save(fig, path):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  saved → {path}")


# ============================================================================ #
#  Single-experiment plots
# ============================================================================ #

def plot_eigenvalue_spectrum(sub_dir, save_dir, tag='before'):
    """
    Bar chart of top-k eigenvalues for each loss component with pos/neg color coding.
    tag: 'before' or 'after'
    """
    data = load_npz(os.path.join(sub_dir, f'eigenvectors_{tag}.npz'))
    if data is None:
        return

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), sharey=False)
    for ax, name, label, color in zip(axes, COMP_NAMES, COMP_LABELS, COMP_COLORS):
        key = f'{name}_eigenvalues'
        if key not in data:
            ax.set_visible(False)
            continue
        evals = np.array(data[key])
        k = len(evals)
        bar_colors = [color if e >= 0 else '#aaaaaa' for e in evals]
        ax.bar(range(1, k + 1), evals, color=bar_colors, alpha=0.8)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel('Rank', fontsize=9)
        ax.set_ylabel('Eigenvalue', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.3)
        # Annotate pos/neg counts
        n_pos = int(np.sum(evals > 1e-10))
        n_neg = int(np.sum(evals < -1e-10))
        ax.set_title(f'{label}\n(+{n_pos} / -{n_neg})', fontsize=10)

    fig.suptitle(f'Hessian Eigenvalue Spectrum ({tag}) — grey = negative', fontsize=12)
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, f'eigenvalue_spectrum_{tag}.pdf'))


def plot_subspace_overlap_trajectory(sub_dir, save_dir):
    """
    Line plot of subspace overlap between before-training subspace and checkpoints.
    """
    data = load_npz(os.path.join(sub_dir, 'overlap_trajectory.npz'))
    if data is None or 'epochs' not in data:
        return

    epochs = data['epochs']
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, label, color in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS):
        key = f'overlap_{name}'
        if key in data:
            ax.plot(epochs, data[key], label=label, color=color, marker='o', markersize=4)

    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Subspace overlap (vs before)', fontsize=11)
    ax.set_title('Top-k Hessian Subspace Similarity Over Training', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    _tight_save(fig, os.path.join(save_dir, 'subspace_overlap_trajectory.pdf'))


def plot_grad_hessian_trajectory(sub_dir, save_dir):
    """
    Line plots of gradient-Hessian overlap over training checkpoints.
    Two subplots: (a) self-overlaps, (b) cross-overlaps (total gradient vs each Hessian).
    """
    data = load_npz(os.path.join(sub_dir, 'overlap_trajectory.npz'))
    if data is None or 'epochs' not in data:
        return

    epochs = data['epochs']

    # Identify self-overlap keys and cross-overlap keys
    self_keys = [f'g_{n}_H_{n}' for n in COMP_NAMES]
    cross_keys = [f'g_total_H_{n}' for n in COMP_NAMES if n != 'total']

    has_self  = any(k in data for k in self_keys)
    has_cross = any(k in data for k in cross_keys)
    if not (has_self or has_cross):
        return

    ncols = (1 if not has_cross else 1) + (1 if has_cross else 0)
    fig, axes = plt.subplots(1, 1 + int(has_cross), figsize=(7 * (1 + int(has_cross)), 4))
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    if has_self:
        ax = axes[0]
        for name, label, color in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS):
            k = f'g_{name}_H_{name}'
            if k in data:
                ax.plot(epochs, data[k], label=label, color=color, marker='o', markersize=4)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Overlap')
        ax.set_title('Self: g_comp × H_comp × g_comp', fontsize=11)
        ax.set_ylim(-0.1, 1.1); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    if has_cross and len(axes) > 1:
        ax = axes[1]
        for name, label, color in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS):
            if name == 'total':
                continue
            k = f'g_total_H_{name}'
            if k in data:
                ax.plot(epochs, data[k], label=f'H_{label}', color=color, marker='o', markersize=4)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Overlap')
        ax.set_title('Cross: g_total × H_comp × g_total', fontsize=11)
        ax.set_ylim(-0.1, 1.1); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    fig.suptitle('Gradient–Hessian Overlap Over Training', fontsize=12)
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, 'grad_hessian_trajectory.pdf'))


def plot_cross_component_heatmap(sub_dir, save_dir, tag='before'):
    """
    4×4 heatmap of subspace overlap between different loss components.
    """
    mat = load_npy(os.path.join(sub_dir, f'cross_component_{tag}.npy'))
    if mat is None:
        return

    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(4)); ax.set_xticklabels(COMP_LABELS)
    ax.set_yticks(range(4)); ax.set_yticklabels(COMP_LABELS)
    ax.set_title(f'Cross-Component Subspace Overlap ({tag})', fontsize=11)

    for i in range(4):
        for j in range(4):
            val = mat[i, j]
            text_color = 'white' if val > 0.6 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=10, color=text_color)

    plt.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, f'cross_component_{tag}.pdf'))


def plot_grad_hessian_bar(sub_dir, save_dir, tag='before'):
    """
    Bar chart of gradient-Hessian overlaps at a single time point (before or after).
    """
    raw = load_npy(os.path.join(sub_dir, f'grad_hessian_{tag}.npy'))
    if raw is None:
        return

    data = raw.item() if raw.ndim == 0 else dict(raw)

    self_keys  = [f'g_{n}_H_{n}'      for n in COMP_NAMES]
    cross_keys = [f'g_total_H_{n}'    for n in COMP_NAMES if n != 'total']
    all_keys   = [k for k in self_keys + cross_keys if k in data]

    if not all_keys:
        return

    vals   = [float(data[k]) for k in all_keys]
    labels = [k.replace('g_', 'g(').replace('_H_', ')·H(') + ')' for k in all_keys]

    fig, ax = plt.subplots(figsize=(max(6, len(all_keys) * 0.9), 4))
    bars = ax.bar(range(len(all_keys)), vals,
                  color=COMP_COLORS[:len(all_keys)], alpha=0.8)
    ax.set_xticks(range(len(all_keys)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylim(-0.1, 1.1)
    ax.set_ylabel('Gradient–Hessian Overlap')
    ax.set_title(f'Gradient–Hessian Overlap ({tag})', fontsize=11)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, f'grad_hessian_{tag}.pdf'))


def plot_ftop_bar(sub_dir, save_dir, tag='before'):
    """
    Bar chart of f_top values (fraction of gradient energy in top-k Hessian subspace).
    tag: 'before' or 'after'
    """
    raw = load_npy(os.path.join(sub_dir, f'ftop_{tag}.npy'))
    if raw is None:
        return
    data = raw.item() if raw.ndim == 0 else dict(raw)

    self_keys  = [f'ftop_{n}' for n in COMP_NAMES]
    cross_keys = [f'ftop_total_in_{n}' for n in COMP_NAMES if n != 'total']
    all_keys   = [k for k in self_keys + cross_keys if k in data]
    if not all_keys:
        return

    vals   = [float(data[k]) for k in all_keys]
    labels = [k.replace('ftop_total_in_', 'g_total→').replace('ftop_', 'g→H_')
              for k in all_keys]

    fig, ax = plt.subplots(figsize=(max(6, len(all_keys) * 0.9), 4))
    ax.bar(range(len(all_keys)), vals,
           color=COMP_COLORS[:len(all_keys)], alpha=0.8)
    ax.set_xticks(range(len(all_keys)))
    ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('f_top (fraction of gradient in top-k subspace)')
    ax.set_title(f'f_top Metric ({tag})', fontsize=11)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, f'ftop_{tag}.pdf'))


def plot_ftop_trajectory(sub_dir, save_dir):
    """
    Line plot of f_top values over training checkpoints.
    Two subplots: (a) self f_top,  (b) cross f_top (g_total in H_comp subspace).
    """
    data = load_npz(os.path.join(sub_dir, 'overlap_trajectory.npz'))
    if data is None or 'epochs' not in data:
        return

    epochs = data['epochs']
    self_keys  = [f'ftop_{n}' for n in COMP_NAMES]
    cross_keys = [f'ftop_total_in_{n}' for n in COMP_NAMES if n != 'total']

    has_self  = any(k in data for k in self_keys)
    has_cross = any(k in data for k in cross_keys)
    if not (has_self or has_cross):
        return

    fig, axes = plt.subplots(1, 1 + int(has_cross), figsize=(7 * (1 + int(has_cross)), 4))
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    if has_self:
        ax = axes[0]
        for name, label, color in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS):
            k = f'ftop_{name}'
            if k in data:
                ax.plot(epochs, data[k], label=label, color=color, marker='o', markersize=4)
        ax.set_xlabel('Epoch'); ax.set_ylabel('f_top')
        ax.set_title('Self f_top: g_comp in top-k H_comp subspace', fontsize=11)
        ax.set_ylim(0, 1.05); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    if has_cross and len(axes) > 1:
        ax = axes[1]
        for name, label, color in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS):
            if name == 'total':
                continue
            k = f'ftop_total_in_{name}'
            if k in data:
                ax.plot(epochs, data[k], label=f'g_total→H_{label}',
                        color=color, marker='o', markersize=4)
        ax.set_xlabel('Epoch'); ax.set_ylabel('f_top')
        ax.set_title('Cross f_top: g_total in top-k H_comp subspace', fontsize=11)
        ax.set_ylim(0, 1.05); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    fig.suptitle('f_top Trajectory Over Training', fontsize=12)
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, 'ftop_trajectory.pdf'))


def plot_multik_overlap(sub_dir, save_dir, k_list=None):
    """
    Show how subspace overlap (before → after) changes with different top-k values.
    Computed post-hoc from stored eigenvector files.
    """
    if k_list is None:
        k_list = [2, 5, 10, 20, 50]

    before_data = load_npz(os.path.join(sub_dir, 'eigenvectors_before.npz'))
    after_data  = load_npz(os.path.join(sub_dir, 'eigenvectors_after.npz'))
    if before_data is None or after_data is None:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, label, color in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS):
        vb_key = f'{name}_eigenvectors'
        va_key = f'{name}_eigenvectors'
        if vb_key not in before_data or va_key not in after_data:
            continue
        V_b = before_data[vb_key]
        V_a = after_data[va_key]
        K_max = min(V_b.shape[1], V_a.shape[1])
        ks   = [k for k in k_list if k <= K_max]
        vals = []
        for k in ks:
            A = np.nan_to_num(V_b[:, :k].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            B = np.nan_to_num(V_a[:, :k].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            with np.errstate(all='ignore'):
                inner = A.T @ B
                inner = np.nan_to_num(inner, nan=0.0, posinf=0.0, neginf=0.0)
                v = float(np.clip(np.sum(inner ** 2) / k, 0.0, 1.0))
            vals.append(v)
        if ks:
            ax.plot(ks, vals, label=label, color=color, marker='o', markersize=5)

    ax.set_xlabel('Top-k (number of eigenvectors)', fontsize=11)
    ax.set_ylabel('Subspace Overlap (before → after)', fontsize=11)
    ax.set_title('Subspace Overlap vs. k  (before → after training)', fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _tight_save(fig, os.path.join(save_dir, 'multik_overlap.pdf'))


def run_single(folder, save_dir=None):
    """Produce all plots for a single experiment folder."""
    sub_dir = os.path.join(folder, 'subspace_analysis')
    if not os.path.isdir(sub_dir):
        print(f"[WARN] No subspace_analysis dir found at: {sub_dir}")
        return
    if save_dir is None:
        save_dir = os.path.join(folder, 'subspace_plots')
    os.makedirs(save_dir, exist_ok=True)

    print(f"Generating subspace plots for: {folder}")
    plot_eigenvalue_spectrum(sub_dir, save_dir, 'before')
    plot_eigenvalue_spectrum(sub_dir, save_dir, 'after')
    plot_subspace_overlap_trajectory(sub_dir, save_dir)
    plot_grad_hessian_trajectory(sub_dir, save_dir)
    plot_cross_component_heatmap(sub_dir, save_dir, 'before')
    plot_cross_component_heatmap(sub_dir, save_dir, 'after')
    plot_grad_hessian_bar(sub_dir, save_dir, 'before')
    plot_grad_hessian_bar(sub_dir, save_dir, 'after')
    plot_ftop_bar(sub_dir, save_dir, 'before')
    plot_ftop_bar(sub_dir, save_dir, 'after')
    plot_ftop_trajectory(sub_dir, save_dir)
    plot_multik_overlap(sub_dir, save_dir)
    print("Done.")


# ============================================================================ #
#  Phase-plot mode: aggregate over (beta, numres) grid
# ============================================================================ #

def get_pde_folder(pde, hc, set_idx, Nf, beta):
    if pde == 'convection':
        return f'output/system_{pde}/N_f_{Nf}/beta_{float(beta)}/set_{set_idx}/{hc}'
    elif pde == 'reaction':
        return f'output/system_{pde}/N_f_{Nf}/rho_{float(beta)}/set_{set_idx}/{hc}'
    elif pde == 'wave':
        return f'output/system_{pde}/N_f_{Nf}/beta_2.0_c_{float(beta)}/set_{set_idx}/{hc}'
    return None


def _load_scalar_from_folder(ckpt_folder, key, stage='after'):
    """Load a scalar from subspace_analysis files."""
    sub_dir = os.path.join(ckpt_folder, 'subspace_analysis')

    # cross_component matrix
    if key.startswith('cross_'):
        # key format: cross_before_i_j  or cross_after_i_j
        parts = key.split('_')  # ['cross', 'before'/'after', 'i', 'j']
        tag, i, j = parts[1], int(parts[2]), int(parts[3])
        mat = load_npy(os.path.join(sub_dir, f'cross_component_{tag}.npy'))
        return float(mat[i, j]) if mat is not None else np.nan

    # gradient-Hessian at before/after
    if key.startswith('gh_before_') or key.startswith('gh_after_'):
        parts = key.split('_', 2)   # ['gh', 'before'/'after', 'g_X_H_Y']
        tag, gh_key = parts[1], parts[2]
        raw = load_npy(os.path.join(sub_dir, f'grad_hessian_{tag}.npy'))
        if raw is None:
            return np.nan
        d = raw.item() if raw.ndim == 0 else dict(raw)
        return float(d.get(gh_key, np.nan))

    # f_top at before/after:  key = ftop_before_{metric_key}  or ftop_after_{metric_key}
    if key.startswith('ftop_before_') or key.startswith('ftop_after_'):
        parts = key.split('_', 2)   # ['ftop', 'before'/'after', rest]
        tag, ftop_key = parts[1], parts[2]
        raw = load_npy(os.path.join(sub_dir, f'ftop_{tag}.npy'))
        if raw is None:
            return np.nan
        d = raw.item() if raw.ndim == 0 else dict(raw)
        return float(d.get(ftop_key, np.nan))

    # subspace overlap (final value = last entry of trajectory)
    if key.startswith('overlap_'):
        comp = key[len('overlap_'):]
        traj = load_npz(os.path.join(sub_dir, 'overlap_trajectory.npz'))
        if traj is None:
            return np.nan
        k_traj = f'overlap_{comp}'
        return float(traj[k_traj][-1]) if k_traj in traj else np.nan

    return np.nan


def plot_phase2d(phase2D, row_labels, col_labels, title, save_path,
                  show_values=True, cmap='viridis'):
    """Simple 2D phase plot (heatmap) for a scalar metric across (beta, numres)."""
    nrows, ncols = phase2D.shape
    fig, ax = plt.subplots(figsize=(max(4, ncols * 1.0 + 1), max(3, nrows * 0.9 + 1.2)))

    im = ax.imshow(phase2D, cmap=cmap, aspect='auto')
    plt.colorbar(im, ax=ax, shrink=0.8)

    ax.set_xticks(range(ncols))
    ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(nrows))
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title, fontsize=11)

    if show_values:
        norm = Normalize(vmin=np.nanmin(phase2D), vmax=np.nanmax(phase2D))
        for i in range(nrows):
            for j in range(ncols):
                v = phase2D[i, j]
                if np.isnan(v):
                    continue
                intensity = norm(v)
                tc = 'white' if intensity > 0.6 else 'black'
                ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                        fontsize=max(6, min(9, int(80 / max(nrows, ncols)))),
                        color=tc)

    fig.tight_layout()
    _tight_save(fig, save_path)


def run_phase(args):
    """Phase-plot mode: loop over (beta, numres) grid and aggregate metrics."""
    beta_list   = args.beta_list
    numres_list = args.numres_list
    set_idx_list = args.set_idx_list
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    row_labels = [str(nr) for nr in numres_list]
    col_labels = [str(b)  for b  in beta_list]
    nrows, ncols = len(numres_list), len(beta_list)

    # ---- define which scalar phase plots to produce ----
    phase_metrics = []

    # Cross-component overlaps: before and after, for selected pairs
    for tag in ['before', 'after']:
        for i, n1 in enumerate(COMP_NAMES):
            for j, n2 in enumerate(COMP_NAMES):
                if i >= j:   # upper triangle only (diagonal + above)
                    continue
                phase_metrics.append({
                    'key':   f'cross_{tag}_{i}_{j}',
                    'title': f'Subspace Overlap {COMP_LABELS[i]}↔{COMP_LABELS[j]} ({tag})',
                    'fname': f'cross_{tag}_{i}_{j}',
                })

    # Gradient-Hessian overlaps: self only, before and after
    for tag in ['before', 'after']:
        for name, label in zip(COMP_NAMES, COMP_LABELS):
            phase_metrics.append({
                'key':   f'gh_{tag}_g_{name}_H_{name}',
                'title': f'Grad-Hess Overlap ({label}) [{tag}]',
                'fname': f'gh_{tag}_self_{name}',
            })

    # Final subspace overlap vs before (end of training)
    for name, label in zip(COMP_NAMES, COMP_LABELS):
        phase_metrics.append({
            'key':   f'overlap_{name}',
            'title': f'Final Subspace Overlap vs Before ({label})',
            'fname': f'final_overlap_{name}',
        })

    # f_top: self (gradient in its own Hessian subspace)
    for tag in ['before', 'after']:
        for name, label in zip(COMP_NAMES, COMP_LABELS):
            phase_metrics.append({
                'key':   f'ftop_{tag}_{name}',
                'title': f'f_top ({label}) [{tag}]',
                'fname': f'ftop_{tag}_self_{name}',
            })

    # f_top cross: total gradient in each component's subspace
    for tag in ['before', 'after']:
        for name, label in zip(COMP_NAMES, COMP_LABELS):
            if name == 'total':
                continue
            phase_metrics.append({
                'key':   f'ftop_{tag}_total_in_{name}',
                'title': f'f_top g_total→H_{label} [{tag}]',
                'fname': f'ftop_{tag}_cross_total_in_{name}',
            })

    for pm in phase_metrics:
        phase2D = np.full((nrows, ncols), np.nan)
        for ri, nr in enumerate(numres_list):
            for ci, beta in enumerate(beta_list):
                vals = []
                for s_idx in set_idx_list:
                    folder = get_pde_folder(args.pde, args.hc, s_idx, nr, beta)
                    if folder:
                        v = _load_scalar_from_folder(folder, pm['key'])
                        if not np.isnan(v):
                            vals.append(v)
                if vals:
                    phase2D[ri, ci] = np.nanmean(vals)

        save_path = os.path.join(out_dir, f"{pm['fname']}.pdf")
        plot_phase2d(phase2D, row_labels, col_labels, pm['title'], save_path,
                     show_values=True)

    # ---- Additional: mean eigenvalue spectrum phase plots (top-1 eigenvalue) ----
    for tag in ['before', 'after']:
        for name, label in zip(COMP_NAMES, COMP_LABELS):
            phase2D = np.full((nrows, ncols), np.nan)
            for ri, nr in enumerate(numres_list):
                for ci, beta in enumerate(beta_list):
                    vals = []
                    for s_idx in set_idx_list:
                        folder = get_pde_folder(args.pde, args.hc, s_idx, nr, beta)
                        if folder is None:
                            continue
                        sub_dir = os.path.join(folder, 'subspace_analysis')
                        eig_data = load_npz(
                            os.path.join(sub_dir, f'eigenvectors_{tag}.npz'))
                        if eig_data is not None:
                            ekey = f'{name}_eigenvalues'
                            if ekey in eig_data:
                                top1 = float(np.array(eig_data[ekey])[0])
                                vals.append(top1)
                    if vals:
                        phase2D[ri, ci] = np.log(np.maximum(np.nanmean(vals), 1e-20))

            save_path = os.path.join(out_dir, f'log_top_eig_{name}_{tag}.pdf')
            plot_phase2d(
                phase2D, row_labels, col_labels,
                f'Log Top Eigenvalue ({label}) [{tag}]', save_path)

    print(f"Phase plots saved to {out_dir}")


# ============================================================================ #
#  CLI
# ============================================================================ #

def main():
    parser = argparse.ArgumentParser(description='Visualize subspace analysis results')
    parser.add_argument('--folder', type=str, default=None,
                        help='Path to a single experiment folder')
    parser.add_argument('--save_dir', type=str, default=None,
                        help='Output directory for single-folder plots')
    parser.add_argument('--phase', action='store_true',
                        help='Enable phase-plot mode (aggregate over grid)')

    # Phase-plot args
    parser.add_argument('--pde', type=str, default='convection')
    parser.add_argument('--hc', type=str, default='lbfgs')
    parser.add_argument('--beta_list', type=float, nargs='+', default=[5, 30, 50, 100, 150])
    parser.add_argument('--numres_list', type=int, nargs='+', default=[100, 1000, 10000])
    parser.add_argument('--set_idx_list', type=int, nargs='+', default=[15])
    parser.add_argument('--output_dir', type=str, default='output/subspace_phase_plots')

    args = parser.parse_args()

    if args.phase:
        run_phase(args)
    elif args.folder:
        run_single(args.folder, args.save_dir)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
