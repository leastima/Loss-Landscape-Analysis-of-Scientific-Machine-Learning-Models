#!/usr/bin/env python3
"""
analyze_k_eigenvalue.py  (v2)
======================
Two principled k-selection criteria per beta:

  [A] Spectral-gap criterion:
      Sort |λ| descending. Find rank k_gap = argmax log(|λ_k| / |λ_{k+1}|).
      This marks the boundary between the dominant subspace and the bulk.

  [B] Std-knee criterion:
      Compute std(overlap(t1=100, t2)) for k=10..100.
      Find the knee = point of maximum curvature (max of 2nd-order finite diff).

For each beta, output k_A, k_B and the eigenvalue |λ_{k_A}|, |λ_{k_B}|.
Aggregate across all betas → distribution figure.
"""

import os, glob, warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams.update({'font.size': 10, 'font.family': 'serif'})

BETAS    = [5, 10, 20, 30, 40, 50, 70, 100, 150]
SEEDS    = [0, 1, 2]
K_VALUES = list(range(10, 101, 10))   # 10,20,...,100
T1_STAB  = 100
BASE     = 'output/ftop_dense'
OUT_DIR  = 'output/k_selection'
REF_EPOCHS = [0, 50, 100, 200, 300]   # epochs to sample spectrum at

os.makedirs(OUT_DIR, exist_ok=True)

BETA_CMAP   = plt.cm.plasma
BETA_COLORS = {b: BETA_CMAP(i / (len(BETAS) - 1)) for i, b in enumerate(BETAS)}


# ── Helpers ─────────────────────────────────────────────────────────────────
def load_snaps(beta, seed):
    d = f'{BASE}/convection_beta_{float(beta)}_seed{seed}_original'
    snaps = sorted(glob.glob(f'{d}/snap_e*.npz'))
    if not snaps:
        return None, None, None
    epochs, Qs, eigs_all = [], [], []
    for sp in snaps:
        data = np.load(sp, allow_pickle=True)
        Q = data['ritz_vecs_qr'].astype(np.float64)
        if not np.all(np.isfinite(Q)):
            continue
        epochs.append(int(data['epoch']))
        Qs.append(Q)
        eigs_all.append(np.sort(np.abs(data['ritz_eigs'].astype(np.float64)))[::-1])
    return np.array(epochs), Qs, eigs_all


def subspace_overlap(Q1, Q2, k):
    k_eff = min(k, Q1.shape[1], Q2.shape[1])
    try:
        A = Q1[:, :k_eff].T @ Q2[:, :k_eff]
        v = float(np.sum(A ** 2)) / k_eff
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def find_spectral_gap(eigs):
    """Return (gap_rank, eigenvalue_at_gap) using largest log-ratio drop."""
    eigs = eigs[eigs > 1e-30]
    if len(eigs) < 2:
        return 1, float(eigs[0]) if len(eigs) else np.nan
    log_e = np.log10(eigs)
    drops = log_e[:-1] - log_e[1:]          # positive = big drop
    gap_idx = int(np.argmax(drops))          # 0-indexed
    gap_rank = gap_idx + 1                   # 1-indexed rank of LAST dominant eig
    return gap_rank, float(eigs[gap_idx])


def find_std_knee(k_vals, stds):
    """Return k at maximum 2nd-order finite difference (knee of decreasing curve)."""
    stds = np.array(stds, dtype=float)
    valid = ~np.isnan(stds)
    if valid.sum() < 3:
        return k_vals[int(np.nanargmin(stds))]
    # 2nd difference (curvature proxy) — knee = where curve bends most
    d2 = np.gradient(np.gradient(stds))
    # For a decreasing curve, the knee is where d2 is max (curvature up)
    knee_idx = int(np.argmax(d2[valid]))
    valid_k  = np.array(k_vals)[valid]
    return int(valid_k[knee_idx])


# ── Main computation ─────────────────────────────────────────────────────────
print('Computing spectral gaps and std-knees …', flush=True)

results = {}   # beta -> dict

for beta in BETAS:
    print(f'  beta={beta}', flush=True)
    gap_ranks_by_seed   = {ep: [] for ep in REF_EPOCHS}
    gap_eigs_by_seed    = {ep: [] for ep in REF_EPOCHS}
    stds_by_k           = {k: [] for k in K_VALUES}
    spectra             = []   # (seed, epoch_idx, eigs)

    for seed in SEEDS:
        epochs, Qs, eigs_all = load_snaps(beta, seed)
        if epochs is None:
            continue

        # --- spectral gap at each reference epoch ---
        for ep_target in REF_EPOCHS:
            idx = min(range(len(epochs)), key=lambda i: abs(epochs[i] - ep_target))
            if abs(epochs[idx] - ep_target) > 30:   # too far away → skip
                continue
            eigs = eigs_all[idx]
            gr, ge = find_spectral_gap(eigs)
            gap_ranks_by_seed[ep_target].append(gr)
            gap_eigs_by_seed[ep_target].append(ge)
            spectra.append((seed, epochs[idx], eigs))

        # --- std of overlap(t1=100) for each k ---
        t1_idx = min(range(len(epochs)), key=lambda i: abs(epochs[i] - T1_STAB))
        if epochs[t1_idx] > T1_STAB + 15:
            continue   # not enough data past t1
        Q1 = Qs[t1_idx]
        for k in K_VALUES:
            ovs = [subspace_overlap(Q1, Qs[i], k)
                   for i in range(t1_idx + 1, len(epochs))]
            arr = np.array(ovs)
            stds_by_k[k].append(np.nanstd(arr))

    mean_stds = np.array([np.mean(stds_by_k[k]) if stds_by_k[k] else np.nan
                          for k in K_VALUES])
    knee_k = find_std_knee(K_VALUES, mean_stds)

    # spectral gap at epoch≈100
    gap_r_ep100 = gap_ranks_by_seed.get(T1_STAB, [])
    gap_e_ep100 = gap_eigs_by_seed.get(T1_STAB, [])
    mean_gap_r  = int(np.round(np.mean(gap_r_ep100))) if gap_r_ep100 else None
    mean_gap_e  = float(np.mean(gap_e_ep100))         if gap_e_ep100 else None

    # eigenvalue at knee_k (epoch≈100)
    eig_at_knee = []
    for seed in SEEDS:
        epochs, Qs, eigs_all = load_snaps(beta, seed)
        if epochs is None:
            continue
        idx = min(range(len(epochs)), key=lambda i: abs(epochs[i] - T1_STAB))
        if abs(epochs[idx] - T1_STAB) > 30:
            continue
        eigs = eigs_all[idx]
        if knee_k <= len(eigs):
            eig_at_knee.append(float(eigs[knee_k - 1]))

    results[beta] = {
        'mean_stds':   mean_stds,
        'knee_k':      knee_k,
        'gap_rank':    mean_gap_r,
        'gap_eig':     mean_gap_e,
        'eig_at_knee': eig_at_knee,
        'gap_ranks_by_ep': {ep: gap_ranks_by_seed[ep] for ep in REF_EPOCHS},
        'gap_eigs_by_ep':  {ep: gap_eigs_by_seed[ep]  for ep in REF_EPOCHS},
        'spectra':     spectra,
    }

    print(f'    knee k={knee_k}  (stds={[f"{s:.3f}" for s in mean_stds]})', flush=True)
    if mean_gap_r:
        print(f'    spectral gap: rank={mean_gap_r}  |λ_gap|={mean_gap_e:.3e}', flush=True)
    if eig_at_knee:
        print(f'    |λ_{{knee}}|={np.mean(eig_at_knee):.3e}', flush=True)


# ── Plotting ─────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 14))
gs  = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.35)

ax_std   = fig.add_subplot(gs[0, :2])   # std vs k  (wide)
ax_knee  = fig.add_subplot(gs[0, 2])    # knee k and gap k per beta
ax_spec0 = fig.add_subplot(gs[1, 0])    # spectrum epoch≈0
ax_spec1 = fig.add_subplot(gs[1, 1])    # spectrum epoch≈100
ax_spec2 = fig.add_subplot(gs[1, 2])    # spectrum epoch≈300
ax_hist  = fig.add_subplot(gs[2, 0])    # histogram of |λ_knee| across betas
ax_scat  = fig.add_subplot(gs[2, 1])    # scatter: |λ_gap| and |λ_knee| vs beta
ax_gap_k = fig.add_subplot(gs[2, 2])    # gap rank vs epoch per beta

fig.suptitle(
    f'k-selection: Spectral-gap vs Std-knee  |  β={BETAS}  |  k=[10…100]',
    fontsize=12)

# (a) std vs k
for beta in BETAS:
    r = results[beta]
    if r['mean_stds'] is None:
        continue
    c = BETA_COLORS[beta]
    ax_std.plot(K_VALUES, r['mean_stds'], 'o-', color=c, lw=1.6,
                label=f'β={beta}')
    ki = K_VALUES.index(r['knee_k'])
    ax_std.plot(r['knee_k'], r['mean_stds'][ki], '*', color=c, ms=13, zorder=5)

ax_std.set_xlabel('k')
ax_std.set_ylabel('Std(overlap, t₁=100)  [avg over seeds]')
ax_std.set_title('(a) Overlap oscillation vs k  (★ = std-knee k)')
ax_std.set_xticks(K_VALUES)
ax_std.legend(fontsize=8, ncol=3, loc='upper right')
ax_std.grid(True, alpha=0.3)

# (b) knee_k and gap_k per beta (grouped bar)
betas_done = [b for b in BETAS if results[b]['gap_rank'] is not None]
x = np.arange(len(betas_done))
width = 0.35
knee_ks = [results[b]['knee_k']  for b in betas_done]
gap_ks  = [results[b]['gap_rank'] for b in betas_done]
ax_knee.bar(x - width/2, knee_ks, width, label='Std-knee k',
            color=[BETA_COLORS[b] for b in betas_done], alpha=0.8, edgecolor='k', lw=0.5)
ax_knee.bar(x + width/2, gap_ks,  width, label='Spectral-gap k',
            color=[BETA_COLORS[b] for b in betas_done], alpha=0.4, edgecolor='k',
            lw=0.5, hatch='///')
ax_knee.set_xticks(x)
ax_knee.set_xticklabels([f'β={b}' for b in betas_done], rotation=40, ha='right', fontsize=8)
ax_knee.set_ylabel('k')
ax_knee.set_title('(b) Std-knee k vs Spectral-gap k')
ax_knee.legend(fontsize=8)
ax_knee.grid(True, alpha=0.3, axis='y')

# (c-e) spectrum plots at 3 epochs
EP_SPEC = {0: ax_spec0, 100: ax_spec1, 300: ax_spec2}
for ep_target, ax_s in EP_SPEC.items():
    for beta in BETAS:
        r = results[beta]
        for (seed, ep_actual, eigs) in r['spectra']:
            if seed != 0:
                continue
            if abs(ep_actual - ep_target) > 30:
                continue
            c = BETA_COLORS[beta]
            ax_s.semilogy(range(1, len(eigs)+1), eigs, color=c, lw=1.4,
                          label=f'β={beta}')
            # mark gap rank
            gr = r['gap_rank']
            if gr and gr <= len(eigs):
                ax_s.plot(gr, eigs[gr-1], 'v', color=c, ms=8, zorder=5)
    # k-grid
    for k in K_VALUES:
        ax_s.axvline(k, color='gray', ls=':', lw=0.6, alpha=0.4)
    ax_s.set_xlabel('Rank k')
    ax_s.set_ylabel('|λ|')
    ax_s.set_title(f'({chr(99+list(EP_SPEC.keys()).index(ep_target))}) Spectrum at epoch≈{ep_target}  (▼=gap rank)')
    ax_s.set_xlim(0, 105)
    ax_s.grid(True, alpha=0.2, which='both')
    ax_s.legend(fontsize=7, ncol=2)

# (f) histogram of |λ_knee| and |λ_gap| across all betas×seeds
eig_knee_all, eig_gap_all = [], []
for beta in BETAS:
    r = results[beta]
    eig_knee_all.extend(r['eig_at_knee'])
    if r['gap_eig'] is not None:
        # gap_eigs per seed
        for v in r['gap_eigs_by_ep'].get(T1_STAB, []):
            eig_gap_all.append(v)

for vals, color, label in [
        (eig_knee_all, '#1f77b4', 'Std-knee k'),
        (eig_gap_all,  '#d62728', 'Spectral-gap k')]:
    vals = np.array([v for v in vals if v > 0])
    if len(vals):
        ax_hist.hist(np.log10(vals), bins=20, alpha=0.55,
                     color=color, edgecolor='white', lw=0.5,
                     label=f'{label}  (n={len(vals)}, med={np.median(vals):.2e})')

ax_hist.axvline(np.log10(0.1), color='gray', ls='--', lw=1.5, label='|λ|=0.1')
ax_hist.axvline(np.log10(1.0), color='orange', ls='--', lw=1.5, label='|λ|=1.0')
ax_hist.set_xlabel('log₁₀|λ|')
ax_hist.set_ylabel('Count')
ax_hist.set_title('(f) Distribution of |λ| at selected k\n(all betas × seeds)')
ax_hist.legend(fontsize=7)
ax_hist.grid(True, alpha=0.3)

# (g) scatter: eigenvalue at knee/gap vs beta
for beta in BETAS:
    r = results[beta]
    c = BETA_COLORS[beta]
    for v in r['eig_at_knee']:
        ax_scat.scatter(beta, np.log10(v + 1e-30), color=c, s=50, marker='o',
                        alpha=0.8, zorder=3)
    if r['gap_eig'] is not None:
        ax_scat.scatter(beta, np.log10(r['gap_eig'] + 1e-30), color=c,
                        s=80, marker='v', alpha=0.8, zorder=4)

ax_scat.axhline(np.log10(0.1), color='gray', ls='--', lw=1.2, label='|λ|=0.1')
ax_scat.axhline(np.log10(1.0), color='orange', ls='--', lw=1.2, label='|λ|=1.0')
ax_scat.set_xlabel('β')
ax_scat.set_ylabel('log₁₀|λ|')
ax_scat.set_title('(g) |λ| at selected k vs β\n(● knee, ▼ spectral-gap, epoch≈100)')
ax_scat.legend(fontsize=8)
ax_scat.grid(True, alpha=0.3)

# (h) spectral-gap rank vs epoch per beta
EP_COLORS_MAP = {0: '#1f77b4', 50: '#ff7f0e', 100: '#2ca02c',
                 200: '#d62728', 300: '#9467bd'}
for beta in BETAS:
    r = results[beta]
    c = BETA_COLORS[beta]
    ep_list, gr_list = [], []
    for ep in REF_EPOCHS:
        grs = r['gap_ranks_by_ep'].get(ep, [])
        if grs:
            ep_list.append(ep)
            gr_list.append(np.mean(grs))
    if ep_list:
        ax_gap_k.plot(ep_list, gr_list, 'o-', color=c, lw=1.5, ms=6,
                      label=f'β={beta}')

ax_gap_k.set_xlabel('Epoch')
ax_gap_k.set_ylabel('Spectral-gap rank k_gap')
ax_gap_k.set_title('(h) Spectral-gap rank vs epoch  (per β)')
ax_gap_k.legend(fontsize=7, ncol=2)
ax_gap_k.grid(True, alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, 'k_eigen_analysis_v2.png')
fig.savefig(out, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'\nSaved → {out}')

# ── Summary table ────────────────────────────────────────────────────────────
print('\n' + '='*75)
print('SUMMARY: k selection per beta (epoch≈100, avg over seeds)')
print('='*75)
print(f"{'β':>5} | {'gap_k':>6} {'|λ_gap|':>10} | {'knee_k':>7} {'|λ_knee|':>10} | "
      f"{'std@knee_k':>10}")
print('-'*75)
for beta in BETAS:
    r = results[beta]
    gk = r['gap_rank']  if r['gap_rank'] else '?'
    ge = f"{r['gap_eig']:.2e}" if r['gap_eig'] else '     N/A'
    kk = r['knee_k']
    ke = f"{np.mean(r['eig_at_knee']):.2e}" if r['eig_at_knee'] else '     N/A'
    ki = K_VALUES.index(kk)
    sd = f"{r['mean_stds'][ki]:.3f}" if not np.isnan(r['mean_stds'][ki]) else '  NaN'
    print(f"  β={beta:>3} | k={gk:>3}   {ge:>10} | k={kk:>3}     {ke:>10} | {sd:>10}")
