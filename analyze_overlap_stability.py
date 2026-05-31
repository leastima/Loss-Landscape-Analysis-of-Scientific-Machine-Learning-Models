"""
For each (beta, k): find the minimum k such that, after the initial descent,
consecutive peak-to-valley oscillations stay < THRESH.

Definition of oscillation amplitude:
  - Use t1=100 as the reference epoch (shows the most oscillation in practice).
  - After initial SKIP_REL epochs (skip the first drop), collect the overlap series.
  - Find local extrema (sign change in consecutive differences).
  - Amplitude = mean |value_at_extremum(i+1) - value_at_extremum(i)|
    (i.e. mean swing between consecutive peaks and troughs).
  - Take MAX across seeds (worst case).
"""
import os, re, warnings
import numpy as np
warnings.filterwarnings("ignore")

OUT_BASE   = "output/ftop_dense"
BETAS      = [5, 10, 20, 30, 40, 50, 70, 100, 150]
SEEDS      = [0, 1, 2]
K_VALUES   = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
T1_TARGET  = 100    # reference epoch that best shows oscillation
SKIP_REL   = 30     # skip first 30 relative epochs after t1 (initial drop)
THRESH     = 0.2


def run_dir(beta, seed):
    return os.path.join(OUT_BASE,
                        f"convection_beta_{float(beta):.1f}_seed{seed}_original")


def list_snaps(d):
    if not os.path.isdir(d):
        return []
    return sorted(
        int(re.match(r"^snap_e(\d{4})\.npz$", f).group(1))
        for f in os.listdir(d)
        if re.match(r"^snap_e(\d{4})\.npz$", f)
    )


def load_Q(d, ep):
    path = os.path.join(d, f"snap_e{ep:04d}.npz")
    if not os.path.exists(path):
        return None
    try:
        arr = np.load(path, allow_pickle=True)["ritz_vecs_qr"]
        bad = ~np.all(np.isfinite(arr), axis=0)
        arr = arr[:, ~bad] if bad.any() else arr
        return arr.astype(np.float32) if arr.shape[1] > 0 else None
    except Exception:
        return None


def ovelap(Q1, Q2, k):
    k_eff = min(k, Q1.shape[1], Q2.shape[1])
    if k_eff == 0:
        return np.nan
    A = Q1[:, :k_eff].astype(np.float64).T @ Q2[:, :k_eff].astype(np.float64)
    v = float(np.nansum(A ** 2)) / k_eff
    return v if np.isfinite(v) else np.nan


def oscillation_amp(series):
    """
    Mean absolute difference between consecutive local extrema (peaks & troughs).
    If no oscillation detected, returns range of the series.
    """
    arr = np.array(series, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return np.nan
    diffs = np.diff(arr)
    extrema = [arr[i] for i in range(1, len(diffs))
               if diffs[i-1] * diffs[i] < 0]
    if len(extrema) < 2:
        return float(np.max(arr) - np.min(arr))
    return float(np.mean(np.abs(np.diff(extrema))))


# ── Main computation ──────────────────────────────────────────────────────────
# amp_table[beta][seed][k] = oscillation amplitude (float)
amp_table = {beta: {seed: {} for seed in SEEDS} for beta in BETAS}

for beta in BETAS:
    for seed in SEEDS:
        d = run_dir(beta, seed)
        epochs = list_snaps(d)
        if not epochs:
            print(f"  [SKIP] beta={beta} seed={seed}")
            continue

        # Load all Q once for this run
        Q_dict = {}
        for ep in epochs:
            q = load_Q(d, ep)
            if q is not None:
                Q_dict[ep] = q
        avail = sorted(Q_dict)
        if not avail:
            continue

        # Find actual t1 epoch closest to T1_TARGET
        t1_actual = min(avail, key=lambda x: abs(x - T1_TARGET))
        Q1 = Q_dict[t1_actual]

        # Compute overlap series for all k values at once
        ovs = {k: [] for k in K_VALUES}
        for ep in avail:
            Q2 = Q_dict[ep]
            rel = ep - t1_actual
            for k in K_VALUES:
                ovs[k].append((rel, ovelap(Q1, Q2, k)))

        # Extract post-descent series and compute amplitude per k
        for k in K_VALUES:
            series = [v for (rel, v) in ovs[k] if rel >= SKIP_REL]
            amp_table[beta][seed][k] = oscillation_amp(series)

        del Q_dict
    print(f"beta={beta:3d} done")

# ── Print results ─────────────────────────────────────────────────────────────
print()
print(f"Oscillation amplitude (t1≈{T1_TARGET}, max over {len(SEEDS)} seeds, after {SKIP_REL} rel-epochs)")
print(f"Threshold = {THRESH}")
print()
print(f"{'':>5}  " + "  ".join(f"k={k:3d}" for k in K_VALUES))
print("─" * (7 + 9 * len(K_VALUES)))

min_k_result = {}

for beta in BETAS:
    row = []
    for k in K_VALUES:
        vals = [amp_table[beta][s][k] for s in SEEDS
                if k in amp_table[beta][s] and np.isfinite(amp_table[beta][s][k])]
        worst = float(np.max(vals)) if vals else np.nan
        row.append(worst)

    found_k = next((k for k, r in zip(K_VALUES, row)
                    if np.isfinite(r) and r < THRESH), None)
    min_k_result[beta] = found_k

    row_str = "  ".join(f"{r:6.3f}" if np.isfinite(r) else "   nan" for r in row)
    marker = (f"  ← min k = {found_k}" if found_k
              else f"  ← never < {THRESH} in k≤100")
    print(f"β={beta:3d}  {row_str}{marker}")


# ── Min-k for multiple thresholds ─────────────────────────────────────────────
def find_min_k_for_thresh(beta, thresh):
    row = []
    for k in K_VALUES:
        vals = [amp_table[beta][s][k] for s in SEEDS
                if k in amp_table[beta][s] and np.isfinite(amp_table[beta][s][k])]
        worst = float(np.max(vals)) if vals else np.nan
        row.append(worst)
    return next((k for k, r in zip(K_VALUES, row)
                 if np.isfinite(r) and r < thresh), None)


# ── Eigenvalue counts (epoch 100~300) ─────────────────────────────────────────
def count_eigs_above(beta, thresh_eig, epoch_range=(100, 300)):
    counts = []
    for seed in SEEDS:
        d = run_dir(beta, seed)
        snaps = [ep for ep in list_snaps(d)
                 if epoch_range[0] <= ep <= epoch_range[1]]
        for ep in snaps:
            path = os.path.join(d, f"snap_e{ep:04d}.npz")
            try:
                eigs = np.load(path, allow_pickle=True)["ritz_eigs"]
                counts.append(int(np.sum(np.abs(eigs) >= thresh_eig)))
            except Exception:
                pass
    return float(np.mean(counts)) if counts else np.nan


# ── Combined summary table ────────────────────────────────────────────────────
THRESHOLDS = [0.2, 0.1, 0.05]

print()
print("=" * 75)
print("Combined Summary Table")
print(f"  Oscillation amplitude: max over {len(SEEDS)} seeds, t1≈{T1_TARGET}, skip first {SKIP_REL} rel-epochs")
print(f"  Eigenvalue counts: mean over seeds & epochs 100~300")
print("=" * 75)

header = (f"{'β':>5}  "
          + "  ".join(f"min_k(<{t})" for t in THRESHOLDS)
          + "  " + f"{'#|λ|≥10':>8}  {'#|λ|≥1':>8}")
print(header)
print("─" * len(header))

def min_k_for_energy(beta, frac, epoch_range=(100, 300)):
    """Mean min k such that top-k |eigenvalues| account for >= frac of total sum."""
    ks = []
    for seed in SEEDS:
        d = run_dir(beta, seed)
        snaps = [ep for ep in list_snaps(d)
                 if epoch_range[0] <= ep <= epoch_range[1]]
        for ep in snaps:
            path = os.path.join(d, f"snap_e{ep:04d}.npz")
            try:
                eigs = np.load(path, allow_pickle=True)["ritz_eigs"]
                eigs_sorted = np.sort(np.abs(eigs))[::-1]
                total = eigs_sorted.sum()
                if total == 0:
                    continue
                cumfrac = np.cumsum(eigs_sorted) / total
                k_needed = int(np.searchsorted(cumfrac, frac) + 1)
                ks.append(k_needed)
            except Exception:
                pass
    return float(np.mean(ks)) if ks else np.nan


ENERGY_FRACS = [0.90, 0.99, 0.999]

print()
h1 = f"{'β':>5}"
h1 += "".join(f"  k(<{t})" for t in THRESHOLDS)
h1 += f"  {'#|λ|≥10':>8}  {'#|λ|≥1':>8}"
h1 += "".join(f"  k(>{f*100:.1f}%)" for f in ENERGY_FRACS)
print(h1)
print("─" * len(h1))

for beta in BETAS:
    min_ks   = [find_min_k_for_thresh(beta, t) for t in THRESHOLDS]
    n10      = count_eigs_above(beta, 10.0)
    n1       = count_eigs_above(beta,  1.0)
    ek_vals  = [min_k_for_energy(beta, f) for f in ENERGY_FRACS]

    mk_strs  = [f"{k:6d}" if k else f"{'  >100':>6}" for k in min_ks]
    ek_strs  = [f"{v:8.1f}" if np.isfinite(v) else f"{'  nan':>8}" for v in ek_vals]
    print(f"β={beta:3d}  {'  '.join(mk_strs)}  {n10:8.1f}  {n1:8.1f}  {'  '.join(ek_strs)}")
