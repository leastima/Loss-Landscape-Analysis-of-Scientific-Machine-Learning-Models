#!/usr/bin/env python3
"""
plot_hessian_spectra.py
========================
For each optimizer (adam, sgd, lbfgs), randomly sample up to N_SAMPLE models
that have precomputed density_data.npz, then plot their Hessian spectrum
using the same style as spectral_densities.ipynb.

Output: output/hessian_spectra/{opt}/{opt}_{idx:03d}_<config>.pdf
"""
import os, re, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation
from pathlib import Path

# ─── config ────────────────────────────────────────────────────────────────
REPO      = Path(__file__).parent
OUT       = REPO / "output" / "hessian_spectra"
OPTS      = ["adam", "sgd", "lbfgs"]
N_SAMPLE  = 100
SEED      = 42

# use narrow sigma everywhere so λ_zd lines align with visible density zeros
SIGMA_SQ  = 1e-5
Y_CUTOFF  = 1e-8
LINTHRESH = 1
PAD_RATIO = 0.1
N_RUNS    = 10    # hessian_comp.density(num_run=10)
N_EIG     = 100   # eigvals per run  →  1000 total per component

# ─── generate_density: identical to notebook ─────────────────────────────
def generate_density(eigenvalues, weights,
                     num_grid_points=int(1e5),
                     sigma_squared=SIGMA_SQ,
                     boundary_margin=1e-3):
    def gaussian(x, x0, variance):
        return np.exp(-(x0 - x)**2 / (2.0 * variance)) / np.sqrt(2 * np.pi * variance)

    eigenvalues = np.array(eigenvalues).real
    weights     = np.array(weights).real
    num_runs, num_eigvals = eigenvalues.shape

    lambda_max = np.mean(np.max(eigenvalues, axis=1)) + boundary_margin
    lambda_min = np.mean(np.min(eigenvalues, axis=1)) - boundary_margin

    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1)
    sigma       = sigma_squared * max(1, (lambda_max - lambda_min))

    # vectorised over grid points (avoids O(G*K) Python loop)
    densities = np.zeros((num_runs, num_grid_points))
    for i in range(num_runs):
        diff = eigenvalues[i, :][None, :] - grid_points[:, None]  # (G, K)
        convs = np.exp(-diff**2 / (2.0 * sigma)) / np.sqrt(2 * np.pi * sigma)
        densities[i] = (convs * weights[i, :][None, :]).sum(axis=1)

    densities = np.mean(densities, axis=0)
    densities = densities / (np.sum(densities) * grid_length)
    return densities, grid_points


# ─── x-axis limits (notebook logic) ─────────────────────────────────────
def compute_xlim(grid, density, y_cutoff=Y_CUTOFF, pad=PAD_RATIO):
    idx = np.argwhere(density >= y_cutoff)
    if len(idx) < 2:
        return grid[0], grid[-1]
    xlim_lower = grid[idx[0][0]]
    xlim_upper = grid[idx[-1][0]]

    if xlim_lower != 0:
        lower_exp = np.floor(np.log10(abs(xlim_lower)))
        if xlim_lower < 0:
            xlim_lower = -10 ** (lower_exp + 1)
        else:
            xlim_lower = 10 ** lower_exp
    if xlim_lower <= 0 and xlim_lower > -0.5:
        xlim_lower = -0.5

    if xlim_upper != 0:
        upper_exp = np.floor(np.log10(abs(xlim_upper)))
        xlim_upper = np.ceil(xlim_upper / 10**upper_exp) * 10**upper_exp
    xlim_upper *= (1 + pad)
    return xlim_lower, xlim_upper


# ─── discovery ───────────────────────────────────────────────────────────
def find_models(opt_name):
    base = REPO / "output" / opt_name
    if not base.exists():
        return []
    found = []
    for p in base.rglob("density_data.npz"):
        d = p.parent
        if (d / "base_metrics.npy").exists():
            found.append(d)
    return found


def parse_config(path: Path) -> dict:
    cfg = {}
    for part in path.parts:
        m = re.match(r"w(\d+)_d(\d+)", part)
        if m:
            cfg["w"], cfg["d"] = m.group(1), m.group(2)
        m = re.match(r"N_f_(\d+)", part)
        if m:
            cfg["nf"] = m.group(1)
        m = re.match(r"beta_([0-9.]+)", part)
        if m:
            cfg["beta"] = m.group(1)
        if part in ("convection", "diffusion", "reaction", "system_convection"):
            cfg["sys"] = part
    # numres sweep uses fixed w=50 d=4; fill in if missing
    if "w" not in cfg:
        cfg["w"] = "50"
    if "d" not in cfg:
        cfg["d"] = "4"
    return cfg

def find_gap(
    slq_d:     np.ndarray,
    slq_g:     np.ndarray,
    eps_ratio: float = 1e-6,
    min_width: float = 1.0,
) -> tuple[float, float]:
    """Find the first spectral gap on the positive axis.

    A gap is a contiguous region where ρ(λ) < eps_ratio · max(ρ) AND
    whose physical width (in λ units) exceeds min_width.

    Parameters
    ----------
    slq_d     : 1-D density array from generate_density.
    slq_g     : corresponding grid points (same length).
    eps_ratio : density threshold relative to peak.
    min_width : minimum gap width in eigenvalue units.  Default 1.0.

    Returns
    -------
    lam_left  : left edge of the gap (first point below threshold).
    lam_right : right edge of the gap (first point above threshold again,
                or last grid point if gap extends to the end).
    Both are np.nan if no qualifying gap is found.
    """
    slq_d = np.asarray(slq_d).ravel()
    slq_g = np.asarray(slq_g).ravel()

    peak = float(np.max(slq_d))
    if peak <= 0:
        return float('nan'), float('nan')
    thr = eps_ratio * peak

    msk = slq_g > 0
    gp, dp = slq_g[msk], slq_d[msk]
    if len(gp) < 2:
        return float('nan'), float('nan')

    grid_spacing = float(gp[1] - gp[0])

    below  = (dp < thr)
    padded = np.concatenate([[False], below, [False]])
    diff   = np.diff(padded.astype(np.int8))
    starts = np.where(diff ==  1)[0]
    ends   = np.where(diff == -1)[0]

    for s, e in zip(starts, ends):
        width = float(gp[min(e, len(gp)-1)] - gp[s])
        if width >= min_width:
            lam_left  = float(gp[s])
            lam_right = float(gp[min(e, len(gp)-1)])
            return lam_left, lam_right

    return float('nan'), float('nan')

# ─── single-model plot ────────────────────────────────────────────────────
def plot_spectrum(density_path: Path, out_path: Path):
    mpl.rcParams.update({'font.size': 12})

    d   = np.load(density_path, allow_pickle=True)
    m   = np.load(density_path.parent / "base_metrics.npy", allow_pickle=True).item()

    # reshape flat (1000,) → (10 runs, 100 eigvals)
    ev_flat = np.array(d["eigen_total"]).real.ravel()
    wt_flat = np.array(d["weight_total"]).real.ravel()
    total   = len(ev_flat)
    n_runs  = N_RUNS
    n_eig   = total // n_runs
    ev = ev_flat.reshape(n_runs, n_eig)
    wt = wt_flat.reshape(n_runs, n_eig)

    # same narrow sigma for both plot and λ_zd so the lines align with visible zeros
    density, grid = generate_density(ev, wt, sigma_squared=SIGMA_SQ)

    k_stored = int(m["k"])

    

    xlim_lower, xlim_upper = compute_xlim(grid, density)

    cfg   = parse_config(density_path.parent)
    w     = cfg.get("w", "50")
    depth = cfg.get("d", "4")
    nf    = cfg.get("nf", "?")
    beta  = cfg.get("beta", "?")
    sys_  = cfg.get("sys", "")
    title = f"β={beta}, nf={nf}, w={w}, d={depth}  |  stored k={k_stored}"
    if sys_:
        title = f"[{sys_}]  " + title

    # n_params for PINN(input_dim=2, hidden=w, output=1, num_layer=d)
    wi, di = int(w), int(depth)
    n_params = 3 * wi + (di - 2) * wi * (wi + 1) + (wi + 1)

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.semilogy(grid, density, color="tab:blue", linestyle="solid",
                label="Hessian spectral density")

    # symlog x-axis (notebook style: linthresh=1)
    ax.set_xscale("symlog", linthresh=LINTHRESH)
    ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))

    ax.set_ylim(bottom=Y_CUTOFF)
    ax.set_xlim(left=xlim_lower, right=xlim_upper)

    # ── helper: find λ such that n_params × weight_above ≈ k_target ──────
    # Use cumulative integral of the density (positive side) from right to left.
    pos_mask = grid > 0
    gpos, dpos = grid[pos_mask], density[pos_mask]
    dx = float(gpos[1] - gpos[0]) if len(gpos) > 1 else 1.0
    # cumulative mass from right (descending)
    cum_from_right = np.cumsum(dpos[::-1]) * dx  # fraction of spectral mass
    cum_from_right = cum_from_right[::-1]          # realign to ascending grid

    def lam_for_k(k_target):
        """λ such that n_params × ∫_{λ}^{∞} ρ dλ' ≈ k_target (positive axis)."""
        frac = k_target / n_params
        idx = np.where(cum_from_right >= frac)[0]
        return float(gpos[idx[0]]) if len(idx) else float('nan')

    # ── dashed lines at the RIGHT edge of each gap window ──────────────────
    # ── single dashed line: ε=1e-10 gap window right edge ──────────────────
    _, lam_right = find_gap(density, grid, eps_ratio=1e-10, min_width=1.0)
    if not np.isnan(lam_right):
        mean_weight_above = float(np.mean(
            [wt[i][ev[i] > lam_right].sum() for i in range(ev.shape[0])]
        ))
        k_eps = int(round(n_params * mean_weight_above))
        ax.axvline(lam_right, color="crimson", ls="dashed", lw=1.5,
                   label=f"λ={lam_right:.3g}  k={k_eps}")

    ax.set_ylabel("Density")
    ax.set_xlabel("Eigenvalue")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=9, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ─── main ────────────────────────────────────────────────────────────────
def main():
    random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    for opt in OPTS:
        models  = find_models(opt)
        n_avail = len(models)
        n_draw  = min(N_SAMPLE, n_avail)
        sampled = random.sample(models, n_draw)
        print(f"{opt}: {n_avail} available → drawing {n_draw}")

        opt_dir = OUT / opt
        opt_dir.mkdir(parents=True, exist_ok=True)

        for idx, mdir in enumerate(sampled):
            cfg = parse_config(mdir)
            tag = f"w{cfg.get('w','50')}_d{cfg.get('d','4')}_nf{cfg.get('nf','?')}_b{cfg.get('beta','?')}"
            out_file = opt_dir / f"{opt}_{idx+1:03d}_{tag}.pdf"
            try:
                plot_spectrum(mdir / "density_data.npz", out_file)
            except Exception as e:
                print(f"  [WARN] {mdir.name}: {e}")
            if (idx + 1) % 20 == 0:
                print(f"  {opt}: {idx+1}/{n_draw} done")

        print(f"  saved {n_draw} plots → {opt_dir}")

    print(f"\nAll done → {OUT}")


if __name__ == "__main__":
    main()
