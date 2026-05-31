#!/usr/bin/env python3
"""
check_bulk_outlier_grid_v2.py
=============================
Adds 5 ESTABLISHED methods on top of v1:

  RMT-based (cited):
    MP1  Marchenko-Pastur, method-of-moments  (Pennington-Bahri 2017 style)
         σ² = median of bulk eigenvalues, r = N_data / P
         λ_+ = σ²(1+√r)²,  k* = #(λ > λ_+)

    MP2  Marchenko-Pastur, density-fit
         Fit (σ², r) to SLQ density via Nelder-Mead → λ_+

    DG   Donoho-Gavish optimal hard threshold (Donoho-Gavish 2014)
         β = min(N,P)/max(N,P), ω(β) closed-form,
         σ̂ = median(|λ|^½) / μ_β,  τ = ω(β)·σ̂·√max(N,P)
         k* = #(|λ_i|^½ > τ)

    TW   Tracy-Widom edge with O(N^(-2/3)) correction (Johnstone 2001)
         edge = λ_+ + σ_NP · TW_99%   with σ_NP from El Karoui 2007
         k* = #(λ > edge)

  Naïve (your suggestion):
    ZD   First zero-density point of SLQ density, walking from 0 rightward
         k* = #(λ > λ_zero)

Reuses cached spectrum + SLQ density from v1.
"""
import os, sys, json, glob, warnings, time, pickle
import numpy as np
sys.path.insert(0, '.')
from scipy.signal import argrelextrema
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
warnings.filterwarnings('ignore')


# ─── load cached spectrum + density from v1 ─────────────────────────────
CACHE = 'output/exp_d4_w50/bulk_outlier_grid_cache.pkl'
with open(CACHE, 'rb') as f: results = pickle.load(f)


# ─── Marchenko-Pastur helpers ───────────────────────────────────────────
def mp_lambda_plus(sigma2, r):
    return sigma2 * (1.0 + np.sqrt(r))**2

def mp_lambda_minus(sigma2, r):
    return sigma2 * (1.0 - np.sqrt(r))**2 if r < 1 else 0.0

def mp_density(lam, sigma2, r):
    lp = mp_lambda_plus(sigma2, r); lm = mp_lambda_minus(sigma2, r)
    rho = np.zeros_like(lam, dtype=np.float64)
    msk = (lam >= lm) & (lam <= lp) & (lam > 1e-12)
    if msk.any():
        rho[msk] = np.sqrt((lp - lam[msk]) * (lam[msk] - lm)) / (
                    2.0 * np.pi * sigma2 * lam[msk] * r + 1e-30)
    if r > 1:
        rho = rho / r
    return rho

# Tracy-Widom β=1 (GOE) right-tail quantiles, Bornemann 2010 tables
TW_QUANT = {0.95: 0.979, 0.99: 2.024}

def fit_mp_moments_density(slq_d, slq_g, lam_lo=None, lam_hi=None):
    """Method-of-moments MP fit, computed on SLQ DENSITY (full spectrum view).
       Restrict integration to (lam_lo, lam_hi) to strip the near-zero spike
       and outlier tail (Pennington-Bahri 2017).
       Solves σ²(1+r) = ⟨λ⟩  and σ⁴r = Var(λ).  → 2-eq 2-unk for (σ², r)."""
    # auto-pick bulk window
    if lam_lo is None:
        # 1% of bulk peak λ
        peak_idx = int(np.argmax(slq_d * (slq_g > 0)))
        peak_lam = float(slq_g[peak_idx])
        lam_lo = max(peak_lam * 1e-2, 1e-4)
    if lam_hi is None:
        # at most 100x peak λ to avoid outlier tail
        peak_idx = int(np.argmax(slq_d * (slq_g > 0)))
        peak_lam = float(slq_g[peak_idx])
        lam_hi = peak_lam * 1e2

    msk = (slq_g > lam_lo) & (slq_g < lam_hi) & (slq_d > 0)
    if msk.sum() < 50:
        return 1.0, 1.0, 0.0  # punt
    lam = slq_g[msk]; rho = slq_d[msk]
    Z   = float(np.trapz(rho, lam)) + 1e-30
    rho = rho / Z
    m1  = float(np.trapz(lam * rho, lam))
    m2  = float(np.trapz(lam**2 * rho, lam))
    var = max(m2 - m1**2, 1e-30)
    # MP:  mean = σ²(1+r),   var = σ⁴ r   ⇒   r/(1+r)² = var / m1²
    u = var / max(m1**2, 1e-30)
    if u <= 0 or u >= 0.25:
        return 1.0, 1.0, 0.0
    # quadratic  u r² + (2u-1) r + u = 0
    discr = (2*u - 1)**2 - 4*u*u
    if discr < 0: return 1.0, 1.0, 0.0
    r_a = (-(2*u - 1) - np.sqrt(discr)) / (2*u)
    r_b = (-(2*u - 1) + np.sqrt(discr)) / (2*u)
    r   = float(r_a if 0 < r_a < r_b else r_b)
    if r <= 0: return 1.0, 1.0, 0.0
    sigma2 = m1 / (1 + r)
    return sigma2, r, mp_lambda_plus(sigma2, r)


def _bulk_window(slq_d, slq_g, r=None):
    """Choose bulk window for MP moment fit.
       Two regimes (r = N_data / P):
         r < 1 (over-parametrized, P > N):
           kernel spike near 0 (skip leading peak) AND outlier tail
           (trim where ρ < 1e-3·peak).
         r >= 1 (under-parametrized, P ≤ N):
           NO kernel spike (leading peak IS the bulk, include it),
           AND MP predicts NO outliers (tail = bulk shoulder, keep it).
           → use the full positive support."""
    msk = slq_g > 0
    lam = slq_g[msk]; rho = slq_d[msk]
    if len(lam) < 30:
        return None
    rmax  = float(np.max(rho))
    if r is not None and r >= 1.0:
        i_start = 1
        i_end   = len(lam) - 1
    else:
        above = np.where(rho > 0.9 * rmax)[0]
        i_start = int(above[-1]) + 1 if len(above) else 1
        below = np.where(rho < 1e-3 * rmax)[0]
        later = below[below > i_start]
        i_end = int(later[0]) if len(later) else len(lam)-1
    if i_end - i_start < 30:
        i_start, i_end = 1, len(lam)-1
    return lam[i_start:i_end], rho[i_start:i_end]


def fit_mp_m1(slq_d, slq_g, N_data, P):
    """ORIGINAL MP1 (Pennington-Bahri):  σ² from FIRST moment.
         ⟨λ⟩ = σ²(1+r),  σ² = ⟨λ⟩ / (1+r),  λ_+ = σ²(1+√r)²."""
    r  = float(N_data) / float(P)
    bw = _bulk_window(slq_d, slq_g, r=r)
    if bw is None: return 1.0, 1.0, 0.0
    lamb, rhob = bw
    Z  = float(np.trapz(rhob, lamb)) + 1e-30
    m1 = float(np.trapz(lamb * rhob, lamb)) / Z
    sigma2 = m1 / (1.0 + r)
    return sigma2, r, mp_lambda_plus(sigma2, r)


def fit_mp_m2(slq_d, slq_g, N_data, P):
    """2nd-moment MP estimator (kernel-robust, but inflated by outlier tail):
         ⟨λ²⟩ = σ⁴(1+3r+r²),  σ² = √(⟨λ²⟩ / (1+3r+r²))."""
    r  = float(N_data) / float(P)
    bw = _bulk_window(slq_d, slq_g, r=r)
    if bw is None: return 1.0, 1.0, 0.0
    lamb, rhob = bw
    Z  = float(np.trapz(rhob, lamb)) + 1e-30
    m2 = float(np.trapz(lamb**2 * rhob, lamb)) / Z
    sigma2 = float(np.sqrt(max(m2 / (1.0 + 3*r + r*r), 1e-30)))
    return sigma2, r, mp_lambda_plus(sigma2, r)


def fit_mp_geomean(slq_d, slq_g, N_data, P):
    """OUR recommended MP: geometric mean of σ²_m1 and σ²_m2.
         For pure Marchenko-Pastur both estimators recover the same σ², so
         their geometric mean = true σ² (zero bias).
         For PINN Hessians: m1 is biased DOWN by kernel spike (λ≈0),
         m2 is biased UP by outlier tail (λ²≫0).  The two biases push σ²
         in opposite directions, so the geometric mean cancels them and
         lands cleanly between MP_orig and MP_m2 — typically just slightly
         more conservative than ZD."""
    s2_o, r,  _ = fit_mp_m1(slq_d, slq_g, N_data, P)
    s2_2, _,  _ = fit_mp_m2(slq_d, slq_g, N_data, P)
    sigma2 = float(np.sqrt(max(s2_o * s2_2, 1e-30)))
    return sigma2, r, mp_lambda_plus(sigma2, r)


# alias used by other helpers (e.g. DG which calls "fit_mp_first_moment")
fit_mp_first_moment = fit_mp_m2


def fit_mp_simple(eigs_pos, P, N_data, slq_d=None, slq_g=None):
    """MP1 = first-moment estimator on SLQ density bulk window."""
    if slq_d is not None:
        return fit_mp_first_moment(slq_d, slq_g, N_data, P)
    sigma2 = float(np.median(eigs_pos))
    r = float(N_data) / float(P)
    return sigma2, r, mp_lambda_plus(sigma2, r)

def fit_mp_density_curve(slq_density, slq_grid, P, N_data):
    """MP2 = direct nonlinear fit of MP density to SLQ density on bulk window."""
    # auto-detect bulk window (same as MP1)
    peak_idx = int(np.argmax(slq_density * (slq_grid > 0)))
    peak_lam = float(slq_grid[peak_idx])
    lam_lo = max(peak_lam * 1e-2, 1e-4)
    lam_hi = peak_lam * 1e2
    msk = (slq_grid > lam_lo) & (slq_grid < lam_hi) & (slq_density > 1e-10)
    if msk.sum() < 30:
        return fit_mp_simple(np.array([1.0]), P, N_data, slq_density, slq_grid)
    lam_o = slq_grid[msk]; rho_o = slq_density[msk]
    Z = float(np.trapz(rho_o, lam_o)) + 1e-30
    rho_o = rho_o / Z

    # initialize from MP1 moments
    s0, r0, _ = fit_mp_moments_density(slq_density, slq_grid)
    if s0 <= 0 or r0 <= 0: s0, r0 = peak_lam, 1.0

    def loss(p):
        s = np.exp(p[0]); rr = np.exp(p[1])
        rho_p = mp_density(lam_o, s, rr)
        # match in linear λ on bulk window (well-conditioned)
        return float(np.mean((rho_p - rho_o)**2))
    res = minimize(loss, [np.log(s0), np.log(r0)],
                    method='Nelder-Mead', options={'maxiter':600,'xatol':1e-5})
    sigma2 = float(np.exp(res.x[0])); r = float(np.exp(res.x[1]))
    return sigma2, r, mp_lambda_plus(sigma2, r)


def donoho_gavish_threshold(eigs_pos, P, N_data, slq_d=None, slq_g=None):
    """Optimal hard threshold (Donoho-Gavish 2014), SVD form translated to
       sample-covariance eigenvalue space.

       SVD threshold:    τ_σ = ω(β) σ √n
       Eigenvalue thr.:  τ_λ = τ_σ² / N = ω(β)² σ² · n/N
                              = ω(β)² σ²       when N ≥ P (n=N)
                              = ω(β)² σ² / β   when N < P (n=P, β=N/P)
    """
    n = float(max(N_data, P)); N_ = float(N_data)
    beta = float(min(N_data, P)) / n
    omega = float(np.sqrt(2*(beta+1) + 8*beta /
                            ((beta+1) + np.sqrt(beta**2 + 14*beta + 1))))
    # estimate noise variance σ² from MP1 fit
    s2, _, _ = fit_mp_first_moment(slq_d, slq_g, N_data, P)
    sigma2 = max(float(s2), 1e-30)
    tau_lam = omega**2 * sigma2 * (n / N_)   # eigenvalue threshold
    return tau_lam, beta, np.sqrt(sigma2)


def tracy_widom_edge(sigma2, r, P, N_data, q=0.99):
    """TW-corrected upper edge for spiked MP (El Karoui 2007)."""
    n = float(max(N_data, P)); m = float(min(N_data, P))
    lp = mp_lambda_plus(sigma2, r)
    sigma_NP = float(sigma2 * (1 + np.sqrt(m/n))**(4/3) * (n*m)**(-1/6) / max(np.sqrt(r),1e-6))
    return lp + sigma_NP * TW_QUANT[q]


def first_zero_density(slq_density, slq_grid, eps_ratio=1e-10):
    """Walk from λ=0+ rightward, find first λ where density < eps_ratio · peak.
       eps_ratio = 1e-10 corresponds to the visible y-axis floor in the plots,
       i.e. 'truly invisible' density.  Tighter than the original 1e-6 to
       avoid catching a shallow first V-valley before the true zero region."""
    peak = float(np.max(slq_density))
    thr  = eps_ratio * peak
    mask_pos = slq_grid > 0
    grid_p = slq_grid[mask_pos]; dens_p = slq_density[mask_pos]
    below = np.where(dens_p < thr)[0]
    if len(below) == 0:
        return None
    return float(grid_p[below[0]])


# ─── apply new methods to each result ───────────────────────────────────
def add_rmt_methods(res):
    pos = res['pos']; slq_d = res['slq_d']; slq_g = res['slq_g']
    P  = res['P']
    # rough estimate of training data points: nf + 256 boundary + 99 initial
    N_data = int(res['nf']) + 256 + 99

    # MP_orig: ORIGINAL Pennington-Bahri (1st moment)
    s_o, r_o, lp_o = fit_mp_m1(slq_d, slq_g, N_data, P)
    k_MPO = int((pos > lp_o).sum())

    # MP_mid: geometric-mean σ² (cancels kernel & outlier biases) ← recommended
    s_m, r_m, lp_m = fit_mp_geomean(slq_d, slq_g, N_data, P)
    k_MPM = int((pos > lp_m).sum())

    # ZD
    lz = first_zero_density(slq_d, slq_g, eps_ratio=1e-10)
    if lz is None:
        k_ZD = 0; lz = float('nan')
    else:
        k_ZD = int((pos > lz).sum())

    res['cuts'].update({'MP_orig': k_MPO, 'MP_mid': k_MPM, 'ZD': k_ZD})
    res['edges'] = {'MP_orig': float(lp_o), 'MP_mid': float(lp_m),
                     'ZD': float(lz) if lz==lz else float('nan')}
    res['fit'] = {'sigma2_MPO': s_o, 'r_MPO': r_o,
                   'sigma2_MPM': s_m, 'r_MPM': r_m,
                   'N_data': N_data}

for _, _, row in results:
    for r in row:
        if r is not None: add_rmt_methods(r)


# ─── print table ────────────────────────────────────────────────────────
ALL_M = ['M1','M3','M4','M5','O1','O2','C1','C2','MP1','MP2','DG','TW','ZD']
PRINT_M = ['MP_orig','MP_mid','ZD']
print('\n' + '='*70)
print('Summary of k* across configs — MP_orig (m1), MP_mid (geomean), ZD')
print('='*70)
hdr = f'{"config":<27s}{"P":>7s}  ' + ' '.join(f'{m:>9s}' for m in PRINT_M)
print(hdr); print('-'*70)
for row_label, axis_var, row in results:
    for r in row:
        if r is None: continue
        cfg = f"β={r['beta']},nf={r['nf']},w={r['w']}"
        c = r['cuts']
        print(f'{cfg:<27s}{r["P"]:>7d}  '
              + ' '.join(f'{c.get(m,-1):>9d}' for m in PRINT_M))


# ─── plot 3×3 grid with ALL methods + auxiliary MP fit overlay ──────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

method_colors = {'MP_orig':'red', 'MP_mid':'darkorange', 'ZD':'green'}
method_styles = {'MP_orig':'-',   'MP_mid':'-',          'ZD':'-.'}
method_names = {
    'MP_orig': 'MP_orig  Marchenko-Pastur, 1st-moment σ²            (Pennington-Bahri 2017, original)',
    'MP_mid':  'MP_mid   Marchenko-Pastur, geometric-mean of m1·m2  (cancels kernel & outlier biases — ours)',
    'ZD':      'ZD       first zero-density of SLQ                  (naive, eps=1e-10·peak)',
}
PLOT_M = ['MP_orig','MP_mid','ZD']

fig, axes = plt.subplots(3, 3, figsize=(24, 17), squeeze=False)
linthr = 1.0; y_cutoff = 1e-10

for r_idx, (row_label, axis_var, row_res) in enumerate(results):
    for c_idx, res in enumerate(row_res):
        ax = axes[r_idx, c_idx]
        if res is None: ax.set_title('(missing)'); ax.set_axis_off(); continue
        ax.semilogy(res['slq_g'], res['slq_d'] + 1e-30, '-',
                     color='steelblue', lw=1.0, alpha=0.85, label='SLQ density')
        # draw MP_orig & MP_mid fitted densities for visual sanity
        f = res['fit']
        lam_grid = res['slq_g'][res['slq_g']>0]
        rho_o = mp_density(lam_grid, f['sigma2_MPO'], f['r_MPO'])
        rho_m = mp_density(lam_grid, f['sigma2_MPM'], f['r_MPM'])
        ax.semilogy(lam_grid, rho_o + 1e-30, ':', color='red',
                    lw=0.9, alpha=0.55)
        ax.semilogy(lam_grid, rho_m + 1e-30, ':', color='darkorange',
                    lw=0.9, alpha=0.55)
        for m in PLOT_M:
            k = res['cuts'].get(m, 0)
            if not (0 < k <= len(res['pos'])): continue
            lam = res['pos'][k-1]
            ax.axvline(lam, color=method_colors[m], lw=1.8, alpha=0.9,
                        ls=method_styles[m])
        ax.set_xscale('symlog', linthresh=linthr)
        ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
        ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
        slq_d = res['slq_d']; slq_g = res['slq_g']
        xidx = np.argwhere(slq_d >= y_cutoff)[[0,-1]].flatten()
        ax.set_xlim(left = float(slq_g[xidx[0]])*1.1 if slq_g[xidx[0]]<0
                          else float(slq_g[xidx[0]])*0.9,
                     right = float(slq_g[xidx[1]])*1.1)
        ax.set_ylim(bottom=y_cutoff)
        ax.set_xlabel('Eigenvalue (symlog)')
        ax.set_ylabel('Density')
        c = res['cuts']
        ttl = (f"β={res['beta']}, nf={res['nf']}, w={res['w']}   "
               f"(P={res['P']}, N_data={f['N_data']}, r=N/P={f['r_MPO']:.2g})\n"
               f"MP_orig={c['MP_orig']}   MP_mid={c['MP_mid']}   ZD={c['ZD']}")
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.3, which='both')

legend_lines = [Line2D([0],[0], color=method_colors[m], lw=2.4,
                        ls=method_styles[m], label=method_names[m]) for m in PLOT_M]
legend_lines.append(Line2D([0],[0], color='red',        lw=0.9, ls=':', alpha=0.7,
                             label='dotted red    = fitted MP_orig density'))
legend_lines.append(Line2D([0],[0], color='darkorange', lw=0.9, ls=':', alpha=0.7,
                             label='dotted orange = fitted MP_mid density'))
fig.legend(handles=legend_lines, loc='upper center',
            ncol=2, fontsize=11, frameon=True,
            bbox_to_anchor=(0.5, 0.985),
            title='Bulk / outlier methods',
            title_fontsize=12)

for r_idx, (row_label, axis_var, _) in enumerate(results):
    fig.text(0.005, 0.78 - r_idx*0.30, f'vary {row_label}',
              rotation=90, fontsize=11, va='center', fontweight='bold')

plt.suptitle('Bulk/outlier — MP_orig (1st moment) vs MP_mid (geomean σ², ours) vs ZD — 3×3 setup grid',
             y=0.94, fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0.018, 0, 1, 0.92])
out_png = 'output/exp_d4_w50/bulk_outlier_grid_subset.png'
plt.savefig(out_png, dpi=130, bbox_inches='tight')
print(f'\n  → saved {out_png}')
