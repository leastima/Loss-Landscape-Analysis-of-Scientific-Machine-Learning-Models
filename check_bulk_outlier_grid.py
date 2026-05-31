#!/usr/bin/env python3
"""
check_bulk_outlier_grid.py
==========================
Run all bulk/outlier methods (M1, M3, M4, M5, O1, O2, C1, C2) on
a 3×3 grid of PINN configurations to check robustness.

Grid layout:
    Row 1: vary β  ∈ {10, 30, 100}    (w=64,  nf=10000, d=4)
    Row 2: vary nf ∈ {100, 1000, 10000} (β=30, w=64,    d=4)
    Row 3: vary w  ∈ {16, 64, 256}     (β=30,  nf=10000, d=4)

Each panel: SLQ density (semilogy + symlog x) + all method cuts overlaid.
Output: a single combined PNG.
"""
import os, sys, json, glob, warnings, time
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
from scipy.signal import argrelextrema
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
warnings.filterwarnings('ignore')

torch.set_default_dtype(torch.float64)


# ─── grid ───────────────────────────────────────────────────────────────
GRID = [   # (row_label, axis_var, list of (β, nf, w, dir))
    ('β (w=64, nf=10000)', 'β',
     [(10,  10000, 64, 'output/exp_convection/convection_beta_10.0_nf10000_w64_d4_seed0_original'),
      (30,  10000, 64, 'output/exp_convection/convection_beta_30.0_nf10000_w64_d4_seed0_original'),
      (100, 10000, 64, 'output/exp_convection/convection_beta_100.0_nf10000_w64_d4_seed0_original')]),
    ('nf (β=30, w=64)', 'nf',
     [(30, 100,   64, 'output/exp_numres/convection_beta_30.0_nf100_w64_d4_seed0_original'),
      (30, 1000,  64, 'output/exp_numres/convection_beta_30.0_nf1000_w64_d4_seed0_original'),
      (30, 10000, 64, 'output/exp_numres/convection_beta_30.0_nf10000_w64_d4_seed0_original')]),
    ('w (β=30, nf=10000)', 'w',
     [(30, 10000, 16,  'output/exp_convection/convection_beta_30.0_nf10000_w16_d4_seed0_original'),
      (30, 10000, 64,  'output/exp_convection/convection_beta_30.0_nf10000_w64_d4_seed0_original'),
      (30, 10000, 256, 'output/exp_convection/convection_beta_30.0_nf10000_w256_d4_seed0_original')]),
]

DEV = 'cpu'


# ─── method implementations ─────────────────────────────────────────────
def compute_methods(pos, slq_density, slq_grid, TR_stat=50):
    """All 8 methods on a positive-eigenvalue spectrum + SLQ density.
       Returns dict {method: k*}."""
    log_lam = np.log(pos)
    gaps = log_lam[:-1] - log_lam[1:]

    # M1
    g = gaps[:200].copy(); g[0] = 0
    k_M1 = int(np.argmax(g)) + 1

    # M3
    TR_fit = min(200, len(pos))
    y_fit = log_lam[:TR_fit]; xs = np.arange(TR_fit, dtype=np.float64)
    def ssr(k):
        if k < 3 or k > TR_fit - 3: return np.inf
        p1 = np.polyfit(xs[:k], y_fit[:k], 1)
        p2 = np.polyfit(xs[k:], y_fit[k:], 1)
        r1 = y_fit[:k] - np.polyval(p1, xs[:k])
        r2 = y_fit[k:] - np.polyval(p2, xs[k:])
        return float(r1@r1 + r2@r2)
    k_M3 = int(np.argmin([ssr(k) for k in range(TR_fit)]))

    # M4: SLQ valley (right of bulk peak, on log-λ grid)
    mask = slq_grid > 1e-3
    if mask.sum() > 0:
        lg = np.log(slq_grid[mask]); dp = slq_density[mask]
        ds = gaussian_filter1d(dp, sigma=200.0)
        peak = int(np.argmax(ds))
        rd, rl = ds[peak:], lg[peak:]
        lmin = argrelextrema(rd, np.less, order=300)[0]
        valley = float(rl[lmin[0]]) if len(lmin) > 0 else float(rl[-1])
        k_M4 = int((pos >= np.exp(valley)).sum())
    else:
        k_M4 = 0

    # M5: Kneedle on rank vs log(λ)
    TR5 = min(200, len(pos))
    y = log_lam[:TR5]; x_ = np.arange(TR5).astype(float)
    xn = (x_-x_.min())/(x_.max()-x_.min()+1e-12)
    yn = (y-y.min())/(y.max()-y.min()+1e-12)
    k_M5 = int(np.argmax((1-xn)-yn)) + 1

    # statistical methods (on log-gaps, top-50 with rank-0 jump neutralised)
    g_top = gaps[:TR_stat]
    g_for = g_top.copy(); g_for[0] = np.median(g_top)

    def k_from_flag(flag):
        idx = np.where(flag)[0]
        return int(idx.max()) + 1 if len(idx) > 0 else 0

    # O1
    med = np.median(g_for); mad = np.median(np.abs(g_for-med))*1.4826 + 1e-12
    k_O1 = k_from_flag((g_for - med)/mad > 3.0)
    # O2
    q1, q3 = np.percentile(g_for, [25, 75])
    k_O2 = k_from_flag(g_for > q3 + 1.5*(q3-q1))
    # C1
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(g_for.reshape(-1,1))
    big = int(np.argmax(km.cluster_centers_.ravel()))
    k_C1 = k_from_flag(km.labels_ == big)
    # C2
    gm = GaussianMixture(n_components=2, n_init=5, random_state=0).fit(g_for.reshape(-1,1))
    lbl = gm.predict(g_for.reshape(-1,1))
    big = int(np.argmax(gm.means_.ravel()))
    k_C2 = k_from_flag(lbl == big)

    return {
        'M1': k_M1, 'M3': k_M3, 'M4': k_M4, 'M5': k_M5,
        'O1': k_O1, 'O2': k_O2, 'C1': k_C1, 'C2': k_C2,
    }


# ─── per-model analysis (build h, top-K eigs, SLQ density) ─────────────
def generate_density(ev, w, num_grid=int(1e5), sigma_squared=5e-5, margin=1e-3):
    ev = np.array(ev).real; w = np.array(w).real
    nr, ne = ev.shape
    lmax_s = np.mean(np.max(ev, 1)) + margin
    lmin_s = np.mean(np.min(ev, 1)) - margin
    g = np.linspace(lmin_s, lmax_s, num_grid)
    gl = (lmax_s - lmin_s) / (num_grid - 1)
    sig = sigma_squared * max(1, lmax_s - lmin_s)
    d = np.zeros((nr, num_grid))
    for i in range(nr):
        for j in range(num_grid):
            cv = np.exp(-(ev[i,:] - g[j])**2 / (2*sig)) / np.sqrt(2*np.pi*sig)
            d[i,j] = float(np.sum(cv * w[i,:]))
    d = d.mean(0); d /= d.sum() * gl
    return d, g


def analyze_one(beta, nf, w, model_dir, num_iter=100, num_run=3, top_k=100):
    print(f'  → loading {model_dir}', flush=True)
    with open(os.path.join(model_dir,'model_config.json')) as f: mc = json.load(f)
    hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 4)))
    model = PINN(2, hd, 1, nl).to(DEV)
    ckpt = sorted(glob.glob(os.path.join(model_dir,'model_e*.pt')))[-1]
    sd = {k: v.double() for k, v in torch.load(ckpt, map_location=DEV).items()}
    model.load_state_dict(sd); model.double().to(DEV).eval()

    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    set_random_seed(0)
    x, t, _ = get_data(x_range, t_range, 257, 101, random=True,
                        num_res_samples=int(nf), device=DEV)
    x = tuple(xi.double() for xi in x); t = tuple(ti.double() for ti in t)
    xr = x[0].detach().requires_grad_(True); tr = t[0].detach().requires_grad_(True)
    xf = (xr,x[1],x[2],x[3]); tf = (tr,t[1],t[2],t[3])
    h = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
    P = sum(p.numel() for p in h.params)
    print(f'    P={P}, top-{top_k} eigenpairs ...', flush=True)

    t0 = time.time()
    eigvals_lst, _ = h.topk_eigenpairs(num_iter=int(top_k*1.6), top_k=top_k,
                                         num_run=1, reorth='cgs2')
    eigvals = eigvals_lst[0]
    pos = eigvals[eigvals > 0]
    print(f'    top-K time {time.time()-t0:.1f}s, λ_max={pos[0]:.3e}', flush=True)

    print(f'    SLQ density (n_iter={num_iter}, n_run={num_run}) ...', flush=True)
    t0 = time.time()
    torch.manual_seed(0)
    eig_l, w_l = h.density(num_iter=num_iter, num_run=num_run)
    slq_eigs = np.array([np.array(e).real for e in eig_l])
    slq_ws   = np.array([np.array(w_).real for w_ in w_l])
    slq_d, slq_g = generate_density(slq_eigs, slq_ws)
    print(f'    SLQ time {time.time()-t0:.1f}s', flush=True)

    cuts = compute_methods(pos, slq_d, slq_g)
    return {'pos': pos, 'slq_d': slq_d, 'slq_g': slq_g, 'cuts': cuts,
             'P': P, 'beta': beta, 'nf': nf, 'w': w}


# ─── run all 9 models (with cache) ──────────────────────────────────────
import pickle
CACHE = 'output/exp_d4_w50/bulk_outlier_grid_cache.pkl'
if os.path.exists(CACHE):
    print(f'Loading cached results from {CACHE}', flush=True)
    with open(CACHE, 'rb') as f: results = pickle.load(f)
else:
    results = []
    for row_label, axis_var, configs in GRID:
        print(f'\n=== ROW: vary {axis_var} ===', flush=True)
        row_res = []
        for beta, nf, w, mdir in configs:
            if not os.path.isdir(mdir):
                print(f'  ! missing {mdir}'); row_res.append(None); continue
            try:
                r = analyze_one(beta, nf, w, mdir)
                row_res.append(r)
            except Exception as e:
                print(f'  ! failed {mdir}: {e}')
                row_res.append(None)
        results.append((row_label, axis_var, row_res))
    with open(CACHE, 'wb') as f: pickle.dump(results, f)
    print(f'  → cached results to {CACHE}', flush=True)


# ─── plot 3×3 grid ──────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

method_colors = {'M1':'red','M3':'olive','M4':'blue','M5':'purple',
                 'O1':'darkorange','O2':'gold','C1':'teal','C2':'magenta'}
method_styles = {'M1':'-','M3':'-','M4':'-','M5':'-',
                 'O1':'--','O2':'--','C1':'--','C2':'--'}
method_names = {
    'M1': 'M1 max log-gap (excl. rank 0→1)',
    'M3': 'M3 two-segment piecewise linear fit',
    'M4': 'M4 SLQ density local minimum',
    'M5': 'M5 Kneedle  (rank vs log λ)',
    'O1': 'O1 MAD outlier on log-gaps',
    'O2': 'O2 IQR (Tukey fence) on log-gaps',
    'C1': 'C1 KMeans (K=2) on log-gaps',
    'C2': 'C2 GMM (K=2) on log-gaps',
}

fig, axes = plt.subplots(3, 3, figsize=(22, 16), squeeze=False)
linthr = 1.0; y_cutoff = 1e-10

for r_idx, (row_label, axis_var, row_res) in enumerate(results):
    for c_idx, res in enumerate(row_res):
        ax = axes[r_idx, c_idx]
        if res is None:
            ax.set_title('(missing)'); ax.set_axis_off(); continue
        ax.semilogy(res['slq_g'], res['slq_d'] + 1e-30, '-',
                     color='steelblue', lw=1.2, alpha=0.85)
        for m, k in res['cuts'].items():
            if not (0 < k <= len(res['pos'])): continue
            lam = res['pos'][k-1]
            ax.axvline(lam, color=method_colors[m], lw=1.4, alpha=0.85,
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
        title = (f"β={res['beta']}, nf={res['nf']}, w={res['w']}  (P={res['P']})\n"
                 f"M1={c['M1']}  M3={c['M3']}  M4={c['M4']}  M5={c['M5']}  |  "
                 f"O1={c['O1']}  O2={c['O2']}  C1={c['C1']}  C2={c['C2']}")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3, which='both')

# global legend with FULL method names
from matplotlib.lines import Line2D
ordered = ['M1','M3','M4','M5','O1','O2','C1','C2']
legend_lines = [Line2D([0],[0], color=method_colors[m], lw=2.0,
                        ls=method_styles[m], label=method_names[m])
                 for m in ordered]
fig.legend(handles=legend_lines, loc='upper center',
            ncol=4, fontsize=10, frameon=True,
            bbox_to_anchor=(0.5, 0.985),
            title='Methods (solid = geometric  M*  /  dashed = statistical  O*, C*)',
            title_fontsize=11)

# row labels on the left
for r_idx, (row_label, axis_var, _) in enumerate(results):
    fig.text(0.005, 0.78 - r_idx*0.30, f'vary {row_label}',
              rotation=90, fontsize=11, va='center', fontweight='bold')

plt.suptitle('Bulk/outlier — 3×3 setup grid (all methods)',
             y=0.94, fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0.015, 0, 1, 0.92])
out_png = 'output/exp_d4_w50/bulk_outlier_grid.png'
plt.savefig(out_png, dpi=130, bbox_inches='tight')
print(f'\n  → saved {out_png}')

# also dump the cuts as a CSV-ish table
print('\n' + '='*78)
print('Summary of k* across configs')
print('='*78)
print(f'{"config":<28s}{"P":>7s}  ' + ' '.join(f'{m:>4s}' for m in
       ['M1','M3','M4','M5','O1','O2','C1','C2']))
print('-'*78)
for row_label, axis_var, row_res in results:
    for res in row_res:
        if res is None: continue
        cfg = f"β={res['beta']},nf={res['nf']},w={res['w']}"
        c = res['cuts']
        print(f'{cfg:<28s}{res["P"]:>7d}  ' + ' '.join(f'{c[m]:>4d}'
                for m in ['M1','M3','M4','M5','O1','O2','C1','C2']))
