"""Plot SLQ density on a single setup and mark current ZD vs alternative ZD."""
import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    results = pickle.load(f)

# pick the canonical setup
target = None
for _, _, row in results:
    for r in row:
        if r is None: continue
        if r['beta']==30 and r['nf']==10000 and r['w']==64:
            target = r; break
    if target: break

g, d = target['slq_g'], target['slq_d']
peak = d.max()
pos  = target['pos']

def zd_left2right(eps):
    msk = g>0; gp=g[msk]; dp=d[msk]
    thr = eps*peak
    below = np.where(dp < thr)[0]
    return float(gp[below[0]]) if len(below) else None

def zd_right2left(eps):
    """Walk from λ_max leftward, find first point ABOVE threshold —
       that's the right edge of the support."""
    msk = g>0; gp=g[msk]; dp=d[msk]
    thr = eps*peak
    above = np.where(dp >= thr)[0]
    return float(gp[above[-1]]) if len(above) else None

eps = 1e-6
λ_L2R = zd_left2right(eps)
λ_R2L = zd_right2left(eps)
print(f'peak ρ = {peak:.3e}, threshold = {eps*peak:.3e}')
print(f'ZD (left→right, current): λ = {λ_L2R:.3e}, '
      f'k = {(pos>λ_L2R).sum() if λ_L2R else "N/A"}')
print(f'ZD (right→left, fix):     λ = {λ_R2L:.3e}, '
      f'k = {(pos>λ_R2L).sum() if λ_R2L else "N/A"}')

fig, ax = plt.subplots(figsize=(11,5))
linthr = 1.0
ax.semilogy(g, d+1e-30, '-', color='steelblue', lw=1.2, label='SLQ density')
ax.axhline(eps*peak, color='gray', lw=0.8, ls=':', label=f'thr = 1e-6·peak')

if λ_L2R:
    ax.axvline(λ_L2R, color='green', lw=2, ls='-.',
               label=f'ZD current  (left→right): λ={λ_L2R:.1f}, k=26')
if λ_R2L:
    ax.axvline(λ_R2L, color='magenta', lw=2, ls='--',
               label=f'ZD proposed (right→left): λ={λ_R2L:.1f}, k={(pos>λ_R2L).sum()}')

# also mark where actual eigenvalues sit (top 30 + bulk samples)
ax.plot(pos[:30], np.full(30, eps*peak*1.5), '|', color='crimson',
        markersize=10, label='top-30 eigenvalues')
ax.plot(pos[30:], np.full(len(pos)-30, eps*peak*0.5), '|', color='gray',
        markersize=6, alpha=0.5, label='bulk eigenvalues')

ax.set_xscale('symlog', linthresh=linthr)
ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
ax.set_ylim(1e-10, peak*3)
ax.set_xlabel('Eigenvalue (symlog)')
ax.set_ylabel('Density')
ax.set_title(f'β=30, nf=10000, w=64  —  ZD diagnostic\n'
             f'λ-range of pos: [{pos.min():.2e}, {pos.max():.2e}]')
ax.grid(alpha=0.3, which='both')
ax.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig('output/exp_d4_w50/_zd_diag.png', dpi=130)
print('  → saved output/exp_d4_w50/_zd_diag.png')
