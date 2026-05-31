"""Zoom into β=30, nf=10000, w=16: where exactly is ρ at the ZD point?"""
import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    results = pickle.load(f)

target = None
for _, _, row in results:
    for r in row:
        if r is None: continue
        if r['beta']==30 and r['nf']==10000 and r['w']==16:
            target = r; break
    if target: break

g, d = target['slq_g'], target['slq_d']
peak = float(d.max())
pos  = target['pos']
thr  = 1e-6 * peak

# find ZD index
msk = g>0; gp=g[msk]; dp=d[msk]
below = np.where(dp < thr)[0]
idx_zd = int(below[0])
λ_zd = float(gp[idx_zd]); ρ_zd = float(dp[idx_zd])

print(f'peak ρ = {peak:.3e}, threshold (1e-6·peak) = {thr:.3e}')
print(f'ZD point: λ = {λ_zd:.3f}, ρ = {ρ_zd:.3e}, ρ/peak = {ρ_zd/peak:.2e}')

# zoom a window around ZD
print('\n  λ           ρ           ρ/peak')
lo, hi = max(0, idx_zd-12), min(len(dp), idx_zd+12)
for i in range(lo, hi):
    tag = '   ← ZD' if i == idx_zd else ''
    print(f'  {gp[i]:>9.3e}   {dp[i]:>10.3e}   {dp[i]/peak:>9.2e}{tag}')

# plot
fig, ax = plt.subplots(figsize=(11, 5))
linthr = 1.0
ax.semilogy(g, d+1e-30, '-', color='steelblue', lw=1.4, label='SLQ density')
ax.axhline(thr, color='gray', lw=0.9, ls=':', label=f'thr = 1e-6·peak = {thr:.1e}')
ax.axvline(λ_zd, color='green', lw=2.2, ls='-.',
           label=f'ZD: λ={λ_zd:.2f},  ρ={ρ_zd:.2e}  ({ρ_zd/peak:.1e}·peak)')
ax.plot([λ_zd], [ρ_zd], 'o', color='red', ms=11, mfc='none', mew=2.2,
         label='ZD landing point on density curve')

ax.plot(pos[:30], np.full(30, thr*1.5), '|', color='crimson', ms=10,
         label='top-30 eigenvalues')
ax.plot(pos[30:], np.full(len(pos)-30, thr*0.5), '|', color='gray', ms=6,
         alpha=0.4, label='bulk eigenvalues')

ax.set_xscale('symlog', linthresh=linthr)
ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
ax.set_ylim(1e-10, peak*3)
ax.set_xlabel('Eigenvalue (symlog)')
ax.set_ylabel('Density')
ax.set_title(f'β=30, nf=10000, w=16  — zoom on ZD landing\n'
             f'P={target["P"]}, eigenvalue range [{pos.min():.2e}, {pos.max():.2e}]')
ax.grid(alpha=0.3, which='both')
ax.legend(loc='upper right', fontsize=9)
plt.tight_layout()
out = 'output/exp_d4_w50/_zd_diag_w16.png'
plt.savefig(out, dpi=140); print(f'  → saved {out}')
