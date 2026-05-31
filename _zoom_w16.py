"""Zoom into β=30, nf=10000, w=16 (under-parametrized, r=17).
Why is MP_mid k* = 22 here?"""
import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    R = pickle.load(f)

target = None
for _,_,row in R:
    for r_ in row:
        if r_ is None: continue
        if r_['beta']==30 and r_['nf']==10000 and r_['w']==16:
            target = r_; break
    if target: break

g, d = target['slq_g'], target['slq_d']
peak = float(d.max()); pos = target['pos']; P = target['P']
N = int(target['nf']) + 256 + 99
r = N/P

# bulk window helper
def bw(d_, g_):
    msk = g_>0; lam = g_[msk]; rho = d_[msk]
    rmax = rho.max()
    above = np.where(rho>0.9*rmax)[0]
    i_start = int(above[-1])+1 if len(above) else 1
    below_ = np.where(rho<1e-3*rmax)[0]
    later = below_[below_>i_start]
    i_end = int(later[0]) if len(later) else len(lam)-1
    if i_end - i_start < 30:
        i_start, i_end = 1, len(lam)-1
    return lam[i_start:i_end], rho[i_start:i_end], i_start, i_end

lamb, rhob, i_s, i_e = bw(d, g)
Z = float(np.trapz(rhob, lamb))
m1 = float(np.trapz(lamb*rhob, lamb))/Z
m2 = float(np.trapz(lamb**2*rhob, lamb))/Z

s2_m1 = m1/(1+r)
s2_m2 = np.sqrt(m2/(1+3*r+r*r))
s2_mid = np.sqrt(s2_m1 * s2_m2)

def lp(s2): return s2*(1+np.sqrt(r))**2

print(f'P={P}, N={N}, r=N/P={r:.2f}')
print(f'bulk window: λ ∈ [{lamb[0]:.3e}, {lamb[-1]:.3e}]   '
      f'(grid idx {i_s}…{i_e})')
print(f'm1=⟨λ⟩      = {m1:.3e}')
print(f'm2=⟨λ²⟩     = {m2:.3e}')
print(f'σ²_m1       = {s2_m1:.3e}   λ+_m1  = {lp(s2_m1):.3e}   '
      f'k = {(pos>lp(s2_m1)).sum()}')
print(f'σ²_m2       = {s2_m2:.3e}   λ+_m2  = {lp(s2_m2):.3e}   '
      f'k = {(pos>lp(s2_m2)).sum()}')
print(f'σ²_mid      = {s2_mid:.3e}   λ+_mid = {lp(s2_mid):.3e}   '
      f'k = {(pos>lp(s2_mid)).sum()}')
print(f'\nFor reference: top 25 eigenvalues:')
print('  ' + ' '.join(f'{x:.2f}' for x in pos[:25]))

# Plot
fig, ax = plt.subplots(figsize=(13, 6))
linthr = 0.1
ax.semilogy(g, d+1e-30, '-', color='steelblue', lw=1.4, label='SLQ density')

# show bulk window edges
ax.axvline(lamb[0], color='gray', lw=0.8, ls=':',
           label=f'bulk window left  (λ={lamb[0]:.2e})')
ax.axvline(lamb[-1], color='black', lw=0.8, ls=':',
           label=f'bulk window right (λ={lamb[-1]:.2e})')

ax.axvline(lp(s2_m1), color='red',     lw=2.0, ls='-',
           label=f'MP_orig:  λ+={lp(s2_m1):.2f},  k=22')
ax.axvline(lp(s2_mid), color='orange',  lw=2.0, ls='-',
           label=f'MP_mid:   λ+={lp(s2_mid):.2f},  k=22')
ax.axvline(lp(s2_m2), color='purple',  lw=2.0, ls='--',
           label=f'MP_m2 :   λ+={lp(s2_m2):.2f},  k={(pos>lp(s2_m2)).sum()}')

# eigenvalues as ticks
ax.plot(pos[:25], np.full(25, peak*1e-7), '|', color='crimson', ms=10,
        label='top-25 eigenvalues')
ax.plot(pos[25:], np.full(len(pos)-25, peak*1e-7*0.4), '|',
        color='gray', ms=6, alpha=0.4, label='bulk eigenvalues')

ax.set_xscale('symlog', linthresh=linthr)
ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=linthr))
ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=linthr))
ax.set_ylim(1e-10, peak*3)
ax.set_xlabel('Eigenvalue (symlog)')
ax.set_ylabel('SLQ density')
ax.set_title(f'β=30, nf=10000, w=16 (under-parametrized: P=609, r=N/P={r:.1f})\n'
             f'all three MP variants give the same k*=22 — but is that right?')
ax.grid(alpha=0.3, which='both')
ax.legend(loc='lower right', fontsize=9)
plt.tight_layout()
out = 'output/exp_d4_w50/_zoom_w16.png'
plt.savefig(out, dpi=140); print(f'\n→ saved {out}')
