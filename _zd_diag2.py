"""Where does λ_ZD sit relative to the actual eigenvalues, and is the
density still rising or falling at that grid point?"""
import pickle, numpy as np

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    results = pickle.load(f)

def zd_old(d, g, eps=1e-6):
    peak = float(np.max(d)); thr = eps*peak
    msk = g > 0; gp = g[msk]; dp = d[msk]
    below = np.where(dp < thr)[0]
    if len(below) == 0: return None
    return int(below[0]), gp, dp

print(f"{'config':<30s}{'λ_ZD':>11s}{'λ_max':>11s}"
      f"{'k=#(λ>λ_ZD)':>13s}{'pos_top5':>26s}")
print('-'*100)
for _, _, row in results:
    for r in row:
        if r is None: continue
        idx, gp, dp = zd_old(r['slq_d'], r['slq_g'])
        lam_zd = float(gp[idx])
        pos = r['pos']
        k = int((pos > lam_zd).sum())
        cfg = f"β={r['beta']},nf={r['nf']},w={r['w']}"
        top5 = ', '.join(f'{x:.1f}' for x in pos[:5])
        print(f'{cfg:<30s}{lam_zd:>11.3e}{pos[0]:>11.3e}'
              f'{k:>13d}   {top5}')

print('\n--- shape check on β=30,nf=10000,w=64 ---')
for _, _, row in results:
    for r in row:
        if r is None: continue
        if r['beta']==30 and r['nf']==10000 and r['w']==64:
            d = r['slq_d']; g = r['slq_g']
            msk = g>0; gp = g[msk]; dp = d[msk]
            peak = dp.max()
            # show density around λ_ZD
            idx, _, _ = zd_old(d, g)
            lo, hi = max(0,idx-5), min(len(dp), idx+10)
            print(f'  λ                ρ          ρ/peak')
            for i in range(lo, hi):
                tag = ' ← ZD' if i == idx else ''
                print(f'  {gp[i]:>11.3e}  {dp[i]:>11.3e}  '
                      f'{dp[i]/peak:>9.2e}{tag}')
            break
    else:
        continue
    break
