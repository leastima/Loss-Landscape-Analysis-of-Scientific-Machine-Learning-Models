"""Diagnose where ZD falls on the SLQ density curve."""
import pickle, numpy as np

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    results = pickle.load(f)

def zd_old(d, g, eps=1e-6):
    peak = float(np.max(d)); thr = eps*peak
    msk = g > 0; gp = g[msk]; dp = d[msk]
    below = np.where(dp < thr)[0]
    return (float(gp[below[0]]) if len(below) else None,
            float(dp[below[0]]) if len(below) else None,
            peak, thr)

print(f"{'config':<30s}{'λ_ZD':>11s}{'ρ@λ_ZD':>12s}{'peak':>11s}"
      f"{'thr':>11s}{'ρ_ZD/peak':>12s}")
print('-'*100)
for _, _, row in results:
    for r in row:
        if r is None: continue
        lam, rho, peak, thr = zd_old(r['slq_d'], r['slq_g'])
        cfg = f"β={r['beta']},nf={r['nf']},w={r['w']}"
        ratio = (rho/peak) if rho else float('nan')
        print(f'{cfg:<30s}{lam:>11.3e}{rho:>12.3e}{peak:>11.3e}'
              f'{thr:>11.3e}{ratio:>12.2e}')
