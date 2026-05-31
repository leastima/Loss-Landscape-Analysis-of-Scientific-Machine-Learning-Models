"""How does ZD's k* vary with eps_ratio threshold?"""
import pickle, numpy as np

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    results = pickle.load(f)

def zd_k(d, g, pos, eps):
    peak = float(d.max()); thr = eps*peak
    msk = g>0; gp=g[msk]; dp=d[msk]
    below = np.where(dp < thr)[0]
    if len(below) == 0: return -1, np.nan
    lam = float(gp[below[0]])
    return int((pos > lam).sum()), lam

eps_list = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]

print(f'{"config":<32s}' + ' '.join(f'{e:>9.0e}' for e in eps_list))
print('-'*120)
for _, _, row in results:
    for r in row:
        if r is None: continue
        cfg = f"β={r['beta']},nf={r['nf']},w={r['w']}"
        ks = []
        for e in eps_list:
            k, _ = zd_k(r['slq_d'], r['slq_g'], r['pos'], e)
            ks.append(f'{k:>9d}')
        print(f'{cfg:<32s}' + ' '.join(ks))

print('\n— for reference, MP_ours k*:')
print(f'{"config":<32s}{"MP_ours":>10s}{"MP_orig":>10s}')
for _, _, row in results:
    for r in row:
        if r is None: continue
        cfg = f"β={r['beta']},nf={r['nf']},w={r['w']}"
        c = r['cuts']
        print(f'{cfg:<32s}{c.get("MP_ours",-1):>10d}{c.get("MP_orig",-1):>10d}')
