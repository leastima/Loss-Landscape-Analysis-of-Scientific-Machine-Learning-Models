"""Try several middle-ground MP variants between MP_orig and MP_ours."""
import pickle, numpy as np

with open('output/exp_d4_w50/bulk_outlier_grid_cache.pkl','rb') as f:
    R = pickle.load(f)

def mp_lp(s2, r): return s2*(1.0 + np.sqrt(r))**2

def bulk_win(d, g):
    msk = g > 0
    lam = g[msk]; rho = d[msk]
    rmax = rho.max()
    above = np.where(rho > 0.9*rmax)[0]
    i_start = int(above[-1]) + 1 if len(above) else 1
    below = np.where(rho < 1e-3*rmax)[0]
    later = below[below > i_start]
    i_end = int(later[0]) if len(later) else len(lam)-1
    if i_end - i_start < 30:
        i_start, i_end = 1, len(lam)-1
    return lam[i_start:i_end], rho[i_start:i_end]

def moments(lamb, rhob):
    Z  = float(np.trapz(rhob, lamb)) + 1e-30
    m1 = float(np.trapz(lamb*rhob, lamb)) / Z
    m2 = float(np.trapz(lamb**2 * rhob, lamb)) / Z
    return m1, m2

def k_above(pos, lp): return int((pos > lp).sum())

def zd_k(d, g, pos, eps=1e-10):
    peak = float(d.max()); thr = eps*peak
    msk = g>0; gp=g[msk]; dp=d[msk]
    below = np.where(dp<thr)[0]
    if len(below)==0: return -1
    return int((pos > gp[below[0]]).sum())

def variants(d, g, pos, P, N):
    r = float(N)/float(P)
    lamb, rhob = bulk_win(d, g)
    m1, m2 = moments(lamb, rhob)

    # Original MP (1st moment, contaminated by kernel)
    s2_o = m1/(1.0 + r)
    lp_o = mp_lp(s2_o, r)

    # Ours (2nd moment, robust to kernel but inflated by outliers)
    s2_u = np.sqrt(max(m2/(1.0 + 3*r + r*r), 1e-30))
    lp_u = mp_lp(s2_u, r)

    # A. Geometric mean of σ²
    s2_geo = np.sqrt(s2_o * s2_u)
    lp_geo = mp_lp(s2_geo, r)

    # B. Iterative MP_ours: re-fit excluding tail above current λ+
    s2_it = s2_u
    for _ in range(8):
        lp_it = mp_lp(s2_it, r)
        msk_it = (lamb >= lp_o*0.5) & (lamb <= lp_it)
        if msk_it.sum() < 5: break
        Z = float(np.trapz(rhob[msk_it], lamb[msk_it])) + 1e-30
        m2_it = float(np.trapz(lamb[msk_it]**2 * rhob[msk_it], lamb[msk_it]))/Z
        s2_new = np.sqrt(max(m2_it/(1.0+3*r+r*r), 1e-30))
        if abs(s2_new - s2_it) < 1e-3*s2_it: break
        s2_it = s2_new
    lp_it = mp_lp(s2_it, r)

    # C. 1st moment but with TIGHTER bulk window (mass quartiles 25%-75%)
    cum = np.cumsum(rhob*np.gradient(lamb))
    cum /= cum[-1]
    i25 = int(np.searchsorted(cum, 0.25))
    i75 = int(np.searchsorted(cum, 0.75))
    if i75 > i25 + 5:
        lamq = lamb[i25:i75]; rhoq = rhob[i25:i75]
        m1_q, _ = moments(lamq, rhoq)
        # in pure MP, m1 over quartile-truncated bulk ≈ (1+r)·σ², approximately
        s2_q = m1_q/(1.0 + r)
        lp_q = mp_lp(s2_q, r)
    else:
        s2_q = s2_o; lp_q = lp_o

    # D. 1st-moment estimator with median λ instead of mean
    # MP median has closed form via inverse CDF; approximate via integration
    cum = np.cumsum(rhob*np.gradient(lamb)); cum/=cum[-1]
    imed = int(np.searchsorted(cum, 0.5))
    lam_med = lamb[imed]
    # for pure MP, median ≈ σ²(1+r) (approximation; close for 0.1<r<10)
    s2_med = lam_med / (1.0 + r)
    lp_med = mp_lp(s2_med, r)

    return {
        'MP_orig'   : (s2_o,   lp_o,   k_above(pos, lp_o)),
        'MP_ours'   : (s2_u,   lp_u,   k_above(pos, lp_u)),
        'A_geomean' : (s2_geo, lp_geo, k_above(pos, lp_geo)),
        'B_iter'    : (s2_it,  lp_it,  k_above(pos, lp_it)),
        'C_quartile': (s2_q,   lp_q,   k_above(pos, lp_q)),
        'D_median'  : (s2_med, lp_med, k_above(pos, lp_med)),
    }

cols = ['MP_orig','MP_ours','ZD','A_geomean','B_iter','C_quartile','D_median']
print(f'{"config":<32s}' + ' '.join(f'{c:>12s}' for c in cols))
print('-'*130)
for _,_,row in R:
    for r_ in row:
        if r_ is None: continue
        N = int(r_['nf']) + 256 + 99
        v = variants(r_['slq_d'], r_['slq_g'], r_['pos'], r_['P'], N)
        zk = zd_k(r_['slq_d'], r_['slq_g'], r_['pos'])
        cfg = f"β={r_['beta']},nf={r_['nf']},w={r_['w']}"
        line = [v['MP_orig'][2], v['MP_ours'][2], zk,
                v['A_geomean'][2], v['B_iter'][2],
                v['C_quartile'][2], v['D_median'][2]]
        print(f'{cfg:<32s}' + ' '.join(f'{x:>12d}' for x in line))
