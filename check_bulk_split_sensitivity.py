#!/usr/bin/env python3
"""How does the bulk/outlier k* depend on TOP_RANGE (the analysis window)?"""
import os, sys, numpy as np
sys.path.insert(0, '.')
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

RD = 'output/exp_d4_w50/convection_beta_30.0_nf1000_w50_d4_seed0_original'
eigs = np.load(os.path.join(RD, 'eigs_dense_f64.npy'))
pos = eigs[eigs > 0]; log_lam = np.log(pos)
print(f'P_total = {len(eigs)}, N_pos = {len(pos)}\n')

print(f'{"TOP_RANGE":>12s}{"A1 max-gap":>14s}{"A2 MAD":>10s}'
      f'{"B1 GMM-2":>12s}{"B2 KMeans":>12s}{"C Kneedle":>12s}')
print('-'*72)

for TR in [50, 100, 150, 200, 300, 500, 1000, 2000, len(pos)]:
    log_top = log_lam[:TR]

    # A1
    gaps = log_top[:-1] - log_top[1:]
    k_gap = int(np.argmax(gaps)) + 1
    # A2 (use bottom half as reference)
    ref = log_top[TR//2:]
    med = np.median(ref); mad = np.median(np.abs(ref - med))
    thr = med + 3.0 * 1.4826 * mad
    k_mad = int((log_top > thr).sum())
    # B1 GMM-2
    gmm = GaussianMixture(n_components=2, random_state=0, n_init=5).fit(log_top.reshape(-1,1))
    hi = int(np.argmax(gmm.means_.ravel()))
    lab = gmm.predict(log_top.reshape(-1,1))
    k_gmm = 0
    for i in range(TR):
        if lab[i] == hi: k_gmm = i + 1
        else: break
    # B2 KMeans
    km = KMeans(n_clusters=2, random_state=0, n_init=10).fit(log_top.reshape(-1,1))
    hi_km = int(np.argmax(km.cluster_centers_.ravel()))
    lab_km = km.predict(log_top.reshape(-1,1))
    k_km = 0
    for i in range(TR):
        if lab_km[i] == hi_km: k_km = i + 1
        else: break
    # C Kneedle
    x = np.arange(TR).astype(float)
    y = log_top.astype(float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    dist = (1 - xn) - yn
    k_knee = int(np.argmax(dist)) + 1

    print(f'{TR:>12d}{k_gap:>14d}{k_mad:>10d}{k_gmm:>12d}{k_km:>12d}{k_knee:>12d}')
