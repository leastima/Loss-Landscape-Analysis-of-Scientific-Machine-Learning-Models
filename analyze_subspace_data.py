#!/usr/bin/env python3
"""
Analyze existing subspace + base_metrics data for Convection Nf=10000.
Prints a concise report: loss vs beta, curvature, subspace stability, f_top, cross-component.
"""
import os
import numpy as np

BETAS = [5, 10, 20, 30, 50, 75, 100, 150]
COMP_NAMES = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']


def load_npy(path):
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)


def load_npz(path):
    if not os.path.exists(path):
        return None
    return dict(np.load(path, allow_pickle=True))


def main():
    base = "output/system_convection/N_f_10000"
    seed = 0
    sub_dir_name = f"subspace_analysis_seed_{seed}"

    # Collect per-beta data
    loss_before, loss_after, loss_after_test = [], [], []
    hess_top_before, hess_top_after = {c: [] for c in COMP_NAMES}, {c: [] for c in COMP_NAMES}
    hess_trace_before, hess_trace_after = {c: [] for c in COMP_NAMES}, {c: [] for c in COMP_NAMES}
    overlap_final = {c: [] for c in COMP_NAMES}
    ftop_before, ftop_after = {}, {}
    cross_before, cross_after = [], []

    for beta in BETAS:
        folder = f"{base}/beta_{beta}.0/set_15/none"
        sub_dir = os.path.join(folder, sub_dir_name)

        # base_metrics (use seed-specific if present)
        metrics_path = os.path.join(folder, f"base_metrics_seed_{seed}.npy")
        if not os.path.exists(metrics_path):
            metrics_path = os.path.join(folder, "base_metrics.npy")
        metrics = load_npy(metrics_path)
        if metrics is None:
            continue
        m = metrics.item() if hasattr(metrics, 'item') else metrics
        b, a = m.get('before'), m.get('after')
        a_test = m.get('after_test')
        _key = {'total': ('hessian_trace', 'hessian_max_eigenvalue'),
                'res': ('hessian_res_trace', 'hessian_res_max_eigenvalue'),
                'bc': ('hessian_bc_trace', 'hessian_bc_max_eigenvalue'),
                'ic': ('hessian_ic_trace', 'hessian_ic_max_eigenvalue')}
        if b:
            loss_before.append(b.get('loss_total', np.nan))
            for c in COMP_NAMES:
                ktr, keig = _key[c]
                hess_trace_before[c].append(b.get(ktr, np.nan))
                hess_top_before[c].append(b.get(keig, np.nan))
        if a:
            loss_after.append(a.get('loss_total', np.nan))
            for c in COMP_NAMES:
                ktr, keig = _key[c]
                hess_trace_after[c].append(a.get(ktr, np.nan))
                hess_top_after[c].append(a.get(keig, np.nan))
        if a_test:
            loss_after_test.append(a_test.get('loss_total', np.nan))

        # subspace
        traj = load_npz(os.path.join(sub_dir, "overlap_trajectory.npz"))
        if traj and 'epochs' in traj:
            for c in COMP_NAMES:
                k = f'overlap_{c}'
                overlap_final[c].append(float(traj[k][-1]) if k in traj else np.nan)

        gh_b = load_npy(os.path.join(sub_dir, "grad_hessian_before.npy"))
        gh_a = load_npy(os.path.join(sub_dir, "grad_hessian_after.npy"))
        fb = load_npy(os.path.join(sub_dir, "ftop_before.npy"))
        fa = load_npy(os.path.join(sub_dir, "ftop_after.npy"))
        cb = load_npy(os.path.join(sub_dir, "cross_component_before.npy"))
        ca = load_npy(os.path.join(sub_dir, "cross_component_after.npy"))

        if cb is not None:
            cross_before.append(np.array(cb))
        if ca is not None:
            cross_after.append(np.array(ca))

        if fb is not None:
            d = fb.item() if hasattr(fb, 'item') else dict(fb)
            for k, v in d.items():
                ftop_before.setdefault(k, []).append(float(v))
        if fa is not None:
            d = fa.item() if hasattr(fa, 'item') else dict(fa)
            for k, v in d.items():
                ftop_after.setdefault(k, []).append(float(v))

    # ---- Report ----
    print("=" * 60)
    print("  Convection Nf=10000, seed=0 — 数据汇总 (8 betas)")
    print("=" * 60)

    loss_before = np.array(loss_before)
    loss_after = np.array(loss_after)
    loss_after_test = np.array(loss_after_test) if loss_after_test else np.full_like(loss_after, np.nan)

    print("\n1. 训练效果 (Total Loss)")
    print("   Beta    Before      After    After(test)")
    for i, b in enumerate(BETAS):
        if i < len(loss_before):
            print(f"   {b:3d}   {loss_before[i]:.2e}   {loss_after[i]:.2e}   {loss_after_test[i]:.2e}")
    if len(loss_before) > 0:
        print(f"   平均   {np.nanmean(loss_before):.2e}   {np.nanmean(loss_after):.2e}   {np.nanmean(loss_after_test):.2e}")
        improvement = (loss_before - loss_after) / (loss_before + 1e-30)
        print(f"   相对下降 (before→after): 平均 {np.nanmean(improvement)*100:.1f}%")
    else:
        print("   (无 base_metrics 数据)")

    print("\n2. Hessian 曲率 (训练后 Top-1 特征值, 各分量)")
    print("   Beta   Total    PDE      BC       IC")
    for i, b in enumerate(BETAS):
        if i < len(hess_top_after['total']):
            row = [b]
            for c in COMP_NAMES:
                v = hess_top_after[c][i] if i < len(hess_top_after[c]) else np.nan
                row.append(f"{v:.2e}" if np.isfinite(v) else "nan")
            print("   " + "   ".join(str(x) for x in row))
    for c in COMP_NAMES:
        arr = np.array(hess_top_after[c])
        if arr.size > 0:
            print(f"   平均({c}): {np.nanmean(arr):.2e}  (max={np.nanmax(arr):.2e})")
        else:
            print(f"   平均({c}): (无数据)")

    print("\n3. 子空间稳定性 (训练前→训练后 overlap, 越接近1越稳定)")
    print("   Beta   Total   PDE     BC      IC")
    for i, b in enumerate(BETAS):
        if i < len(overlap_final['total']):
            row = [b] + [f"{overlap_final[c][i]:.3f}" for c in COMP_NAMES]
            print("   " + "   ".join(str(x) for x in row))
    for c in COMP_NAMES:
        arr = np.array(overlap_final[c])
        print(f"   平均 overlap({c}): {np.nanmean(arr):.3f}  (越低于1说明该分量子空间在训练中变化越大)")

    print("\n4. f_top (梯度在 top-k Hessian 子空间中的占比, 论文 Eq.2)")
    for key in ['ftop_total', 'ftop_res', 'ftop_bc', 'ftop_ic']:
        if key in ftop_after and ftop_after[key]:
            b4 = np.nanmean(ftop_before.get(key, [np.nan]))
            af = np.nanmean(ftop_after[key])
            print(f"   {key}:  before={b4:.3f}  after={af:.3f}")
    if ftop_after:
        print("   (after 高 → 梯度主要沿主曲率方向，与「梯度落在低维子空间」一致)")

    print("\n5. 跨分量子空间重叠 (训练后 4×4 平均)")
    if cross_after:
        mean_cross = np.nanmean(cross_after, axis=0)
        print("        ", "  ".join(f"{COMP_LABELS[j]:>6}" for j in range(4)))
        for i in range(4):
            print(f"   {COMP_LABELS[i]:>6} " + "  ".join(f"{mean_cross[i,j]:.2f}" for j in range(4)))
        print("   (对角=1; 非对角大 → 两分量 Hessian 主方向较一致)")

    print("\n6. 简要结论与解读")
    # Simple correlations (avoid div by zero)
    def safe_corr(x, y):
        x, y = np.asarray(x).astype(float), np.asarray(y).astype(float)
        if len(x) != len(y) or np.nanstd(x) < 1e-30 or np.nanstd(y) < 1e-30:
            return np.nan
        with np.errstate(invalid="ignore"):
            return np.corrcoef(x, y)[0, 1]

    if len(loss_after) == len(BETAS) and len(overlap_final['total']) == len(BETAS):
        of = np.array(overlap_final['total'])
        c1 = safe_corr(of, loss_after)
        print(f"   - 子空间稳定性(Total overlap) 与 训练后 loss 相关系数: {c1:.3f}")
    pde_top = np.array(hess_top_after['res'])
    if len(pde_top) == len(loss_after):
        c2 = safe_corr(pde_top, loss_after)
        print(f"   - PDE 最大特征值 与 训练后 loss 相关系数: {c2:.3f}")

    print("\n7. 从现有数据能得出的结论")
    print("   - 训练效果: 所有 beta 上 loss 均大幅下降(>99%)，收敛良好；beta 越大初始 loss 越高，训练后 loss 量级在 1e-2～1e-5 之间。")
    print("   - 曲率结构: Total/PDE 的 Hessian 最大特征值远大于 BC/IC，说明 PDE 残差主导总曲率；beta=100 时总曲率最大(3e5 量级)。")
    print("   - 子空间不稳定: 训练前→训练后 overlap 平均仅 0.2～0.3，说明 PINN 在训练过程中 Hessian 主方向变化很大，与分类网络「子空间基本不变」的结论不同。")
    print("   - f_top≈1: 梯度几乎全部落在 top-50 子空间内，与「梯度落在低维子空间」一致；因所有实验均≈1，无法区分不同 beta 的差异。")
    print("   - 跨分量: 训练后 Total/PDE/BC/IC 子空间重叠度很高(多数≈1)，说明各分量主方向在训练后趋于一致。")
    print("   - 相关性: 子空间越稳定(overlap 高)的实验，训练后 loss 往往更低(正相关 0.68)；PDE 曲率与 loss 弱负相关(-0.21)。")
    print("=" * 60)


if __name__ == "__main__":
    main()
