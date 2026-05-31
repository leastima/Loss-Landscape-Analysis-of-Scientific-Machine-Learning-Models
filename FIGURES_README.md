# 图表说明：run_paper_analysis 生成结果

本文档说明 `run_paper_analysis.py --plot-only` 生成的各图如何绘制、坐标轴与曲线含义、数据公式，以及对结果合理性的判断。

---

## 一、数据来源（所有图共用）

- **训练**：Convection PDE，L-BFGS，Nf=10000，在 epoch = 0, 125, 250, …, 1000 共 9 个 checkpoint 做一次「快照」。
- **每次快照**：
  - 总损失 \(L\)、PDE/BC/IC 分量；
  - 参数梯度 \(g = \nabla L\)（全训练集）；
  - Hessian 的 Lanczos 近似：跑 150 步 Lanczos，得到 150 个 Ritz 特征值（已按从大到小排序）和对应的 Ritz 特征向量；
  - 对 Ritz 向量做 QR 得到正交列矩阵 \(Q \in \mathbb{R}^{p \times 150}\)（\(p\) 为参数量）；
  - **f_top(k)** 与 **子空间 overlap** 都基于这份 \(Q\) 和 \(g\) 计算。

因此：**横轴「训练步」= 上述 9 个 epoch；曲线是这 9 个离散点连成的折线**。

---

## 二、各图详解

### 1. paper_fig1_ftop_loss_b{beta}.pdf（对应论文 Figure 1）

**子空间是「每次迭代各自」的还是「结束时刻」的？**  
**答：每次迭代都不同。** 在每个 checkpoint \(t\)，用的是**该时刻**的 Hessian 做 Lanczos 得到的 top-10 子空间 \(V_{\mathrm{top}}^{(t)}\) 和**该时刻**的梯度 \(g^{(t)}\)，算的是「\(g^{(t)}\) 在 \(V_{\mathrm{top}}^{(t)}\) 中的比例」。没有用结束时刻的子空间去套所有时刻。

**怎么画的**

- 左图：横轴 = 训练步（epoch），纵轴 = \(f_{\mathrm{top}}\)；一条蓝色折线，共 9 个点。
- 右图：横轴 = 训练步，纵轴 = 总损失 \(L\)；一条橙色折线，对数纵轴（semilogy）。

**坐标轴与曲线含义**

- **左图**
  - 横轴：训练步（0, 125, 250, …, 1000）。
  - 纵轴：\(f_{\mathrm{top}}\)，即**当前步**的梯度在**当前步** Hessian 的前 \(k\) 个特征向量张成子空间中的比例（\(k=10\)）。
- **右图**
  - 横轴：同上。
  - 纵轴：总损失 \(L = L_{\mathrm{res}} + L_{\mathrm{bc}} + L_{\mathrm{ic}}\)（标量）。

**数据与公式**

- **f_top(k)**（取 \(k=10\)，若该 checkpoint 的 k_list 里没有 10 则用最接近的 k）：
  \[
  f_{\mathrm{top}}(k) = \frac{\|g_{\mathrm{top}}\|^2}{\|g\|^2},
  \quad
  g_{\mathrm{top}} = \sum_{i=1}^{k} (v_i^\top g)\, v_i
  \]
  其中 \(v_1,\ldots,v_k\) 为**该 checkpoint** 的 \(Q\) 的前 \(k\) 列（正交），即该时刻 Hessian 的前 \(k\) 个 Ritz 向量。代码里用 \(Q\) 的列做投影：
  \[
  \|g_{\mathrm{top}}\|^2 = \sum_{i=1}^{k} (Q_{:,i}^\top g)^2,
  \quad
  f_{\mathrm{top}}(k) = \frac{\sum_{i=1}^{k} (Q_{:,i}^\top g)^2}{\|g\|^2}.
  \]
- **Loss**：每个 checkpoint 前向+损失函数算出的总损失标量，直接取 `snap['losses'][0]`（总损失）。

**计算是否正确？为何很多点接近 1？**  
- 公式与实现一致：每个 snapshot 用该步的 \(Q\) 与 \(g\)，只取前 10 列算投影平方和再除以 \(\|g\|^2\)；自检表明 \(f_{\mathrm{top}}(1)\le f_{\mathrm{top}}(5)\le f_{\mathrm{top}}(10)\) 单调成立。  
- 实际数据中：epoch 0 时 \(f_{\mathrm{top}}(1)\approx 0.98\)（梯度几乎全在第 1 个特征方向）；训练中后期 \(f_{\mathrm{top}}(1)\) 会降到约 0.18，\(f_{\mathrm{top}}(10)\approx 0.93\)（梯度分布在 top-10 内但仍占约 93%）。所以「很多接近 1」是「\(f_{\mathrm{top}}(10)\) 多在 0.9 以上」，与论文「梯度很快落入 top 子空间」一致；若希望更细地看，可同时画 \(f_{\mathrm{top}}(1)\) 与 \(f_{\mathrm{top}}(10)\) 两条线做对比。

---

### 2. paper_fig2_subspace_overlap_b{beta}.pdf（对应论文 Figure 2）

**怎么画的**

- 左图：横轴 = \(t_2\)（后来的训练步），纵轴 = overlap；多条曲线，每条对应一个固定的「早期」步 \(t_1\)（如 0, 250, 500），曲线表示当 \(t_2 > t_1\) 时 overlap 随 \(t_2\) 的变化。
- 右图：横轴、纵轴同左图，但 overlap 改为「next-\(k\) 子空间」的 overlap（见下）。

**坐标轴与曲线含义**

- **横轴**：\(t_2\) = 训练步（只画 \(t_2 > t_1\) 的点）。
- **纵轴**：子空间 overlap，取值 \([0,1]\)；1 表示两时刻的子空间完全一致，0 表示正交。
- **左图曲线**：对每个选定的 \(t_1\)，一条线表示 \(\mathrm{overlap}(V_{\mathrm{top}}^{t_1}, V_{\mathrm{top}}^{t_2})\) 随 \(t_2\) 变化（top-10 子空间）。
- **右图曲线**：同上，但 \(V\) 换为「第 11–20 个」Ritz 向量张成的 next-10 子空间。

**数据与公式**

- 记 \(Q^{t}\) 为时刻 \(t\) 的 Ritz 向量正交基（\(p \times 150\)）。
- **Top-\(k\) 子空间**：\(V_{\mathrm{top}}^t = \mathrm{span}(Q_{:,1:k}^t)\)。
- **Next-\(k\) 子空间**：\(V_{\mathrm{next}}^t = \mathrm{span}(Q_{:,k+1:2k}^t)\)（代码里 \(k=10\)）。
- 论文定义的 overlap（两子空间投影算子的迹归一化）在正交基下等价于：
  \[
  \mathrm{overlap}(V^a, V^b) = \frac{1}{k} \sum_{i=1}^{k} \sigma_i^2\bigl( (Q^{a}_{:,1:k})^\top Q^{b}_{:,1:k} \bigr),
  \]
  其中 \(\sigma_i\) 为矩阵的奇异值。代码里用 `subspace_overlap_slice(Q_i, Q_j, start, k)`：对左图 `start=0, k=10`，对右图 `start=10, k=10`，内部即算 \(A_1 = Q_i[:, \mathrm{start}:\mathrm{start}+k]\)，\(A_2 = Q_j[:, \mathrm{start}:\mathrm{start}+k]\)，然后 \(\frac{1}{k}\|A_1^\top A_2\|_F^2 = \frac{1}{k}\sum \sigma_i^2\)。

---

### 3. paper_fig3_overlap_vs_dimension_b{beta}.pdf（对应论文 Figure 3）

**怎么画的**

- 一张图：横轴 = 子空间维度 \(d\)（1, 2, …, 30），纵轴 = 平均 overlap；多条曲线，每条对应一个固定的 \(t_1\)（如 0, 250, 500）。
- 对每个 \(t_1\)、每个 \(d\)：在所有 \(t_2 > t_1\) 的 checkpoint 上算 overlap，再取平均，得到一个点；连成线。

**坐标轴与曲线含义**

- **横轴**：子空间维度 \(d\)（用前 \(d\) 个 Ritz 向量张成的子空间）。
- **纵轴**：\(\frac{1}{|t_2>t_1|}\sum_{t_2>t_1} \mathrm{overlap}(V_d^{t_1}, V_d^{t_2})\)。
- **曲线**：每条线对应一个 \(t_1\)，表示「从 \(t_1\) 开始，\(d\) 维 top 子空间在之后时刻平均保持多像」。

**数据与公式**

- \(V_d^t = \mathrm{span}(Q_{:,1:d}^t)\)。
- 对每个 \(d\)、每个 \(t_1\)：
  \[
  \bar{O}(t_1, d) = \frac{1}{\#\{j : \mathrm{epoch}_j > \mathrm{epoch}_{t_1}\}}
  \sum_{j: \mathrm{epoch}_j > \mathrm{epoch}_{t_1}}
  \mathrm{overlap}(Q^{t_1}_{:,1:d}, Q^{j}_{:,1:d}).
  \]
- 代码里用 `subspace_overlap(Q_list[i], Q_list[j], d)` 算 \(\mathrm{overlap}(V_d^{t_1}, V_d^{t_2})\)，再对 \(j>i\) 取 `np.nanmean`。

---

### 4. fig_1_density_before_after_all_losses_b{beta}.pdf（谱密度，按 loss 分量）

**怎么画的**

- 2×2 子图：四个格子分别对应 **Total / PDE / BC / IC** 四个损失分量。
- 每个格子里：横轴 = 特征值 \(\lambda\)，纵轴 = 谱密度（对数）；两条线——蓝色「训练前」、橙色虚线「训练后」。

**坐标轴与曲线含义**

- **横轴**：Hessian 特征值 \(\lambda\)（symlog，以照顾正负和大范围）。
- **纵轴**：该损失分量对应 Hessian 的**特征值分布密度**（归一化后积分≈1），对数刻度。
- **曲线**：同一 loss 分量在 epoch=0 与 epoch=1000 时的谱密度对比。

**数据与公式**

- 训练前/后各做一次「4 分量密度」：对 Total / PDE / BC / IC 分别建 Hessian、跑多轮 Lanczos（num_run=3），得到多组 (eigenvalues, weights)（SLQ 的 Ritz 特征值与第一分量平方权重）。
- 密度用与 `spectral_densities.ipynb` 一致的 KDE：
  \[
  \sigma = \sigma_{\mathrm{sq}} \cdot \max(1, \lambda_{\max}-\lambda_{\min}),
  \quad
  \rho(\lambda) \propto \sum_{\mathrm{runs}} \sum_{i} w_i \,
  \frac{\exp(-(\lambda - \lambda_i)^2/(2\sigma^2))}{\sqrt{2\pi\sigma^2}},
  \]
  再做归一化使 \(\int \rho = 1\)。\(\sigma_{\mathrm{sq}}\) 取 5e-5。

---

### 5. fig6_summary_all_betas.pdf（多 β 汇总）

**怎么画的**

- 行 = 不同 \(\beta\)（5, 10, 30, 50, 150）；三列：
  - 列 1：该 \(\beta\) 训练**结束后**的 4 分量谱密度（四条线叠在同一图，symlog x, log y）；
  - 列 2：该 \(\beta\) 最后一个 checkpoint 的 **f_top(k) vs k**；
  - 列 3：该 \(\beta\) 各 checkpoint 的 **最大 Ritz 特征值 vs epoch**（对数纵轴）。

**坐标轴与曲线含义**

- 列 1：横轴 = 特征值，纵轴 = 密度；四条线 = Total / PDE / BC / IC。
- 列 2：横轴 = \(k\)，纵轴 = \(f_{\mathrm{top}}(k)\)（同上文的定义）。
- 列 3：横轴 = epoch，纵轴 = \(\lambda_{\max}\)（当前 checkpoint 的 Ritz 最大特征值）。

---

## 三、结果是否合理（个人判断）

**合理之处**

1. **paper_fig1**  
   - 若 \(f_{\mathrm{top}}\) 随训练从较小升到接近 1，且 loss 明显下降，与论文「梯度逐渐落入 top 子空间」一致。  
   - 若某 \(\beta\) 的 \(f_{\mathrm{top}}\) 一直很低，可能该问题或该 \(\beta\) 下 top 子空间不那么占主导，也属正常现象。

2. **paper_fig2**  
   - Top-10 曲线：若随 \(t_2\) 增大 overlap 仍保持较高（例如 >0.5），说明 top 子空间在训练中较稳定，与论文一致。  
   - Next-10 曲线：通常应比 top-10 衰减更快（更不稳定），若如此则合理。

3. **paper_fig3**  
   - 若在 \(d\) 较小时平均 overlap 高，随 \(d\) 增大先略升再明显下降，且在下落到某 \(d\)（如 10 附近）时出现「拐点」，与论文「有效子空间维度有限」的结论一致。

4. **fig_1 密度**  
   - 训练后密度往往更集中、bulk 更窄或峰更突出，与「训练后 Hessian 结构更清晰」的常见现象一致。

**需要留意的点**

1. **只有 9 个 checkpoint**  
   - 曲线是 9 个点连成的折线，若论文图是成百上千步的平滑曲线，我们这边会显得「阶梯」一些，这是采样密度决定的，不是公式错。

2. **Ritz 近似**  
   - 用的是 150 步 Lanczos 的 Ritz 对，不是全 Hessian 的特征对；若 150 步不足以近似前 10 个特征方向，\(f_{\mathrm{top}}\) 和 overlap 会有偏差。PINN 参数量不大时通常够用。

3. **总损失 Hessian**  
   - paper_fig1/2/3 的 \(Q\)、\(f_{\mathrm{top}}\)、overlap 都基于**总损失**的 Hessian。fig_1 则是按 Total/PDE/BC/IC 分别画四条密度，两者口径一致：前者看「总损失下的子空间行为」，后者看「各分量 Hessian 的谱」。

4. **k=10 的选取**  
   - 论文里 \(k\) 常取类别数；我们这里没有「类别」概念，固定用 10 作为 top 子空间维度是约定，若你更关心其他 \(k\)，可改 `plot_paper_fig1(..., k_top=...)` 和 fig2 的 \(k\)。

**结论（主观）**

- 若你看到的趋势是：**f_top 随训练升高、loss 下降；top-10 子空间 overlap 较稳定、next-10 衰减快；overlap vs d 在 d 约 10 附近有拐点**，则当前实现与论文描述一致，结果可以认为是合理的。  
- 若某 \(\beta\) 或某条曲线明显违背上述趋势（例如 top 子空间 overlap 随 \(t_2\) 快速塌到 0），则需要怀疑该 \(\beta\) 下的优化轨迹或 Lanczos 步数/数值精度，而不是「图画错了」。

---

## 四、公式与代码对应一览

| 量 / 图 | 公式 / 含义 | 代码位置（简要） |
|--------|-------------|------------------|
| \(g\) | \(\nabla L(\theta)\)，总损失对参数的梯度 | `take_snapshot` 里 backward 后拼接 `p.grad` |
| \(Q\) | Lanczos Ritz 向量经 QR 的正交基 | `lanczos_with_ritz` → `ritz_vecs` 排序后 QR |
| \(f_{\mathrm{top}}(k)\) | \(\|g_{\mathrm{top}}\|^2/\|g\|^2\)，\(g_{\mathrm{top}}\) 为 \(g\) 在前 \(k\) 列上的投影 | `cumsum_sq[k-1]/gn2`，其中 cumsum_sq 为 \((Q^\top g)^2\) 的 cumsum |
| overlap\((V^a,V^b)\) | \(\frac{1}{k}\sum_i \sigma_i^2(A^\top B)\)，\(A=Q^a_{:,1:k},\,B=Q^b_{:,1:k}\) | `subspace_overlap` / `subspace_overlap_slice`，SVD 后取奇异值平方和除以 k |
| 谱密度 \(\rho(\lambda)\) | 基于 Lanczos (eigen, weight) 的 Gaussian KDE，再归一化 | `generate_density_kde`（与 notebook 一致） |

以上说明可直接用于报告或补充材料；若你贴出某一张图的具体异常（例如某条线反直觉），可以再针对那张图细查公式或采样。
