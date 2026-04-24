# Pre-Training Regime Predictor Note

## 1. Goal

当前这条线想回答的问题是：

> 能不能在训练前，只根据 PDE 参数、采样预算等 pre-training 信息，预测一个实验最终会落入哪个 regime？

这里的 regime 暂时不重新定义，而是固定成基于最终 `training_loss` 和 `test_error` 的三分类：

- `good`
- `underfitting`
- `overfitting`

所以这件事的 framing 是：

> pre-training prediction of post-hoc regime

而不是“一开始就推导一个 universal theory”。

## 2. What Has Been Built

目前已经完成了四步。

### 2.1 Convection Long Table

把 `convection` 的 fig2 网格数据整理成了 cell-level 长表：

- 输入脚本: [scripts/analysis/build_convection_regime_table.py](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/scripts/analysis/build_convection_regime_table.py)
- 输出表: [fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv)

每一行对应一个 `(beta, num_colloc, optimizer, phase)` cell，并包含：

- `beta`
- `num_colloc`
- `log_beta`
- `log_num_colloc`
- `resolution_ratio`
- `regime_label`

### 2.2 Convection Baseline Predictor

在 `convection` 上先跑了最小 baseline：

- 脚本: [scripts/analysis/run_convection_regime_baselines.py](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/scripts/analysis/run_convection_regime_baselines.py)
- 结果: [fig2/convection_regime_predictor_v0/baseline_v0/convection_regime_baseline_results_v0.json](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/baseline_v0/convection_regime_baseline_results_v0.json)

结果：

- logistic balanced accuracy: `0.9364`
- shallow tree balanced accuracy: `0.9072`

这已经说明：

> 在 convection 里，训练前信息对最终 regime 有很强预测力。

### 2.3 Convection Ablation + Proxy Sweep

之后做了两轮更细的诊断：

- ablation: [fig2/convection_regime_predictor_v0/ablation_v1/convection_regime_ablation_results_v1.json](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/ablation_v1/convection_regime_ablation_results_v1.json)
- proxy sweep: [fig2/convection_regime_predictor_v0/proxy_sweep_v2/convection_proxy_sweep_results_v2.json](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/proxy_sweep_v2/convection_proxy_sweep_results_v2.json)

关键发现：

- 去掉 `optimizer/phase` 后，性能几乎不掉：
  - `full`: `0.9364`
  - `no_optimizer_phase`: `0.9375`
- `categorical_only` 很差：
  - `0.3639`
- 当前试过的 normalized proxies 没有带来额外增益：
  - `raw_scales_only`: `0.9375`
  - best proxy gain vs raw scales: `+0.0000`

所以目前最准确的说法是：

> 预测力主要来自原始 pre-training scale descriptors，而不是 optimizer/phase，也还不是来自一个更漂亮的 PDE-aware normalized proxy。

### 2.4 Reaction Replication

为了不让结论停留在 `convection-only`，又把同样的最小闭环复制到了 `reaction`：

- 表格脚本: [scripts/analysis/build_reaction_regime_table.py](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/scripts/analysis/build_reaction_regime_table.py)
- baseline 脚本: [scripts/analysis/run_reaction_regime_baselines.py](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/scripts/analysis/run_reaction_regime_baselines.py)
- 结果: [fig2/reaction_regime_predictor_v0/baseline_v0/reaction_regime_baseline_results_v0.json](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/reaction_regime_predictor_v0/baseline_v0/reaction_regime_baseline_results_v0.json)

结果：

- descriptor-only balanced accuracy: `0.9577`

这说明：

> 这条线不只是 convection 上成立，在 reaction 上也成立。

## 3. Stronger Generalization Check

最关键的一步是专门回应：

> 这会不会只是 dataset fitting？

对应实现：

- 脚本: [scripts/analysis/run_pretraining_generalization_checks.py](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/scripts/analysis/run_pretraining_generalization_checks.py)
- 结果: [fig2/pretraining_generalization_v1/pretraining_generalization_results_v1.json](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/pretraining_generalization_v1/pretraining_generalization_results_v1.json)
- 报告: [fig2/pretraining_generalization_v1/pretraining_generalization_report_v1.txt](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/pretraining_generalization_v1/pretraining_generalization_report_v1.txt)

这里做了三类检查：

1. random stratified CV
2. blocked-by-parameter holdout
3. blocked-by-num_colloc holdout
4. cross-family transfer

结果如下。

### 3.1 Within-Family Random CV Is Strong

- `convection`: `0.9375`
- `reaction`: `0.9577`

### 3.2 Blocked Generalization Drops a Lot

Convection:

- blocked by parameter: `0.6883`
- blocked by num_colloc: `0.6362`

Reaction:

- blocked by parameter: `0.6413`
- blocked by num_colloc: `0.6391`

这说明：

> 在 family 内部随机插值式预测很强，但一旦要求外推到未见参数带或未见采样带，难度明显上升。

### 3.3 Cross-Family Transfer Is Limited

- `convection -> reaction`: `0.6237`
- `reaction -> convection`: `0.3410`

而且 normalized descriptors 也没有比 raw scales 更好。

这说明：

> 当前还不能说我们已经有了一个真正 transferable、physics-aware 的 universal descriptor。

## 4. Current Takeaway

一句话总结当前状态：

> 我们已经证明了 pre-training regime prediction 在至少两个 PDE family 上是可行的，而且 within-family signal 很强；但更严格的 blocked/generalization test 和 cross-family transfer 表明，当前描述子还主要是 family-internal scale descriptors，离一个更可迁移的 physics-aware predictor 还有距离。

换成更细一点的版本，就是：

- 现在可以说：
  - pre-training predictability is real
  - it is not driven mainly by optimizer identity
  - it appears in at least two PDE families
- 现在还不能说：
  - we found a universal difficulty proxy
  - we can robustly extrapolate to unseen parameter regions
  - the current descriptor is strongly transferable across families








## 5. How To Answer “Is This Trivial?”

这个质疑是合理的。

如果别人说：

> 你这不就是拿 `beta / rho / n_colloc` 去拟合标签吗？

现在最诚实的回答应该是：

1. 这不只是 optimizer/category lookup。
   ablation 已经说明 `optimizer/phase` 不是主因。

2. 这也不完全只是“同一个网格上乱拟合”。
   因为在 `reaction` 上也成立，至少说明这个现象不是 convection 特例。

3. 但目前它确实更像是：
   **within-family scale-based predictability**
   而不是
   **transferable PDE-aware law**。

也就是说，当前工作最强的 scientific value 在于：

> empirically establishing that post-hoc regimes already leave a strong signature in pre-training problem scales

而不是已经给出最终的物理理论。

---

---

---


## 6. Suggested Group Meeting Framing

1. 先讲 motivation
   - 我们不想只做 post-hoc percentile plot
   - 我们想问 regime 能不能在训练前就被预判

2. 再讲最小闭环
   - 把 fig2 网格转成 classification table
   - 固定 regime label
   - 用训练前 descriptor 做 predictor

3. 然后讲正结果
   - convection strong
   - reaction strong

4. 再讲更重要的反例/限制
   - blocked generalization 掉很多
   - cross-family transfer 不强
   - normalized proxy 目前没赢过 raw scales

5. 最后讲结论
   - 这条线是成立的
   - 但目前最可信的 claim 是 “within-family pre-training predictability”
   - 下一步要做的是更 transferable 的 descriptor，而不是再堆更复杂的 classifier

## 7. Recommended Next Step

当前最合理的下一步不是继续榨 `convection`，也不是再加一个很 fancy 的模型，而是：

### Option A: Better Family-Aware Descriptors

对 `convection` 和 `reaction` 各自定义更像 PDE structure 的 descriptor，然后再看：

- blocked evaluation 能不能改善
- cross-family transfer 能不能改善

如果改善了，才能更有底气说“physics-aware”。

### Option B: Multi-Family Comparison Figure

可以先整理成一张总表或总图，汇总：

- family
- random CV
- blocked-by-param
- blocked-by-n_colloc
- cross-family transfer

这样会非常直观地说明：

> strong interpolation, weak extrapolation/transfer


## 8. Key Output Files

文件，优先看这些：

- [fig2/convection_regime_predictor_v0/baseline_v0/convection_regime_baseline_report_v0.txt](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/baseline_v0/convection_regime_baseline_report_v0.txt)
- [fig2/convection_regime_predictor_v0/ablation_v1/convection_regime_ablation_report_v1.txt](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/ablation_v1/convection_regime_ablation_report_v1.txt)
- [fig2/convection_regime_predictor_v0/proxy_sweep_v2/convection_proxy_sweep_report_v2.txt](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/convection_regime_predictor_v0/proxy_sweep_v2/convection_proxy_sweep_report_v2.txt)
- [fig2/reaction_regime_predictor_v0/baseline_v0/reaction_regime_baseline_report_v0.txt](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/reaction_regime_predictor_v0/baseline_v0/reaction_regime_baseline_report_v0.txt)
- [fig2/pretraining_generalization_v1/pretraining_generalization_report_v1.txt](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/pretraining_generalization_v1/pretraining_generalization_report_v1.txt)

图的话优先看：

- [fig2/pretraining_generalization_v1/blocked_vs_random_accuracy.svg](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/pretraining_generalization_v1/blocked_vs_random_accuracy.svg)
- [fig2/pretraining_generalization_v1/cross_family_transfer_accuracy.svg](/Users/ken/Documents/Research/PINN-archived/Loss-Landscape-Analysis-of-Scientific-Machine-Learning-Models/fig2/pretraining_generalization_v1/cross_family_transfer_accuracy.svg)

## 9. One-Sentence Bottom Line

> We now have strong evidence that regime is predictable before training within PDE family, but current descriptors do not yet support a strong transferable physics-aware predictor claim.














## Meeting Notes

Use easy PDE first, and then we can see if on a very sofisticated another PDE, if the pattern from the easy PDE can be generalized to another more difficult PDE. 

Use 2D PDE or others. 