# Neural ODE (damped pendulum) — 代码位置与如何跑

本仓库里与 **pendulum + `torchdiffeq.odeint` 的 Neural ODE 训练** 相关的主文件如下。  
（**相位扫参 / Slurm 包装** 若放在单独目录，见文末「扫参脚本」。）

## Notebook：ALM / 理论演示

| 文件 | 说明 |
|------|------|
| [`notebooks/ALM_pr.ipynb`](./notebooks/ALM_pr.ipynb) | **Ren Pu** 的 ALM 相关 **demo**（推导/验证向笔记本；与下方批处理训练入口相互独立）。 |

## 核心训练入口

| 文件 | 说明 |
|------|------|
| [`run_ode_demo_pendulum.py`](./run_ode_demo_pendulum.py) | **主程序**：有阻尼单摆、数据项 + 物理项（PI 风格）、`--method adam \| cl \| alm`、CL 在 `1/b` 上的课程、断点与 JSON 指标等。 |
| [`eval_neuralode_adam_style_losses.py`](./eval_neuralode_adam_style_losses.py) | 对已保存的 **`.ckpt` + `.json`** 复算与训练脚本一致的 `L_data` / `L_phys` 等。 |
| [`plot_neuralode_rollout_error.py`](./plot_neuralode_rollout_error.py) | 简单训练 + rollout 相对误差曲线（单图诊断）。 |
| [`run_aug_node.py`](./run_aug_node.py) | **Augmented Neural ODE** 单格实验（与 `run_ode_demo_pendulum.py` 的默认扫参线不同，属于另一条实验入口）。 |
| [`run_neuralode_nncg_refine.py`](./run_neuralode_nncg_refine.py) | **NNCG 精修**：从已有 Adam 的 `*.json` 热启动，输出同 tag 前缀的 refine `*.json`（相位脚本 `nncg` 波会调用）。 |

依赖：Python 3、`torch`、`torchdiffeq`、`numpy`；GPU 训练建议设置 `DEVICE=cuda`。

### 最小示例（单 cell Adam）

```bash
python run_ode_demo_pendulum.py \
  --b 30 \
  --horizon 5 \
  --niters 50000 \
  --batch-time 5 \
  --phys-points 32 \
  --phys-weight 10 \
  --phys-collocation trajectory_sample \
  --method adam \
  --out-dir /path/to/out \
  --tag my_run
```

常用 CLI（详见 `python run_ode_demo_pendulum.py --help`）：  
`--method cl`、`--cl-inv-step`、`--cl-first-stage-iters`、`--cl-rest-stage-iters`、`--method alm`、物理权重与 collocation 等。

## 输出

- **权重**：`{out-dir}/{tag}.ckpt`（以及 CL stage / Adam resume 等中间文件，视选项而定）。  
- **指标**：`{out-dir}/{tag}.json`（含 `train_time_sec`、`test_mae`、`test_rel_l2_avg` 等）。

## 扫参与出图

### 本仓库 [`scripts/`](./scripts/)（λ=1 全网格 Adam + NNCG + ALM）

| 脚本 | 说明 |
|------|------|
| [`scripts/run_neuralode_phase_inv128_ntr8_lam1_wave.sh`](./scripts/run_neuralode_phase_inv128_ntr8_lam1_wave.sh) | **单波**：`invb ∈ {1,2,4,8,16,32,64,128}` × `n_traj ∈ {1..8}` × `ms ∈ {0,1,2}`（192 cell）；参数 `adam` \| `nncg` \| `alm`；4 路 GPU worker；已有 `{tag}.json` 则 **skip-done** 断点续跑。 |
| [`scripts/run_neuralode_phase_inv128_ntr8_lam1_full_driver.sh`](./scripts/run_neuralode_phase_inv128_ntr8_lam1_full_driver.sh) | **顺序三波** + 相位图：`adam` → `nncg` → `alm`。环境变量 **`SKIP_FINAL_PLOT=1`** 时只跑三波（给下面循环脚本用；图在登录节点另画）。 |
| [`scripts/loop_salloc_neuralode_phase_inv128_ntr8.sh`](./scripts/loop_salloc_neuralode_phase_inv128_ntr8.sh) | **4h×N `salloc` 循环**（Perlmutter：`m5180_g` / `gpu` / `interactive`）；`flock` 单实例、`*.STOP` 优雅退出、队列里已有 `nd_ph128_l1` 则等待；每段结束后刷新 PNG。默认输出根：`$SCRATCH/.../neuralode_phase_inv128_ntr8_lam1_euler`（可用 `NEURALODE_PHASE_*` 覆盖）。 |
| [`scripts/salloc_one_node_neuralode_phase_inv128_ntr8.sh`](./scripts/salloc_one_node_neuralode_phase_inv128_ntr8.sh) | **单次** 4h 四卡跑同一 `full_driver`（便于手动一块）。 |
| [`scripts/make_phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.py`](./scripts/make_phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.py) | **3×2** 热力图（Adam / NNCG / ALM × train 末 K 均值 \| test rel-L2）；`ADAM_BASE` / `NNCG_OUT` / `ALM_OUT` / `COMPARE_PLOT` 等见脚本 docstring。 |

同目录下还有较小网格、NNCG-only 全网格、`inv14` 子集对比、ALM 约束对比等 shell（文件名均以 `run_neuralode_*` / `loop_salloc_neuralode_*` 开头）。

### 可选：独立 `physics_informed` 树

若你在本机另有 `physics_informed` 仓库，其中常见入口为：

- `physics_informed/scripts/run_phase_invb_ntraj_phys_nested.sh` — **Adam** `invb × n_traj` 扫参（`cd` 到本仓库调 `run_ode_demo_pendulum.py`）。  
- `physics_informed/scripts/run_phase_cl_columnwise_nested.sh` — **CL** 按列 `1/b` 推进。  
- `physics_informed/scripts/plot_neuralode_phase_invb_ntraj_phys.py` — 从某 `OUT` 读大量 `*.json` 画热力图。

将路径中的 `physics_informed` 换成你的 clone 位置即可。

## 与主 README 的关系

本文件只覆盖 **Neural ODE 摆线实验**；仓库其余内容（landscape、其他 PDE 实验等）见根目录 `README`（若存在）及子项目说明。
