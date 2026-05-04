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

## 扫参与出图（通常在本仓库外）

若你在本机使用独立脚本目录，常见布局为：

- `physics_informed/scripts/run_phase_invb_ntraj_phys_nested.sh` — **Adam** 相位置 `invb × n_traj` 扫参，内部 `cd` 到本仓库并调用 `run_ode_demo_pendulum.py`。  
- `physics_informed/scripts/run_phase_cl_columnwise_nested.sh` — **CL** 按列 `1/b` 推进。  
- `physics_informed/scripts/plot_neuralode_phase_invb_ntraj_phys.py` — 从某 `OUT` 目录读大量 `*.json` 画热力图。

将上面路径中的 `physics_informed` 换成你实际 clone/放置的位置即可。  
**本 Git 仓库** 以单文件训练与评估为主；**Slurm / 多格扫参** 由这些 shell 组织，不强制随本仓库版本控制。

## 与主 README 的关系

本文件只覆盖 **Neural ODE 摆线实验**；仓库其余内容（landscape、其他 PDE 实验等）见根目录 `README`（若存在）及子项目说明。
