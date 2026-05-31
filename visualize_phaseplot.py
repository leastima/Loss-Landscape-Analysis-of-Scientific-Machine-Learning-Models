import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import math
import os
import json
import argparse

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import StrMethodFormatter
from scipy.stats import pearsonr, spearmanr


def get_pde_folder(pde, hc, set_idx, Nf, beta):
    if pde == 'convection':
        ckpt_folder = f'output/system_' + pde + f'/N_f_{Nf}/beta_{float(beta)}/set_{set_idx}/{hc}'
    elif pde == 'reaction':
        ckpt_folder = f'output/system_' + pde + f'/N_f_{Nf}/rho_{float(beta)}/set_{set_idx}/{hc}'
    elif pde == 'reaction_diffusion':
        ckpt_folder = f'output/system_' + pde + f'/N_f_{Nf}/nu_2.0_rho_{float(beta)}/set_{set_idx}/{hc}'
    elif pde == 'wave':
        ckpt_folder = f'output/system_' + pde + f'/N_f_{Nf}/beta_2.0_c_{float(beta)}/set_{set_idx}/{hc}'
    return ckpt_folder


def get_metric_file(ckpt_folder, metric, hc):
    if metric == 'cka':
        file_name = os.path.join(ckpt_folder, 'cka_metric.npy')
    elif 'mc' in metric:
        file_name = os.path.join(ckpt_folder, 'mode_connectivity.npy')
    elif metric == 'EIR':
        file_name = os.path.join(ckpt_folder, 'EIR.npy')
    elif 'cos' in metric:
        file_name = os.path.join(ckpt_folder, 'cos.npy')
    else:
        file_name = os.path.join(ckpt_folder, "base_metrics.npy")
    return file_name


def aggregate_function_mean_nonzero(metrics):
    metrics = np.array(metrics, dtype=float)
    metrics[metrics == 0] = np.nan
    return np.nanmean(metrics)


def get_metric_val(metric_file, metric):
    if metric == 'training_loss':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.nanmean(result['loss'])
    elif metric == 'test_error':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.nanmean(result['test/l2re'])
    elif metric == 'loss_res':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.nanmean(result['loss_res'])
    elif metric == 'loss_bc':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.nanmean(result['loss_bc'])
    elif metric == 'loss_ic':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.nanmean(result['loss_ic'])
    elif metric == 'log_hessian_trace':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.log(np.nanmean(result['hessian_trace']))
    elif metric == 'log_hessian_eigenvalue':
        result = np.load(metric_file, allow_pickle=True).item()
        return np.log(np.nanmean(result['hessian_top_eigenvalue']))
    elif metric == 'cka':
        result = np.load(metric_file, allow_pickle=True).item()
        cka_matrix = result['linear_cka_matrix']
        return aggregate_function_mean_nonzero(cka_matrix)
    elif metric == 'lmc':
        result = np.load(metric_file, allow_pickle=True).item()
        print(metric_file, result.keys())
        mc_matrix = result['lmc_loss_total']
        return aggregate_function_mean_nonzero(mc_matrix)
    elif metric == 'mc':
        result = np.load(metric_file, allow_pickle=True).item()
        mc_matrix = result['mc_loss_total']
        return aggregate_function_mean_nonzero(mc_matrix)


def vminmax(metric):
    if metric == 'training_loss':
        vmin, vmax = 0, 0.1
    elif metric == 'test_error':
        vmin, vmax = 0, 1
    elif metric == 'log_hessian_trace':
        vmin, vmax = 8, 13
    elif metric == 'log_hessian_eigenvalue':
        vmin, vmax = 8, 13
    elif metric == 'cka':
        vmin, vmax = 0.2, 1.0
    elif metric == 'lmc':
        vmin, vmax = -10000, 0
    elif metric == 'mc':
        vmin, vmax = -100, 0
    elif metric == 'EIR':
        vmin, vmax = 0, 0.3
    elif 'cos' in metric:
        vmin, vmax = -0.1, 1
    return vmin, vmax


def plot_2Dphase(phase2D, x_label_list, y_label_list, metric, metric_title, pde, hc, show_values):
    x_label_list = [int(x) for x in x_label_list]

    ticks_fontsize = 24
    label_fontsize = 32
    plt.rcParams['xtick.labelsize'] = ticks_fontsize
    plt.rcParams['ytick.labelsize'] = ticks_fontsize
    plt.rcParams['axes.labelsize'] = label_fontsize

    fig, ax = plt.subplots(1, 1, figsize=(10, 7))
    heatmap = ax.imshow(phase2D, aspect='auto', cmap='viridis_r', origin='lower')

    cbar = plt.colorbar(heatmap, ax=ax)
    cbar.ax.tick_params(labelsize=ticks_fontsize)
    from matplotlib.ticker import FormatStrFormatter
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    ax.set_xticks(np.arange(len(x_label_list)))
    if pde == 'wave':
        ax.set_xticklabels([str(x ** 2) for x in x_label_list])
    else:
        ax.set_xticklabels([str(x) for x in x_label_list])

    ax.set_yticks(np.arange(len(y_label_list)))
    ax.set_yticklabels([str(y) for y in y_label_list])

    x_label = ''
    if pde == 'convection':
        x_label = r'$\beta$'
    elif pde == 'reaction' or pde == 'reaction_diffusion':
        x_label = r'$\rho$'
    elif pde == 'wave':
        x_label = r'$c^2$'

    ax.set_xlabel("PDE Settings", fontsize=label_fontsize)
    ax.set_ylabel('Number of Samples', fontsize=label_fontsize)

    # 如果启用显示值：自适应字体 + 紧凑格式
    if show_values:
        n_cells = max(len(x_label_list), len(y_label_list))
        val_fs = max(5, min(9, int(90 / n_cells)))
        vmin_im = np.nanmin(phase2D)
        vmax_im = np.nanmax(phase2D)
        for i in range(len(y_label_list)):
            for j in range(len(x_label_list)):
                val = phase2D[i, j]
                if not np.isnan(val):
                    ax.text(j, i, _compact_val(val), ha='center', va='center',
                            color='white' if val < (vmin_im + vmax_im) / 2 else 'black',
                            fontsize=val_fs, linespacing=0.9)

    plt.tight_layout()

    save_dir = 'output/phase_plot/' + pde + '/' + hc
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    pdf_path = os.path.join(save_dir, f"{metric}.pdf")
    plt.savefig(pdf_path, bbox_inches='tight')

    # ✅ JSON 同名导出
    json_path = os.path.splitext(pdf_path)[0] + ".json"
    json_data = {
        "title": f"{pde.upper()} {metric_title}",
        "x_axis": x_label_list,
        "y_axis": y_label_list,
        "data_matrix": phase2D.tolist(),
        "units": {
            "x": "PDE Parameter",
            "y": "Number of Samples",
            "data": metric_title
        },
        "notes": f"Generated from {pde} with hyperparameter {hc}."
    }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)


def _compact_val(val):
    """将数值格式化为紧凑字符串（2有效数字），自动选择定点或科学计数法。"""
    if val == 0:
        return '0'
    abs_v = abs(val)
    if 0.01 <= abs_v < 1000:
        return f"{val:.2g}"
    # 科学计数法：拆成两行，减少横向宽度
    s = f"{val:.1e}"
    mantissa, exp_str = s.split('e')
    exp_int = int(exp_str)
    return f"{mantissa}\n×10^{exp_int}"


def _single_phase_plot(phase2D, x_label_list, y_label_list, title, metric_title,
                       pde, hc, show_values, save_path):
    """将一张 phase heatmap 保存为独立 PDF，colormap 与原有 plot_2Dphase 保持一致（auto-scale）。"""
    ticks_fontsize = 20
    label_fontsize = 26
    plt.rcParams['xtick.labelsize'] = ticks_fontsize
    plt.rcParams['ytick.labelsize'] = ticks_fontsize
    plt.rcParams['axes.labelsize'] = label_fontsize

    fig, ax = plt.subplots(1, 1, figsize=(11, 8))
    # 不传 vmin/vmax，与 plot_2Dphase 保持一致，每张图独立 auto-scale
    heatmap = ax.imshow(phase2D, aspect='auto', cmap='viridis_r', origin='lower')
    cbar = fig.colorbar(heatmap, ax=ax)
    cbar.ax.tick_params(labelsize=ticks_fontsize)

    ax.set_title(title, fontsize=label_fontsize)
    ax.set_xticks(np.arange(len(x_label_list)))
    if pde == 'wave':
        ax.set_xticklabels([str(x ** 2) for x in x_label_list], rotation=45, ha='right')
    else:
        ax.set_xticklabels([str(x) for x in x_label_list], rotation=45, ha='right')
    ax.set_yticks(np.arange(len(y_label_list)))
    ax.set_yticklabels([str(y) for y in y_label_list])
    ax.set_xlabel("PDE Settings", fontsize=label_fontsize)
    ax.set_ylabel('Number of Samples', fontsize=label_fontsize)

    if show_values:
        n_cells = max(len(x_label_list), len(y_label_list))
        val_fs = max(5, min(9, int(90 / n_cells)))
        vmin_im = np.nanmin(phase2D)
        vmax_im = np.nanmax(phase2D)
        for ii in range(len(y_label_list)):
            for jj in range(len(x_label_list)):
                val = phase2D[ii, jj]
                if not np.isnan(val):
                    ax.text(jj, ii, _compact_val(val),
                            ha='center', va='center',
                            color='white' if val < (vmin_im + vmax_im) / 2 else 'black',
                            fontsize=val_fs, linespacing=0.9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_before_after_phase(phase2D_before, phase2D_after, x_label_list, y_label_list,
                            metric_key, metric_title, pde, hc, show_values,
                            phase2D_after_test=None):
    """每个 panel（before / after_train / after_test）单独保存一张 PDF，各自 auto-scale（与原有 plot_2Dphase 一致）。"""
    x_label_list = [int(x) for x in x_label_list]
    save_dir = os.path.join('output', 'phase_plot', pde, hc, 'before_after')
    os.makedirs(save_dir, exist_ok=True)
    safe_key = metric_key.replace('/', '_')

    panels = [
        (phase2D_before,     'Before Training',  f"{safe_key}_before.pdf"),
        (phase2D_after,      'After (Train)',     f"{safe_key}_after_train.pdf"),
    ]
    if phase2D_after_test is not None:
        panels.append((phase2D_after_test, 'After (Test)', f"{safe_key}_after_test.pdf"))

    for phase2D, panel_title, fname in panels:
        _single_phase_plot(
            phase2D, x_label_list, y_label_list,
            f"{metric_title} — {panel_title}", metric_title,
            pde, hc, show_values,
            os.path.join(save_dir, fname)
        )

    # 统一 JSON（含所有面板数据）
    json_data = {
        "title": f"{pde.upper()} {metric_title}",
        "x_axis": x_label_list,
        "y_axis": y_label_list,
        "before": phase2D_before.tolist(),
        "after_train": phase2D_after.tolist(),
        "notes": f"From base_metrics.npy before/after/after_test, {pde} {hc}."
    }
    if phase2D_after_test is not None:
        json_data["after_test"] = phase2D_after_test.tolist()
    json_path = os.path.join(save_dir, f"{safe_key}.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)


parser = argparse.ArgumentParser()
parser.add_argument('--hc', type=str, default='none', help='hc method')
parser.add_argument('--set_idx', type=int, nargs='+', default=[10, 11, 12],
                    help='one or more dataset indices; results are averaged across all given indices')
parser.add_argument('--show_values', type=int, default=1, help='show the value')
parser.add_argument(
    '--pde_subset',
    nargs='*',
    default=None,
    help='If set (e.g. `wave`), only build phase plots for these PDE names '
         '(keys in the internal config: convection, reaction, wave, reaction_diffusion).',
)
parser.add_argument(
    '--metrics',
    nargs='*',
    default=None,
    help='If set, only plot these main-grid metrics (e.g. `training_loss`). '
         'Training loss uses nanmean(base_metrics["loss"]) on train collocation — not after_test.',
)
parser.add_argument(
    '--skip_before_after',
    action='store_true',
    help='Skip the before/after/after_test panel exports (separate from main heatmaps).',
)
args = parser.parse_args()

hc = args.hc
set_idx_list = args.set_idx   # now a list
show_values = args.show_values

# ✅ 定义所有 PDE 的配置
if hc == 'alm':
    pde_configs = {
        "convection": {
            "beta_list": [5, 10, 15, 20, 25, 30, 50, 60, 70, 80, 100, 150],
            "Nf_list": [10, 50, 100, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000],
        },
        "reaction": {
            "beta_list": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
            "Nf_list": [5, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000],
        },
        "wave": {
            "beta_list": [0.1, 0.5, 1, 2, 3, 4, 5, 6],
            "Nf_list": [5, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000],
        },
        "reaction_diffusion": {
            "beta_list": [1, 2, 3, 5, 7, 10, 15, 20, 25, 30],
            "Nf_list": [1, 5, 10, 100, 500, 1000, 2000, 5000, 10000],
        },
    }
elif hc == 'none':
    pde_configs = {
        "convection": {
            "beta_list": [5, 10, 15, 20, 25, 30, 50, 70, 100, 150],
            "Nf_list": [10, 50, 200, 500, 1000, 2000, 5000, 10000, 15000, 20000],
        },
        "reaction": {
            "beta_list": [1, 2, 3, 4, 5, 6, 7, 8, 9,10, 11, 12],
            "Nf_list": [2, 5, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000, 20000],
        },
        "wave": {
            "beta_list": [0.1, 0.5, 1, 2, 3, 4, 5, 6],
            "Nf_list": [5, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000],
        },
        "reaction_diffusion": {
            "beta_list": [1, 2, 3, 5, 7, 10, 15, 20, 25, 30],
            "Nf_list": [1, 5, 10, 50, 100, 500, 1000, 2000, 5000, 10000],
        },
    }

if args.pde_subset:
    keys = {k.strip() for k in args.pde_subset if k and str(k).strip()}
    missing = keys - set(pde_configs.keys())
    if missing:
        raise SystemExit(f'--pde_subset unknown keys: {sorted(missing)}; '
                         f'allowed: {sorted(pde_configs.keys())}')
    pde_configs = {k: pde_configs[k] for k in keys if k in pde_configs}

# ✅ 你想要绘制的指标（主热力图；training_loss = nanmean(base_metrics['loss'])，训练 collocation，非 after_test）
metric_list = ['training_loss', 'test_error', 'loss_res', 'loss_bc', 'loss_ic', 'log_hessian_trace', 'log_hessian_eigenvalue']
metric_title_list = [
    'Training loss (nanmean(loss), train)',
    'Test error',
    'loss_res',
    'loss_bc',
    'loss_ic',
    'Log Hessian trace',
    'Log Hessian eigenvalue',
]

if args.metrics:
    want = {k.strip() for k in args.metrics if k and str(k).strip()}
    unknown = want - set(metric_list)
    if unknown:
        raise SystemExit(f'--metrics unknown: {sorted(unknown)}; allowed: {metric_list}')
    pairs = [(m, t) for m, t in zip(metric_list, metric_title_list) if m in want]
    if not pairs:
        raise SystemExit('--metrics matched nothing')
    metric_list, metric_title_list = map(list, zip(*pairs))

# ✅ 主循环：遍历每个 PDE 设置
for pde, config in pde_configs.items():
    beta_list = config["beta_list"]
    Nf_list = config["Nf_list"]

    print(f"\n=== Processing PDE: {pde} ===")

    for metric, metric_title in zip(metric_list, metric_title_list):
        lenx = len(beta_list)
        leny = len(Nf_list)
        phase2D = np.full((leny, lenx), np.nan)

        for j, beta in enumerate(beta_list):
            for i, Nf in enumerate(Nf_list):
                # 收集所有 set_idx 的值，最后取 nanmean
                vals = []
                for sid in set_idx_list:
                    ckpt_folder = get_pde_folder(pde, hc, sid, Nf, beta)
                    metric_file = get_metric_file(ckpt_folder, metric, hc)
                    if not os.path.exists(metric_file):
                        continue
                    try:
                        vals.append(get_metric_val(metric_file, metric))
                    except Exception:
                        pass
                if vals:
                    phase2D[i][j] = np.nanmean(vals)

        print(f"Saving {metric} heatmap for {pde}")
        plot_2Dphase(phase2D, beta_list, Nf_list, metric, metric_title, pde, hc, show_values)

# ========== 训练前/训练后 phase plot：从 base_metrics.npy 的 before/after 读取并可视化 ==========
# Hessian 相关指标在可视化时取 log（与之前 log_hessian_trace / log_hessian_eigenvalue 一致）
before_after_metrics = [
    ('loss_total', 'Total Loss'),
    ('loss_res', 'PDE Loss'),
    ('loss_bc', 'BC Loss'),
    ('loss_ic', 'IC Loss'),
    ('hessian_trace', 'Log Hessian Trace (Total)'),
    ('hessian_max_eigenvalue', 'Log Hessian Max Eigenvalue (Total)'),
    ('hessian_res_trace', 'Log Hessian Trace (PDE)'),
    ('hessian_res_max_eigenvalue', 'Log Hessian Max Eigenvalue (PDE)'),
    ('hessian_bc_trace', 'Log Hessian Trace (BC)'),
    ('hessian_bc_max_eigenvalue', 'Log Hessian Max Eigenvalue (BC)'),
    ('hessian_ic_trace', 'Log Hessian Trace (IC)'),
    ('hessian_ic_max_eigenvalue', 'Log Hessian Max Eigenvalue (IC)'),
]
HESSIAN_BEFORE_AFTER_KEYS = {
    'hessian_trace', 'hessian_max_eigenvalue',
    'hessian_res_trace', 'hessian_res_max_eigenvalue',
    'hessian_bc_trace', 'hessian_bc_max_eigenvalue',
    'hessian_ic_trace', 'hessian_ic_max_eigenvalue',
}

def _before_after_value(raw_val, metric_key):
    """Hessian 相关取 log，避免 log(0)；非 Hessian 原样返回。"""
    val = float(raw_val)
    if metric_key in HESSIAN_BEFORE_AFTER_KEYS:
        return np.log(max(val, 1e-20))
    return val

if not args.skip_before_after:
    for pde, config in pde_configs.items():
        beta_list = config["beta_list"]
        Nf_list = config["Nf_list"]
        lenx, leny = len(beta_list), len(Nf_list)
        for metric_key, metric_title in before_after_metrics:
            phase2D_before = np.full((leny, lenx), np.nan)
            phase2D_after = np.full((leny, lenx), np.nan)
            phase2D_after_test = np.full((leny, lenx), np.nan)
            for j, beta in enumerate(beta_list):
                for i, Nf in enumerate(Nf_list):
                    # 收集所有 set_idx 的值，最后取 nanmean
                    before_vals, after_vals, after_test_vals = [], [], []
                    for sid in set_idx_list:
                        ckpt_folder = get_pde_folder(pde, hc, sid, Nf, beta)
                        metric_file = os.path.join(ckpt_folder, "base_metrics.npy")
                        if not os.path.exists(metric_file):
                            continue
                        try:
                            data = np.load(metric_file, allow_pickle=True).item()
                            if 'before' in data and isinstance(data['before'], dict) and metric_key in data['before']:
                                before_vals.append(_before_after_value(data['before'][metric_key], metric_key))
                            if 'after' in data and isinstance(data['after'], dict) and metric_key in data['after']:
                                after_vals.append(_before_after_value(data['after'][metric_key], metric_key))
                            if 'after_test' in data and isinstance(data['after_test'], dict) and metric_key in data['after_test']:
                                after_test_vals.append(_before_after_value(data['after_test'][metric_key], metric_key))
                        except Exception:
                            pass
                    if before_vals:
                        phase2D_before[i, j] = np.nanmean(before_vals)
                    if after_vals:
                        phase2D_after[i, j] = np.nanmean(after_vals)
                    if after_test_vals:
                        phase2D_after_test[i, j] = np.nanmean(after_test_vals)
            if np.any(~np.isnan(phase2D_before)) or np.any(~np.isnan(phase2D_after)):
                has_test = np.any(~np.isnan(phase2D_after_test))
                print(f"Saving before/after{'/after_test' if has_test else ''} {metric_key} for {pde}")
                plot_before_after_phase(
                    phase2D_before, phase2D_after, beta_list, Nf_list,
                    metric_key, metric_title, pde, hc, show_values,
                    phase2D_after_test=phase2D_after_test if has_test else None
                )