import numpy as np
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math

output_dir = '/scratch/kenzhong/nncg_runs/two_stage/system_convection'
cka_files = sorted(glob.glob(os.path.join(output_dir, '**', 'cka_metric.npy'), recursive=True))
mc_files = sorted(glob.glob(os.path.join(output_dir, '**', 'mode_connectivity.npy'), recursive=True))
betas = [1, 10, 20, 30, 40, 70]
n_colloc_values = [10, 16, 128, 1024, 8192, 16384]

def calculate_num_res(n_colloc):
    if n_colloc <= 2:
        num_t = 2
        num_x = 3
        num_res = n_colloc - num_x - 2 * num_t
        if num_res < 1:
            num_res = 1
            num_x = n_colloc - num_res - 2 * num_t
    else:
        sqrt_val = math.sqrt((n_colloc - 2) / 2)
        num_t = math.ceil(sqrt_val)
        if num_t < 2:
            num_t = 2
        num_x = 2 * num_t
        num_res = n_colloc - num_x - 2 * num_t
        grid_size = (num_x - 2) * (num_t - 1)
        if num_res > grid_size:
            num_res = grid_size
            excess = n_colloc - num_res - num_x - 2 * num_t
            num_x += excess
    total_calculated = num_res + num_x + 2 * num_t
    if total_calculated != n_colloc:
        adjustment = n_colloc - total_calculated
        num_x += adjustment
    grid_size = (num_x - 2) * (num_t - 1)
    if num_res > grid_size:
        num_res = grid_size
        num_x = n_colloc - num_res - 2 * num_t
    return num_res

def summarize_matrix(file_path, metric_type='cka'):
    if not os.path.exists(file_path):
        return None
    mat = np.load(file_path)
    valid = mat[~np.isnan(mat) & (mat != 0)]
    num_valid = len(valid)
    num_total = mat.shape[0] * (mat.shape[0] - 1) / 2
    percent_valid = (num_valid / num_total * 100) if num_total > 0 else 0
    mean_val = np.mean(valid) if num_valid > 0 else np.nan
    std_val = np.std(valid) if num_valid > 0 else np.nan
    config_parts = file_path.split('/N_f_')[1].split(f'/{metric_type}_')[0].split('/beta_')
    n_f = int(config_parts[0])
    beta = float(config_parts[1])
    return {
        'beta': beta,
        'n_f': n_f,
        f'avg_{metric_type}': mean_val,
        f'std_{metric_type}': std_val,
        'num_valid_pairs': num_valid,
        'percent_valid': percent_valid
    }

def create_heatmap(metric_name, means_matrix, betas, n_colloc_values):
    fig, ax = plt.subplots(figsize=(10, 8))
    pcm = ax.pcolormesh(range(len(betas) + 1), range(len(n_colloc_values) + 1), means_matrix.T, cmap='viridis_r', edgecolors='w', linewidth=0.5)
    cbar = fig.colorbar(pcm, ax=ax, label=f'Mean {metric_name} Value')
    for i in range(len(betas)):
        for j in range(len(n_colloc_values)):
            value = means_matrix[i, j]
            if not np.isnan(value):
                text = f'{value:.4f}'
                norm_value = (value - np.nanmin(means_matrix)) / (np.nanmax(means_matrix) - np.nanmin(means_matrix)) if np.nanmax(means_matrix) != np.nanmin(means_matrix) else 0.5
                text_color = 'black' if norm_value < 0.5 else 'white'
                ax.text(i + 0.5, j + 0.5, text, ha="center", va="center", fontsize=10, color=text_color)
    ax.set_aspect('equal')
    ax.set_xlabel('β (Convection Coefficient)')
    ax.set_ylabel('Number of Collocation Points')
    ax.set_title(f'Mean {metric_name} Values (Valid Pairs)')
    ax.set_xticks(np.arange(0.5, len(betas), 1))
    ax.set_yticks(np.arange(0.5, len(n_colloc_values), 1))
    ax.set_xticklabels(betas)
    ax.set_yticklabels(n_colloc_values)
    plt.savefig(f'mean_{metric_name.lower()}_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

# Summarize
cka_summary = [summarize_matrix(f, 'cka') for f in cka_files if summarize_matrix(f, 'cka')]
df_cka = pd.DataFrame(cka_summary).sort_values(['beta', 'n_f'])
df_cka.to_csv('cka_summary.csv', index=False)
mc_summary = [summarize_matrix(f, 'mc') for f in mc_files if summarize_matrix(f, 'mc')]
df_mc = pd.DataFrame(mc_summary).sort_values(['beta', 'n_f'])
df_mc.to_csv('mc_summary.csv', index=False)
df_combined = pd.merge(df_cka, df_mc, on=['beta', 'n_f'], how='outer', suffixes=('_cka', '_mc'))
df_combined.to_csv('checkpoint_summary.csv', index=False)
print(df_combined)

# Heatmaps
cka_means = np.full((len(betas), len(n_colloc_values)), np.nan)
mc_means = np.full((len(betas), len(n_colloc_values)), np.nan)
for row in cka_summary:
    i = betas.index(row['beta'])
    j = n_colloc_values.index(row['n_f'] + (2 + 4 * math.ceil(math.sqrt((row['n_f'] - 2) / 2))))
    cka_means[i, j] = row['avg_cka']
for row in mc_summary:
    i = betas.index(row['beta'])
    j = n_colloc_values.index(row['n_f'] + (2 + 4 * math.ceil(math.sqrt((row['n_f'] - 2) / 2))))
    mc_means[i, j] = row['avg_mc']
create_heatmap('CKA', cka_means, betas, n_colloc_values)
create_heatmap('MC', mc_means, betas, n_colloc_values)

# Line plots for trends
fig, ax = plt.subplots(figsize=(10,6))
for beta in df_combined['beta'].unique():
    subset = df_combined[df_combined['beta'] == beta]
    ax.plot(subset['n_f'], subset['avg_cka'], label=f'beta={beta}')
ax.set_xlabel('N_f (Effective Collocation Points)')
ax.set_ylabel('Avg CKA')
ax.set_title('Avg CKA vs Collocation Points by Beta')
ax.legend()
plt.savefig('avg_cka_vs_nf.png')
plt.close()

fig, ax = plt.subplots(figsize=(10,6))
for beta in df_combined['beta'].unique():
    subset = df_combined[df_combined['beta'] == beta]
    ax.plot(subset['n_f'], subset['percent_valid_cka'], label=f'beta={beta}')
ax.set_xlabel('N_f')
ax.set_ylabel('% Valid Models')
ax.set_title('% Converged Models vs Collocation Points')
ax.legend()
plt.savefig('percent_valid_vs_nf.png')
plt.close()

print("Analysis complete: CSVs/Plots saved.")