import numpy as np
import matplotlib.pyplot as plt
import os
import math

# Directory base
base_dir = '/scratch/kenzhong/nncg_runs/two_stage/system_convection'

# Define betas and n_colloc_values (matching your experiment)
betas = [1, 10, 20, 30, 40, 70]
n_colloc_values = [10, 16, 128, 1024, 8192, 16384]

# Function to calculate num_res from n_colloc (mirroring bash logic)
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
    
    # Final adjustment
    total_calculated = num_res + num_x + 2 * num_t
    if total_calculated != n_colloc:
        adjustment = n_colloc - total_calculated
        num_x += adjustment
    
    # Re-check grid
    grid_size = (num_x - 2) * (num_t - 1)
    if num_res > grid_size:
        num_res = grid_size
        num_x = n_colloc - num_res - 2 * num_t
    
    return num_res

# Function to compute mean from matrix
def compute_matrix_mean(npy_path):
    if not os.path.exists(npy_path):
        return np.nan
    
    matrix = np.load(npy_path)
    
    # Get upper triangular (excluding diagonal)
    upper_tri = np.triu(matrix, k=1)
    # Filter non-zero and non-NaN
    valid_values = upper_tri[(upper_tri != 0) & (~np.isnan(upper_tri))]
    if len(valid_values) == 0:
        return np.nan
    
    return np.mean(valid_values)

# Function to create heatmap for a metric
def create_heatmap(metric_name, means_matrix):
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap with reversed colormap
    pcm = ax.pcolormesh(
        range(len(betas) + 1),
        range(len(n_colloc_values) + 1),
        means_matrix.T,
        cmap='viridis_r',  # Reversed colormap
        edgecolors='w',
        linewidth=0.5
    )
    
    # Add colorbar
    cbar = fig.colorbar(pcm, ax=ax, label=f'Mean {metric_name} Value')
    
    # Add annotations
    for i in range(len(betas)):
        for j in range(len(n_colloc_values)):
            value = means_matrix[i, j]
            if not np.isnan(value):
                text = f'{value:.4f}'
                # Adjust text color based on value (relative to colormap range)
                norm_value = (value - np.nanmin(means_matrix)) / (np.nanmax(means_matrix) - np.nanmin(means_matrix)) if np.nanmax(means_matrix) != np.nanmin(means_matrix) else 0.5
                text_color = 'black' if norm_value < 0.5 else 'white'  # Invert due to reversed colormap
                ax.text(i + 0.5, j + 0.5, text, 
                        ha="center", va="center", fontsize=10,
                        color=text_color)
    
    # Set labels and ticks
    ax.set_aspect('equal')
    ax.set_xlabel('β (Convection Coefficient)', fontsize=12)
    ax.set_ylabel('Number of Collocation Points', fontsize=12)
    ax.set_title(f'Mean {metric_name} Values (Upper Triangular Non-Zero/Non-NaN)', fontsize=14)
    
    ax.set_xticks(np.arange(0.5, len(betas), 1))
    ax.set_yticks(np.arange(0.5, len(n_colloc_values), 1))
    ax.set_xticklabels(betas)
    ax.set_yticklabels(n_colloc_values)
    
    # Save and show
    result_dir = "/scratch/kenzhong/nncg_results/comparison"
    os.makedirs(result_dir, exist_ok=True)
    plt.savefig(os.path.join(result_dir, f'mean_{metric_name.lower()}_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()

# Main processing
cka_means = np.full((len(betas), len(n_colloc_values)), np.nan)
mc_means = np.full((len(betas), len(n_colloc_values)), np.nan)

for j, n_colloc in enumerate(n_colloc_values):
    num_res = calculate_num_res(n_colloc)
    n_f_dir = f'N_f_{num_res}'
    
    for i, beta in enumerate(betas):
        beta_dir = f'beta_{float(beta)}'
        beta_path = os.path.join(base_dir, n_f_dir, beta_dir)
        
        # CKA
        cka_path = os.path.join(beta_path, 'cka_metric.npy')
        cka_means[i, j] = compute_matrix_mean(cka_path)
        
        # MC
        mc_path = os.path.join(beta_path, 'mode_connectivity.npy')
        mc_means[i, j] = compute_matrix_mean(mc_path)

# Create plots
create_heatmap('CKA', cka_means)
create_heatmap('MC', mc_means)

# Print summary
print("CKA Means Matrix:")
print(cka_means)
print("\nMC Means Matrix:")
print(mc_means)