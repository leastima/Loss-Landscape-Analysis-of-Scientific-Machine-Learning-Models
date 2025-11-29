import os
import numpy as np
import matplotlib.pyplot as plt
import re
import glob
from matplotlib.colors import Normalize, LogNorm
import argparse

# Define parameters - these match those used in parallel_sweep.sh
pdes = ["convection"]  # Current sweep only used convection
betas = [2, 5, 7, 15, 30, 70]
num_res_values = [8, 16, 128, 1024, 8192, 16384]  # Collocation points
optimizers = ["adam_lbfgs_nncg"]  # Current sweep uses NNCG optimizer
seeds = [23, 56, 79]  # Can update if multiple seeds were used
log_dir = "/scratch/kenzhong/nncg_runs"
result_dir = "/scratch/kenzhong/nncg_results"

# Create results directory if it doesn't exist
os.makedirs(result_dir, exist_ok=True)

def parse_log_file(log_file):
    """Parse the NNCG log file to extract training and test errors."""
    train_l1_error = None
    train_l2_error = None
    test_l1_error = None
    test_l2_error = None
    
    if not os.path.exists(log_file):
        return train_l1_error, train_l2_error, test_l1_error, test_l2_error
    
    with open(log_file, 'r') as f:
        content = f.read()
        
        # search directly for the specific metric lines
        train_l1_match = re.search(r'wandb:.*train/l1re\s+(\d+\.\d+)', content)
        if train_l1_match:
            train_l1_error = float(train_l1_match.group(1))
            print(f"Found train/l1re: {train_l1_error}")
            
        train_l2_match = re.search(r'wandb:.*train/l2re\s+(\d+\.\d+)', content)
        if train_l2_match:
            train_l2_error = float(train_l2_match.group(1))
            print(f"Found train/l2re: {train_l2_error}")
            
        test_l1_match = re.search(r'wandb:.*test/l1re\s+(\d+\.\d+)', content)
        if test_l1_match:
            test_l1_error = float(test_l1_match.group(1))
            print(f"Found test/l1re: {test_l1_error}")
            
        test_l2_match = re.search(r'wandb:.*test/l2re\s+(\d+\.\d+)', content)
        if test_l2_match:
            test_l2_error = float(test_l2_match.group(1))
            print(f"Found test/l2re: {test_l2_error}")
    
    print(train_l1_error, train_l2_error, test_l1_error, test_l2_error)
    return train_l1_error, train_l2_error, test_l1_error, test_l2_error

def get_robust_norm(data, log_scale=False, percentile_low=5, percentile_high=95):
    """
    Creates a robust normalization based on percentiles to handle outliers
    
    Args:
        data: numpy array with potentially NaN values
        log_scale: whether to use logarithmic scale
        percentile_low: lower percentile cutoff (default 5%)
        percentile_high: upper percentile cutoff (default 95%)
    
    Returns:
        norm: A matplotlib normalization object
    """
    valid_data = data[~np.isnan(data)]
    
    if len(valid_data) == 0:
        return Normalize(vmin=0, vmax=1)
    
    # Get percentile values
    vmin = max(0, np.nanpercentile(data, percentile_low))
    vmax = np.nanpercentile(data, percentile_high)
    
    # Ensure we have a reasonable range
    if vmax <= vmin:
        vmax = vmin * 1.1 + 0.01
    
    # Create appropriate normalization
    if log_scale and vmin > 0:
        return LogNorm(vmin=vmin, vmax=vmax)
    else:
        return Normalize(vmin=vmin, vmax=vmax)

def create_heatmaps_for_pde_optimizer(pde, optimizer):
    """Create heatmaps for a specific PDE and optimizer combination."""
    # Initialize arrays for all seeds
    train_l1_errors = np.full((len(betas), len(num_res_values), len(seeds)), np.nan)
    train_l2_errors = np.full((len(betas), len(num_res_values), len(seeds)), np.nan)
    test_l1_errors = np.full((len(betas), len(num_res_values), len(seeds)), np.nan)
    test_l2_errors = np.full((len(betas), len(num_res_values), len(seeds)), np.nan)
    
    # Parse logs for all seeds
    for i, beta in enumerate(betas):
        for j, num_res in enumerate(num_res_values):
            for k, seed in enumerate(seeds):
                # File pattern includes seed and other parameters
                log_file = f"{log_dir}/{pde}_{optimizer}_b{beta}_s{seed}_r{num_res}.out"
                
                # Debug output to check if files exist
                if not os.path.exists(log_file):
                    print(f"Warning: File not found: {log_file}")
                    continue
                
                train_l1, train_l2, test_l1, test_l2 = parse_log_file(log_file)
                
                if train_l1 is not None:
                    train_l1_errors[i, j, k] = train_l1
                if train_l2 is not None:
                    train_l2_errors[i, j, k] = train_l2
                if test_l1 is not None:
                    test_l1_errors[i, j, k] = test_l1
                if test_l2 is not None:
                    test_l2_errors[i, j, k] = test_l2
    
    # Calculate mean across seeds
    mean_train_l1 = np.nanmean(train_l1_errors, axis=2)
    mean_train_l2 = np.nanmean(train_l2_errors, axis=2)
    mean_test_l1 = np.nanmean(test_l1_errors, axis=2)
    mean_test_l2 = np.nanmean(test_l2_errors, axis=2)
    
    # Print stats
    print(f"PDE: {pde}, Optimizer: {optimizer}")
    print(f"Found data for {np.count_nonzero(~np.isnan(mean_test_l2))}/{mean_test_l2.size} configurations")
    
    # Create test L2 error heatmap (main metric)
    plot_heatmap(mean_test_l2, pde, optimizer, "Test L2 Relative Error", f"{pde}_{optimizer}_test_l2")
    
    # Create train L2 error heatmap
    plot_heatmap(mean_train_l2, pde, optimizer, "Train L2 Relative Error", f"{pde}_{optimizer}_train_l2")
    
    # Create test L1 error heatmap
    plot_heatmap(mean_test_l1, pde, optimizer, "Test L1 Relative Error", f"{pde}_{optimizer}_test_l1")
    
    # Create train L1 error heatmap
    plot_heatmap(mean_train_l1, pde, optimizer, "Train L1 Relative Error", f"{pde}_{optimizer}_train_l1")
    
    # Return the mean values for further analysis
    return {
        'train_l1': mean_train_l1,
        'train_l2': mean_train_l2,
        'test_l1': mean_test_l1,
        'test_l2': mean_test_l2
    }

def plot_heatmap(data, pde, optimizer, title_metric, filename_suffix):
    """Create and save a single heatmap."""
    if np.count_nonzero(~np.isnan(data)) == 0:
        print(f"No valid data for {title_metric}, skipping plot")
        return
    
    # Create robust normalization
    norm = get_robust_norm(data, log_scale=False)
    
    # Print normalization range for reference
    print(f"{title_metric} range: {norm.vmin:.6f} to {norm.vmax:.6f}")
    
    # Create figure
    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    
    # Create pcolormesh with square cells
    pcm = ax.pcolormesh(
        range(len(betas)+1),  # Add +1 for proper cell boundaries
        range(len(num_res_values)+1),
        data.T,  # Transpose to match expected format
        cmap='viridis_r',
        norm=norm,
        edgecolors='w',
        linewidth=0.5
    )
    
    # Add values to each cell
    for i in range(len(betas)):
        for j in range(len(num_res_values)):
            if not np.isnan(data[i, j]):
                value = data[i, j]
                if value < 0.001:
                    text = f"{value:.1e}"
                else:
                    text = f"{value:.4f}"
                
                # Calculate normalized value for text color
                norm_value = np.clip((value - norm.vmin) / (norm.vmax - norm.vmin), 0, 1)
                ax.text(i + 0.5, j + 0.5, text, 
                      ha="center", va="center", fontsize=8,
                      color="white" if norm_value > 0.5 else "black")
    
    # Set square aspect ratio
    ax.set_aspect('equal')
    
    # Add labels and title
    ax.set_xlabel('β (Convection Coefficient)', fontsize=12)
    ax.set_ylabel('Number of Collocation Points', fontsize=12)
    ax.set_title(f'{optimizer.upper()}: {title_metric} for {pde.capitalize()} PDE (5-95 percentile scale)', fontsize=14)
    
    # Set proper tick positions and labels
    ax.set_xticks(np.arange(0.5, len(betas), 1))
    ax.set_yticks(np.arange(0.5, len(num_res_values), 1))
    ax.set_xticklabels(betas)
    ax.set_yticklabels(num_res_values)
    
    # Add colorbar
    cbar = plt.colorbar(pcm, ax=ax, label=title_metric)
    cbar.ax.text(0.5, 1.05, f'max: {np.nanmax(data):.3e}', 
                ha='center', va='bottom', transform=cbar.ax.transAxes, fontsize=8)
    
    # Display statistics
    textstr = f"Average {title_metric}: {np.nanmean(data):.4f}\n"
    textstr += f"Based on {len(seeds)} seeds"
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    # Save and close
    plt.tight_layout()
    plt.savefig(f'{result_dir}/{filename_suffix}.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_combined_heatmaps():
    """Create a figure with all four metrics in a 2x2 grid."""
    for pde in pdes:
        for optimizer in optimizers:
            # Process all the data first
            results = create_heatmaps_for_pde_optimizer(pde, optimizer)
            
            # Create a 2x2 figure with all metrics
            fig, axs = plt.subplots(2, 2, figsize=(16, 14))
            
            # Define the metrics to plot
            metrics = [
                ('test_l2', 'Test L2 Relative Error', axs[0, 0]),
                ('test_l1', 'Test L1 Relative Error', axs[0, 1]),
                ('train_l2', 'Train L2 Relative Error', axs[1, 0]),
                ('train_l1', 'Train L1 Relative Error', axs[1, 1])
            ]
            
            for metric_key, title, ax in metrics:
                data = results[metric_key]
                
                if np.count_nonzero(~np.isnan(data)) == 0:
                    ax.text(0.5, 0.5, f"No valid data for {title}", 
                            ha='center', va='center', transform=ax.transAxes)
                    continue
                
                norm = get_robust_norm(data)
                
                pcm = ax.pcolormesh(
                    range(len(betas)+1),
                    range(len(num_res_values)+1),
                    data.T,
                    cmap='viridis_r',
                    norm=norm,
                    edgecolors='w',
                    linewidth=0.5
                )
                
                # Add values to each cell
                for i in range(len(betas)):
                    for j in range(len(num_res_values)):
                        if not np.isnan(data[i, j]):
                            value = data[i, j]
                            if value < 0.001:
                                text = f"{value:.1e}"
                            else:
                                text = f"{value:.4f}"
                            
                            norm_value = np.clip((value - norm.vmin) / (norm.vmax - norm.vmin), 0, 1)
                            ax.text(i + 0.5, j + 0.5, text, 
                                  ha="center", va="center", fontsize=8,
                                  color="white" if norm_value > 0.5 else "black")
                
                ax.set_aspect('equal')
                ax.set_xlabel('β (Convection Coefficient)', fontsize=12)
                ax.set_ylabel('Number of Collocation Points', fontsize=12)
                ax.set_title(f'{title}', fontsize=14)
                
                ax.set_xticks(np.arange(0.5, len(betas), 1))
                ax.set_yticks(np.arange(0.5, len(num_res_values), 1))
                ax.set_xticklabels(betas)
                ax.set_yticklabels(num_res_values)
                
                cbar = fig.colorbar(pcm, ax=ax, label=title)
                cbar.ax.text(0.5, 1.05, f'max: {np.nanmax(data):.3e}', 
                            ha='center', va='bottom', transform=cbar.ax.transAxes, fontsize=8)
            
            plt.suptitle(f'{optimizer.upper()} for {pde.capitalize()} PDE', fontsize=16)
            plt.tight_layout(rect=[0, 0, 1, 0.97])
            plt.savefig(f'{result_dir}/{pde}_{optimizer}_all_metrics.png', dpi=300, bbox_inches='tight')
            plt.close()

def main():
    parser = argparse.ArgumentParser(description="Plot NNCG parameter sweep results")
    parser.add_argument('--combined', action='store_true', help='Create combined plots with all metrics')
    args = parser.parse_args()
    
    # Process each PDE and optimizer combination
    for pde in pdes:
        for optimizer in optimizers:
            print(f"\nProcessing PDE: {pde}, Optimizer: {optimizer}")
            create_heatmaps_for_pde_optimizer(pde, optimizer)
    
    # Create combined plots if requested
    if args.combined:
        print("\nCreating combined metric plots...")
        plot_combined_heatmaps()
    
    print(f"\nPlotting complete. Results saved to {result_dir}")

if __name__ == "__main__":
    main()