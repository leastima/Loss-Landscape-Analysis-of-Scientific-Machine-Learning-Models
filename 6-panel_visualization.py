# This script is the first version of visualizing the results of the NNCG method, but archived for the reason that I want to add feature to see where the NNCG fails, as it happens very frequently.
import os
import numpy as np
import matplotlib.pyplot as plt
import re
import glob
from matplotlib.colors import Normalize, LogNorm, TwoSlopeNorm
import matplotlib.ticker as mticker
import argparse

# Define parameters
pdes = ["convection"]
# betas = [2, 5, 7, 15, 30, 70]
# n_colloc = [8, 16, 128, 1024, 8192, 16384]
# seeds = [23, 56, 79]
betas = [1, 10, 20, 30, 40, 70]
n_colloc = [10, 16, 128, 1024, 8192, 16384]
# seeds = [123, 234, 345]
seeds = [123]
log_dir = "/scratch/kenzhong/nncg_runs"
two_stage_dir = "/scratch/kenzhong/nncg_runs/two_stage"
result_dir = "/scratch/kenzhong/nncg_results/comparison"

# Create results directory
os.makedirs(result_dir, exist_ok=True)

def parse_log_file(log_file):
    """Parse a log file to extract error metrics."""
    # train_l1_error = None
    # train_l2_error = None
    # test_l1_error = None
    # test_l2_error = None
    
    # if not os.path.exists(log_file):
    #     return train_l1_error, train_l2_error, test_l1_error, test_l2_error
    
    # # Archived: Read the W&B log file and extract errors
    # with open(log_file, 'r') as f:
    #     content = f.read()
        
    #     train_l1_match = re.search(r'wandb:.*train/l1re\s+(\d+\.\d+)', content)
    #     if train_l1_match:
    #         train_l1_error = float(train_l1_match.group(1))
            
    #     train_l2_match = re.search(r'wandb:.*train/l2re\s+(\d+\.\d+)', content)
    #     if train_l2_match:
    #         train_l2_error = float(train_l2_match.group(1))
            
    #     test_l1_match = re.search(r'wandb:.*test/l1re\s+(\d+\.\d+)', content)
    #     if test_l1_match:
    #         test_l1_error = float(test_l1_match.group(1))
            
    #     test_l2_match = re.search(r'wandb:.*test/l2re\s+(\d+\.\d+)', content)
    #     if test_l2_match:
    #         test_l2_error = float(test_l2_match.group(1))
    # return train_l1_error, train_l2_error, test_l1_error, test_l2_error

    training_loss = None
    test_l2_error = None
    
    if not os.path.exists(log_file):
        return training_loss, test_l2_error  # Consistently return 2 values
    
    with open(log_file, 'r') as f:
        lines = f.readlines()
        
        # Find the last epoch line with all metrics
        for line in reversed(lines):
            if line.strip().startswith("Epoch") and "Loss=" in line and "Test_L2=" in line:
                # Parse the epoch line format:
                # "Epoch  2999/3000: Loss=4.2278e-10 (Res=4.70e-12, BC=7.29e-12, IC=1.81e-10) Train_L2=6.2339 Test_L2=8.5263"
                
                # Extract Training Loss (the actual loss the optimizer minimizes)
                loss_match = re.search(r'Loss=([\d\.e\-\+]+)', line)
                if loss_match:
                    training_loss = float(loss_match.group(1))
                
                # Extract Test_L2 Error
                test_l2_match = re.search(r'Test_L2=([\d\.e\-\+]+)', line)
                if test_l2_match:
                    test_l2_error = float(test_l2_match.group(1))
                
                break  # Use the last valid epoch line
    
    return training_loss, test_l2_error


# def get_two_stage_results(pde, beta, seed, num_res):
#     """Get both Phase 1 and Phase 2 results for a specific configuration."""
#     # Phase 1 results
#     phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_phase1.out"
#     p1_train_l1, p1_train_l2, p1_test_l1, p1_test_l2 = parse_log_file(phase1_log)
    
#     # Phase 2 results
#     phase2_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_phase2.out"
#     p2_train_l1, p2_train_l2, p2_test_l1, p2_test_l2 = parse_log_file(phase2_log)
    
#     # Original results (fallback)
#     original_log = f"{log_dir}/{pde}_adam_lbfgs_nncg_b{beta}_s{seed}_nc{n_colloc}.out"
#     o_train_l1, o_train_l2, o_test_l1, o_test_l2 = parse_log_file(original_log)
    
#     # Use original results as fallback if phase results are missing
#     if p1_test_l2 is None and o_test_l2 is not None:
#         p1_train_l1, p1_train_l2 = o_train_l1, o_train_l2
#         p1_test_l1, p1_test_l2 = o_test_l1, o_test_l2
        
#     if p2_test_l2 is None and o_test_l2 is not None:
#         p2_train_l1, p2_train_l2 = o_train_l1, o_train_l2
#         p2_test_l1, p2_test_l2 = o_test_l1, o_test_l2
    
#     return {
#         'phase1': {
#             'train_l1': p1_train_l1,
#             'train_l2': p1_train_l2,
#             'test_l1': p1_test_l1,
#             'test_l2': p1_test_l2
#         },
#         'phase2': {
#             'train_l1': p2_train_l1,
#             'train_l2': p2_train_l2,
#             'test_l1': p2_test_l1,
#             'test_l2': p2_test_l2
#         }
#     }

def get_two_stage_results(pde, beta, seed, n_colloc):
    """Get both Phase 1 and Phase 2 results with comprehensive fallback logic."""
    results = {
        'phase1': {'training_loss': None, 'test_l2': None},
        'phase2': {'training_loss': None, 'test_l2': None},
        'sources': {'phase1': None, 'phase2': None}
    }
    
    # Phase 1 results
    phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}.out"
    p1_loss, p1_test_l2 = parse_log_file(phase1_log)
    
    if p1_test_l2 is None:
        phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_r{n_colloc}.out"
        p1_loss, p1_test_l2 = parse_log_file(phase1_log)
    
    if p1_test_l2 is not None:
        results['phase1'] = {'training_loss': p1_loss, 'test_l2': p1_test_l2}
        results['sources']['phase1'] = 'two_stage'
    
    # Phase 2 results
    phase2_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_phase2.out"
    p2_loss, p2_test_l2 = parse_log_file(phase2_log)
    
    if p2_test_l2 is not None:
        results['phase2'] = {'training_loss': p2_loss, 'test_l2': p2_test_l2}
        results['sources']['phase2'] = 'two_stage'
    else:
        # Fallback to original
        original_log = f"{log_dir}/{pde}_adam_lbfgs_nncg_b{beta}_s{seed}_nc{n_colloc}.out"
        o_loss, o_test_l2 = parse_log_file(original_log)
        
        if o_test_l2 is not None:
            results['phase2'] = {'training_loss': o_loss, 'test_l2': o_test_l2}
            results['sources']['phase2'] = 'original'
    
    return results

# def get_two_stage_results(pde, beta, seed, n_colloc):
#     """Get both Phase 1 and Phase 2 results with comprehensive fallback logic."""
#     results = {
#         'phase1': {'train_l1': None, 'train_l2': None, 'test_l1': None, 'test_l2': None},
#         'phase2': {'train_l1': None, 'train_l2': None, 'test_l1': None, 'test_l2': None},
#         'sources': {'phase1': None, 'phase2': None}
#     }
    
#     # Phase 1 results - primary source: two_stage directory
#     # Try new format first (nc = n_colloc)
#     # phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_phase1.out"
#     phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}.out"
#     p1_train_l1, p1_train_l2, p1_test_l1, p1_test_l2 = parse_log_file(phase1_log)
    
#     # If new format doesn't exist, try old format (r = num_res)
#     if p1_test_l2 is None:
#         # phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_r{n_colloc}_phase1.out"
#         phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_r{n_colloc}.out"
#         p1_train_l1, p1_train_l2, p1_test_l1, p1_test_l2 = parse_log_file(phase1_log)
    
#     if p1_test_l2 is not None:
#         results['phase1'] = {
#             'train_l1': p1_train_l1, 'train_l2': p1_train_l2,
#             'test_l1': p1_test_l1, 'test_l2': p1_test_l2
#         }
#         results['sources']['phase1'] = 'two_stage'
    
#     # Phase 2 results - check multiple sources with fallbacks
    
#     # First try: two_stage phase2 results
#     phase2_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_phase2.out"
#     p2_train_l1, p2_train_l2, p2_test_l1, p2_test_l2 = parse_log_file(phase2_log)
    
#     if p2_test_l2 is not None:
#         results['phase2'] = {
#             'train_l1': p2_train_l1, 'train_l2': p2_train_l2,
#             'test_l1': p2_test_l1, 'test_l2': p2_test_l2
#         }
#         results['sources']['phase2'] = 'two_stage'
#     else:
#         # Second try: original NNCG run
#         original_log = f"{log_dir}/{pde}_adam_lbfgs_nncg_b{beta}_s{seed}_nc{n_colloc}.out"
#         o_train_l1, o_train_l2, o_test_l1, o_test_l2 = parse_log_file(original_log)
        
#         if o_test_l2 is not None:
#             results['phase2'] = {
#                 'train_l1': o_train_l1, 'train_l2': o_train_l2,
#                 'test_l1': o_test_l1, 'test_l2': o_test_l2
#             }
#             results['sources']['phase2'] = 'original'
    
#     # Additional fallback: If we only have Phase 2 data and it's from the original run,
#     # extract the ADAM+LBFGS portion to use as Phase 1 data
#     if (results['sources']['phase1'] is None and 
#         results['sources']['phase2'] == 'original'):
#         # This is a complex fallback that would require parsing the epochs from the log
#         # For simplicity, we'll just note that this case exists but leave it for future work
#         pass
    
#     return results

def calculate_improvement(phase1_val, phase2_val):
    """Calculate percentage improvement from Phase 1 to Phase 2."""
    if phase1_val is None or phase2_val is None:
        return None
    
    if phase1_val == 0:
        return 0  # No improvement possible if Phase 1 is already perfect
    
    # Positive percentage means Phase 2 is better (lower error)
    improvement = 100 * (phase1_val - phase2_val) / phase1_val
    return improvement

def create_comparison_plots(pde):
    """Create comparison plots between Phase 1 and Phase 2 results."""
    global n_colloc, betas, seeds
    # Initialize arrays - now for training loss and test error
    phase1_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    phase2_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    phase1_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    phase2_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    
    # Track which configs have both phases available
    has_both_phases = np.zeros((len(betas), len(n_colloc)), dtype=bool)
    
    # Parse logs for all seeds
    for i, beta in enumerate(betas):
        for j, nc_val in enumerate(n_colloc):
            for k, seed in enumerate(seeds):
                results = get_two_stage_results(pde, beta, seed, nc_val)
                
                # Store Phase 1 results
                phase1_test_l2[i, j, k] = results['phase1']['test_l2']
                phase1_training_loss[i, j, k] = results['phase1']['training_loss']
                
                # Store Phase 2 results  
                phase2_test_l2[i, j, k] = results['phase2']['test_l2']
                phase2_training_loss[i, j, k] = results['phase2']['training_loss']
                
                # Check if both phases have results
                if (results['phase1']['test_l2'] is not None and 
                    results['phase2']['test_l2'] is not None):
                    has_both_phases[i, j] = True
    
    # Calculate mean across seeds
    mean_p1_test_l2 = np.nanmean(phase1_test_l2, axis=2)
    mean_p2_test_l2 = np.nanmean(phase2_test_l2, axis=2)
    mean_p1_training_loss = np.nanmean(phase1_training_loss, axis=2)
    mean_p2_training_loss = np.nanmean(phase2_training_loss, axis=2)
    
    # Calculate improvement percentages
    test_l2_improvement = np.full_like(mean_p1_test_l2, np.nan)
    training_loss_improvement = np.full_like(mean_p1_training_loss, np.nan)
    
    for i in range(len(betas)):
        for j in range(len(n_colloc)):
            test_l2_improvement[i, j] = calculate_improvement(
                mean_p1_test_l2[i, j], mean_p2_test_l2[i, j])
            training_loss_improvement[i, j] = calculate_improvement(
                mean_p1_training_loss[i, j], mean_p2_training_loss[i, j])
    
    # Print stats
    print(f"PDE: {pde}")
    valid_configs = np.count_nonzero(~np.isnan(test_l2_improvement))
    print(f"Found both Phase 1 and 2 data for {valid_configs}/{mean_p1_test_l2.size} configurations")
    
    if valid_configs > 0:
        avg_test_improvement = np.nanmean(test_l2_improvement)
        avg_training_loss_improvement = np.nanmean(training_loss_improvement)
        print(f"Average test L2 improvement: {avg_test_improvement:.2f}%")
        print(f"Average training loss improvement: {avg_training_loss_improvement:.2f}%")
    
    # Create the 6-panel comparison plot
    create_multi_panel_plot(
        pde=pde,
        phase1_test=mean_p1_test_l2,
        phase2_test=mean_p2_test_l2,
        test_improvement=test_l2_improvement,
        phase1_train=mean_p1_training_loss,  # Now training loss
        phase2_train=mean_p2_training_loss,  # Now training loss
        train_improvement=training_loss_improvement,  # Training loss improvement
        has_both_phases=has_both_phases
    )
    
    return {
        'phase1_test': mean_p1_test_l2,
        'phase2_test': mean_p2_test_l2,
        'test_improvement': test_l2_improvement,
        'phase1_train': mean_p1_training_loss,
        'phase2_train': mean_p2_training_loss,
        'train_improvement': training_loss_improvement
    }

def get_robust_norm(data, improvement=False):
    """Create a robust normalization for the data."""
    valid_data = data[~np.isnan(data)]
    
    if len(valid_data) == 0:
        return Normalize(vmin=0, vmax=1)
    
    # For error values (non-improvement)
    if not improvement:
        vmin = max(0, np.nanpercentile(valid_data, 5))
        vmax = np.nanpercentile(valid_data, 95)
        
        # Ensure we have a reasonable range
        if vmax <= vmin:
            vmax = vmin * 1.1 + 0.01
            
        return Normalize(vmin=vmin, vmax=vmax)
    
    # For improvement percentages (can be positive or negative)
    else:
        # Create a diverging colormap centered at zero
        v_abs_max = max(abs(np.nanpercentile(valid_data, 5)), 
                         abs(np.nanpercentile(valid_data, 95)))
        vmin = -v_abs_max
        vmax = v_abs_max
        
        # Handle case where all values are positive or all negative
        if np.all(valid_data >= 0):
            vmin = 0
        elif np.all(valid_data <= 0):
            vmax = 0
            
        return TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

def create_multi_panel_plot(pde, phase1_test, phase2_test, test_improvement,
                           phase1_train, phase2_train, train_improvement,
                           has_both_phases):
    """Create a 6-panel plot comparing Phase 1 and Phase 2 results."""
    
    # Create a 2x3 figure
    fig, axs = plt.subplots(2, 3, figsize=(20, 14))
    
    # Define the data for each panel
    panels = [
        # Row 1: Test Error (unchanged)
        {'data': phase1_test, 'title': 'Phase 1 (Adam+LBFGS)\nTest L2 Error', 
        'ax': axs[0, 0], 'improvement': False},
        {'data': phase2_test, 'title': 'Phase 2 (NNCG)\nTest L2 Error',
        'ax': axs[0, 1], 'improvement': False},
        {'data': test_improvement, 'title': 'Test L2 Error\nImprovement (%)',
        'ax': axs[0, 2], 'improvement': True},
        
        # Row 2: Training Loss (changed from training error)
        {'data': phase1_train, 'title': 'Phase 1 (Adam+LBFGS)\nTraining Loss',
        'ax': axs[1, 0], 'improvement': False},
        {'data': phase2_train, 'title': 'Phase 2 (NNCG)\nTraining Loss',
        'ax': axs[1, 1], 'improvement': False},
        {'data': train_improvement, 'title': 'Training Loss\nImprovement (%)',
        'ax': axs[1, 2], 'improvement': True}
    ]
    
    # Plot each panel
    for panel in panels:
        data = panel['data']
        ax = panel['ax']
        title = panel['title']
        is_improvement = panel['improvement']
        
        if np.count_nonzero(~np.isnan(data)) == 0:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center')
            continue
            
        # Get appropriate normalization
        norm = get_robust_norm(data, improvement=is_improvement)
        
        # Choose colormap based on panel type
        cmap = 'coolwarm_r' if is_improvement else 'viridis_r'
        
        # Create the heatmap
        pcm = ax.pcolormesh(
            range(len(betas)+1),
            range(len(n_colloc)+1),
            data.T,
            cmap=cmap,
            norm=norm,
            edgecolors='w',
            linewidth=0.5
        )
        
        # Add values to cells
        for i in range(len(betas)):
            for j in range(len(n_colloc)):
                if not np.isnan(data[i, j]):
                    value = data[i, j]
                    
                    # Format the text differently for improvement vs error
                    # if is_improvement:
                    #     text = f"{value:+.1f}%" if abs(value) < 1000 else f"{value:+.1e}%"
                    # else:
                    #     text = f"{value:.4f}" if value < 0.001 else f"{value:.4f}"
                    if is_improvement:
                        text = f"{value:+.1f}%" if abs(value) < 1000 else f"{value:+.1e}%"
                    else:
                        # Use scientific notation for training loss panels (bottom row: axs[1,0] and axs[1,1])
                        if "Training Loss" in panel['title']:
                            text = f"{value:.2e}"  # Scientific notation for training loss
                        else:
                            text = f"{value:.4f}"  # Regular format for test error
                    
                    # Add an asterisk for configurations with both phases of data
                    if has_both_phases[i, j] and is_improvement:
                        text = text + "*"
                        
                    # Calculate text color based on normalized value
                    if is_improvement:
                        # For diverging colormap
                        norm_value = (value - norm.vmin) / (norm.vmax - norm.vmin)
                        cell_color = "white" if 0.3 < norm_value < 0.7 else "black"
                    else:
                        # For sequential colormap
                        norm_value = np.clip((value - norm.vmin) / (norm.vmax - norm.vmin), 0, 1)
                        cell_color = "white" if norm_value > 0.5 else "black"
                    
                    ax.text(i + 0.5, j + 0.5, text, 
                          ha="center", va="center", fontsize=9,
                          color=cell_color)
        
        # Set axes properties
        ax.set_aspect('equal')
        ax.set_xlabel('β (Convection Coefficient)', fontsize=12)
        ax.set_ylabel('Number of Collocation Points', fontsize=12)
        ax.set_title(title, fontsize=14)
        
        ax.set_xticks(np.arange(0.5, len(betas), 1))
        ax.set_yticks(np.arange(0.5, len(n_colloc), 1))
        ax.set_xticklabels(betas)
        ax.set_yticklabels(n_colloc)
        
        # Add colorbar
        cb_label = "Error" if not is_improvement else "Improvement (%)"
        cbar = fig.colorbar(pcm, ax=ax, label=cb_label)
    
    # Add a legend for the asterisk
    fig.text(0.5, 0.01, "* = Configuration with both Phase 1 and Phase 2 data available", 
             ha='center', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Add overall title
    plt.suptitle(f'First-Order vs. Second-Order Optimizer Comparison\n{pde.capitalize()} PDE', fontsize=16)
    
    # Adjust layout and save
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{result_dir}/{pde}_phase_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # Process each PDE
    for pde in pdes:
        print(f"\nProcessing PDE: {pde}")
        create_comparison_plots(pde)
    
    print(f"\nPlotting complete. Results saved to {result_dir}")

if __name__ == "__main__":
    main()