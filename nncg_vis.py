# This is the modified visualization script to analyze NNCG performance with nncg_mu and nncg_rank sweep.
# Visualizes Phase 1 vs Phase 2 results and shows the portion of successful Phase 2 runs.
import os
import numpy as np
import matplotlib.pyplot as plt
import re
from matplotlib.colors import Normalize, TwoSlopeNorm
import matplotlib.ticker as mticker

ticks_fontsize = 24
label_fontsize = 32
default_figsize = (10, 7)

plt.rcParams['xtick.labelsize'] = ticks_fontsize
plt.rcParams['ytick.labelsize'] = ticks_fontsize
plt.rcParams['axes.labelsize'] = label_fontsize

# Define parameters
pdes = ["convection"]
betas = [1, 10, 20, 30, 40, 70]
n_colloc = [10, 16, 128, 1024, 8192, 16384]
seeds = [123, 234, 345]   # Warning: Parsing phase 1 didn't use this seed in the function! 
# nncg_mu = [0.001, 0.01, 0.1]  # Example values for nncg_mu
# nncg_rank = [60, 120, 180]       # Example values for nncg_rank
# nncg_mu = [0.00001, 0.0001, 0.001, 0.01, 0.1]  # Example values for nncg_mu
nncg_mu = [0.0001, 0.001, 0.01, 0.1]  # Example values for nncg_mu
nncg_rank = [60]       # Example values for nncg_rank
two_stage_dir = "/scratch/kenzhong/nncg/nncg_good_results/two_stage"
result_dir = "/scratch/kenzhong/nncg/nncg_results/comparison"
# Control success rate plot visibility
show_success_rate = True  # Set to False to hide the success rate plot

# Create results directory
os.makedirs(result_dir, exist_ok=True)

# def parse_log_file(log_file):
#     """Parse a log file to extract error metrics, ensuring final epoch and valid metrics."""
#     training_loss = None
#     test_l2_error = None
    
#     if not os.path.exists(log_file):
#         return training_loss, test_l2_error
    
#     with open(log_file, 'r') as f:
#         lines = f.readlines()
        
#         # Find the last epoch line
#         for line in reversed(lines):
#             if line.strip().startswith("Epoch"):
#                 # Extract epoch info (e.g., "Epoch  1999/2000")
#                 epoch_match = re.match(r'Epoch\s+(\d+)/(\d+):', line.strip())
#                 if epoch_match:
#                     last_epoch, total_epochs = map(int, epoch_match.groups())
#                     # Check if this is the final epoch (last_epoch == total_epochs - 1)
#                     if last_epoch != total_epochs - 1:
#                         break  # Not the final epoch, likely a failed run
                    
#                     # Check for Loss and Test_L2
#                     if "Loss=" in line and "Test_L2=" in line:
#                         # Extract Loss (match scientific notation or nan)
#                         loss_match = re.search(r'Loss=([\d\.e\-\+]+|nan)', line)
#                         test_l2_match = re.search(r'Test_L2=([\d\.e\-\+]+|nan)', line)
                        
#                         if loss_match and test_l2_match:
#                             loss_str = loss_match.group(1)
#                             test_l2_str = test_l2_match.group(1)
                            
#                             # Check for nan
#                             if loss_str == 'nan' or test_l2_str == 'nan':
#                                 break  # Invalid metrics, treat as failed
                            
#                             try:
#                                 training_loss = float(loss_str)
#                                 test_l2_error = float(test_l2_str)
#                             except ValueError:
#                                 break  # Invalid float conversion, treat as failed
                            
#                             # If we reach here, metrics are valid
#                             return training_loss, test_l2_error
#                 break  # No need to check earlier lines if epoch line found
    
#     return training_loss, test_l2_error

def parse_log_file(log_file):
    """Parse a log file to extract error metrics, using the last valid epoch (not necessarily the final one)."""
    training_loss = None
    test_l2_error = None
    highest_epoch = -1
    total_epochs = None
    
    if not os.path.exists(log_file):
        return training_loss, test_l2_error
    
    with open(log_file, 'r') as f:
        lines = f.readlines()
        
        # Find the last valid epoch with non-nan metrics
        for line in reversed(lines):
            if line.strip().startswith("Epoch"):
                # Extract epoch info (e.g., "Epoch  499/2000")
                epoch_match = re.match(r'Epoch\s+(\d+)/(\d+):', line.strip())
                if epoch_match:
                    curr_epoch, total_epochs = map(int, epoch_match.groups())
                    
                    # Skip if we already found a valid epoch with higher number
                    if curr_epoch < highest_epoch:
                        continue
                    
                    # Check for Loss and Test_L2
                    if "Loss=" in line and "Test_L2=" in line:
                        # Extract Loss (match scientific notation or nan)
                        loss_match = re.search(r'Loss=([\d\.e\-\+]+|nan)', line)
                        test_l2_match = re.search(r'Test_L2=([\d\.e\-\+]+|nan)', line)
                        
                        if loss_match and test_l2_match:
                            loss_str = loss_match.group(1)
                            test_l2_str = test_l2_match.group(1)
                            
                            # Skip if values are nan
                            if loss_str == 'nan' or test_l2_str == 'nan':
                                continue
                            
                            try:
                                curr_training_loss = float(loss_str)
                                curr_test_l2_error = float(test_l2_str)
                                
                                # Update values and highest epoch
                                training_loss = curr_training_loss
                                test_l2_error = curr_test_l2_error
                                highest_epoch = curr_epoch
                                
                                # If this is the final epoch, we can stop searching
                                if curr_epoch == total_epochs - 1:
                                    break
                            except ValueError:
                                continue  # Invalid float conversion, try next line
    
    # # Log which epoch was used if not the final one
    # if training_loss is not None and highest_epoch < total_epochs - 1:
    #     print(f"Warning: Using metrics from epoch {highest_epoch}/{total_epochs} for {os.path.basename(log_file)} as final epoch was not available")
    
    return training_loss, test_l2_error

def get_two_stage_results(pde, beta, seed, n_colloc):
    """Get Phase 1 and Phase 2 results, tracking success/failure for Phase 2."""
    results = {
        'phase1': {'training_loss': None, 'test_l2': None},
        'phase2': {'training_loss': [], 'test_l2': [], 'success_count': 0, 'total_count': 0},
        'sources': {'phase1': None, 'phase2': None}
    }
    
    # Phase 1 results (unchanged)
    phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_phase1.out"
    # phase1_log = f"{two_stage_dir}/{pde}_b{beta}_s123_nc{n_colloc}.out"
    p1_loss, p1_test_l2 = parse_log_file(phase1_log)
    
    if p1_test_l2 is not None:
        results['phase1'] = {'training_loss': p1_loss, 'test_l2': p1_test_l2}
        results['sources']['phase1'] = 'two_stage'
    
    # Phase 2 results: Sweep over nncg_mu and nncg_rank
    total_runs = len(nncg_mu) * len(nncg_rank)
    success_count = 0
    
    for mu in nncg_mu:
        for rank in nncg_rank:
            # phase2_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_mu{mu}_rank{rank}_phase2.out"
            phase2_log = f"{two_stage_dir}/{pde}_b{beta}_s{seed}_nc{n_colloc}_mu{mu}.out"
            p2_loss, p2_test_l2 = parse_log_file(phase2_log)
            
            results['phase2']['training_loss'].append(p2_loss)
            results['phase2']['test_l2'].append(p2_test_l2)
            
            if p2_test_l2 is not None:
                success_count += 1
                print(f"Phase 2 run with beta={beta}, seed={seed}, n_colloc={n_colloc}, mu={mu}, rank={rank} succeeded.")
    
    results['phase2']['success_count'] = success_count
    results['phase2']['total_count'] = total_runs
    
    return results

def calculate_improvement(phase1_val, phase2_vals):
    """Calculate mean percentage improvement from Phase 1 to Phase 2."""
    if phase1_val is None:
        return None
    
    valid_phase2 = [v for v in phase2_vals if v is not None]
    if not valid_phase2:
        return None
    
    mean_phase2 = np.mean(valid_phase2)
    if phase1_val == 0:
        return 0
    
    improvement = 100 * (phase1_val - mean_phase2) / phase1_val
    return improvement

# def create_comparison_plots(pde):
#     """Create comparison plots including success rate of Phase 2 runs."""
#     global n_colloc, betas, seeds
#     # Initialize arrays
#     phase1_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     phase1_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     phase2_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     phase2_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     success_rates = np.zeros((len(betas), len(n_colloc)))
#     has_both_phases = np.zeros((len(betas), len(n_colloc)), dtype=bool)
    
#     # Parse logs for all configurations
#     for i, beta in enumerate(betas):
#         for j, nc_val in enumerate(n_colloc):
#             total_success_count = 0
#             total_runs = 0
#             for k, seed in enumerate(seeds):
#                 results = get_two_stage_results(pde, beta, seed, nc_val)
                
#                 # Store Phase 1 results
#                 phase1_test_l2[i, j, k] = results['phase1']['test_l2']
#                 phase1_training_loss[i, j, k] = results['phase1']['training_loss']
                
#                 # Store Phase 2 results (mean of valid runs)
#                 valid_test_l2 = [v for v in results['phase2']['test_l2'] if v is not None]
#                 valid_train_loss = [v for v in results['phase2']['training_loss'] if v is not None]
                
#                 if valid_test_l2:
#                     phase2_test_l2[i, j, k] = np.mean(valid_test_l2)
#                 if valid_train_loss:
#                     phase2_training_loss[i, j, k] = np.mean(valid_train_loss)
                
#                 # Accumulate success counts across all seeds
#                 total_success_count += results['phase2']['success_count']
#                 total_runs += results['phase2']['total_count']
                
#                 # Check if both phases have results for this seed
#                 if (results['phase1']['test_l2'] is not None and valid_test_l2):
#                     has_both_phases[i, j] = True
            
#             # Calculate overall success rate for this configuration
#             if total_runs > 0:
#                 success_rates[i, j] = 100 * total_success_count / total_runs
    
#     # Calculate mean across seeds
#     mean_p1_test_l2 = np.nanmean(phase1_test_l2, axis=2)
#     mean_p2_test_l2 = np.nanmean(phase2_test_l2, axis=2)
#     mean_p1_training_loss = np.nanmean(phase1_training_loss, axis=2)
#     mean_p2_training_loss = np.nanmean(phase2_training_loss, axis=2)
    
#     # Calculate improvement percentages - fixed to use all seeds
#     test_l2_improvement = np.full_like(mean_p1_test_l2, np.nan)
#     training_loss_improvement = np.full_like(mean_p1_training_loss, np.nan)
    
#     for i in range(len(betas)):
#         for j in range(len(n_colloc)):
#             # Collect Phase 2 values from all seeds for this configuration
#             phase2_test_values = []
#             phase2_train_values = []
            
#             for k, seed in enumerate(seeds):
#                 results = get_two_stage_results(pde, betas[i], seed, n_colloc[j])
#                 phase2_test_values.extend([v for v in results['phase2']['test_l2'] if v is not None])
#                 phase2_train_values.extend([v for v in results['phase2']['training_loss'] if v is not None])
            
#             # Calculate improvements using all available Phase 2 data
#             test_l2_improvement[i, j] = calculate_improvement(
#                 mean_p1_test_l2[i, j], phase2_test_values)
#             training_loss_improvement[i, j] = calculate_improvement(
#                 mean_p1_training_loss[i, j], phase2_train_values)
#     # phase1_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     # phase1_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     # phase2_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     # phase2_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
#     # success_rates = np.zeros((len(betas), len(n_colloc)))
#     # has_both_phases = np.zeros((len(betas), len(n_colloc)), dtype=bool)
    
#     # # Parse logs for all configurations
#     # for i, beta in enumerate(betas):
#     #     for j, nc_val in enumerate(n_colloc):
#     #         for k, seed in enumerate(seeds):
#     #             results = get_two_stage_results(pde, beta, seed, nc_val)
                
#     #             # Store Phase 1 results
#     #             phase1_test_l2[i, j, k] = results['phase1']['test_l2']
#     #             phase1_training_loss[i, j, k] = results['phase1']['training_loss']
                
#     #             # Store Phase 2 results (mean of valid runs)
#     #             valid_test_l2 = [v for v in results['phase2']['test_l2'] if v is not None]
#     #             valid_train_loss = [v for v in results['phase2']['training_loss'] if v is not None]
                
#     #             if valid_test_l2:
#     #                 phase2_test_l2[i, j, k] = np.mean(valid_test_l2)
#     #             if valid_train_loss:
#     #                 phase2_training_loss[i, j, k] = np.mean(valid_train_loss)
                
#     #             # Calculate success rate
#     #             success_rates[i, j] = 100 * results['phase2']['success_count'] / results['phase2']['total_count']
                
#     #             # Check if both phases have results
#     #             if (results['phase1']['test_l2'] is not None and valid_test_l2):
#     #                 has_both_phases[i, j] = True
    
#     # # Calculate mean across seeds
#     # mean_p1_test_l2 = np.nanmean(phase1_test_l2, axis=2)
#     # mean_p2_test_l2 = np.nanmean(phase2_test_l2, axis=2)
#     # mean_p1_training_loss = np.nanmean(phase1_training_loss, axis=2)
#     # mean_p2_training_loss = np.nanmean(phase2_training_loss, axis=2)
    
#     # # Calculate improvement percentages
#     # test_l2_improvement = np.full_like(mean_p1_test_l2, np.nan)
#     # training_loss_improvement = np.full_like(mean_p1_training_loss, np.nan)
    
#     # for i in range(len(betas)):
#     #     for j in range(len(n_colloc)):
#     #         results = get_two_stage_results(pde, betas[i], seeds[0], n_colloc[j])
#     #         test_l2_improvement[i, j] = calculate_improvement(
#     #             mean_p1_test_l2[i, j], results['phase2']['test_l2'])
#     #         training_loss_improvement[i, j] = calculate_improvement(
#     #             mean_p1_training_loss[i, j], results['phase2']['training_loss'])
    
#     # Print stats
#     print(f"PDE: {pde}")
#     valid_configs = np.count_nonzero(~np.isnan(test_l2_improvement))
#     print(f"Found both Phase 1 and 2 data for {valid_configs}/{mean_p1_test_l2.size} configurations")
#     avg_success_rate = np.mean(success_rates)
#     print(f"Average Phase 2 success rate: {avg_success_rate:.2f}%")
#     if valid_configs > 0:
#         avg_test_improvement = np.nanmean(test_l2_improvement)
#         avg_training_loss_improvement = np.nanmean(training_loss_improvement)
#         print(f"Average test L2 improvement: {avg_test_improvement:.2f}%")
#         print(f"Average training loss improvement: {avg_training_loss_improvement:.2f}%")
    
#     # Create the 7-panel comparison plot
#     create_multi_panel_plot(
#         pde=pde,
#         phase1_test=mean_p1_test_l2,
#         phase2_test=mean_p2_test_l2,
#         test_improvement=test_l2_improvement,
#         phase1_train=mean_p1_training_loss,
#         phase2_train=mean_p2_training_loss,
#         train_improvement=training_loss_improvement,
#         success_rates=success_rates,
#         has_both_phases=has_both_phases,
#         show_success_rate=show_success_rate
#     )
    
#     return {
#         'phase1_test': mean_p1_test_l2,
#         'phase2_test': mean_p2_test_l2,
#         'test_improvement': test_l2_improvement,
#         'phase1_train': mean_p1_training_loss,
#         'phase2_train': mean_p2_training_loss,
#         'train_improvement': training_loss_improvement,
#         'success_rates': success_rates
#     }

# def get_robust_norm(data, improvement=False, success_rate=False):
#     """Create a robust normalization for the data."""
#     valid_data = data[~np.isnan(data)]
    
#     if len(valid_data) == 0:
#         return Normalize(vmin=0, vmax=1)
    
#     if success_rate:
#         return Normalize(vmin=0, vmax=100)
    
#     if not improvement:
#         vmin = max(0, np.nanpercentile(valid_data, 5))
#         vmax = np.nanpercentile(valid_data, 95)
#         if vmax <= vmin:
#             vmax = vmin * 1.1 + 0.01
#         return Normalize(vmin=vmin, vmax=vmax)
    
#     v_abs_max = max(abs(np.nanpercentile(valid_data, 5)), 
#                     abs(np.nanpercentile(valid_data, 95)))
#     vmin = -v_abs_max
#     vmax = v_abs_max
#     if np.all(valid_data >= 0):
#         vmin = 0
#     elif np.all(valid_data <= 0):
#         vmax = 0
#     return TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

# def get_robust_norm(data, improvement=False, success_rate=False):
#     """Create a robust normalization for the data."""
#     valid_data = data[~np.isnan(data)]
    
#     if len(valid_data) == 0:
#         return Normalize(vmin=0, vmax=1)
    
#     if success_rate:
#         return Normalize(vmin=0, vmax=100)
    
#     if not improvement:
#         vmin = max(0, np.nanpercentile(valid_data, 5))
#         vmax = np.nanpercentile(valid_data, 95)
#         if vmax <= vmin:
#             vmax = vmin * 1.1 + 0.01
#         return Normalize(vmin=vmin, vmax=vmax)
    
#     # For improvement data, handle large negative values better
#     v_abs_max = max(abs(np.nanpercentile(valid_data, 5)), 
#                     abs(np.nanpercentile(valid_data, 95)))
#     vmin = -v_abs_max
#     vmax = v_abs_max
    
#     # Handle cases where all data is positive or negative
#     if np.all(valid_data >= 0):
#         vmin = 0
#         vcenter = vmax / 2  # Center at halfway point
#     elif np.all(valid_data <= 0):
#         vmax = 0.001  # Small positive value instead of 0
#         vcenter = vmin / 2  # Center at halfway point
#     else:
#         vcenter = 0  # Default center at 0
    
#     # Ensure vmin < vcenter < vmax
#     if not (vmin < vcenter < vmax):
#         # Fall back to simple normalization if we can't satisfy the requirement
#         print(f"Warning: TwoSlopeNorm requirements not met (vmin={vmin}, vcenter={vcenter}, vmax={vmax})")
#         print("Falling back to standard normalization")
#         return Normalize(vmin=vmin, vmax=max(vmax, 0.001))
        
#     return TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

def get_robust_norm(data, improvement=False, success_rate=False):
    """Create a robust normalization for the data, with special handling for extreme improvement values."""
    valid_data = data[~np.isnan(data)]
    
    if len(valid_data) == 0:
        return Normalize(vmin=0, vmax=1)
    
    if success_rate:
        return Normalize(vmin=0, vmax=100)
    
    if not improvement:
        vmin = max(0, np.nanpercentile(valid_data, 5))
        vmax = np.nanpercentile(valid_data, 95)
        if vmax <= vmin:
            vmax = vmin * 1.1 + 0.01
        return Normalize(vmin=vmin, vmax=vmax)
    
    # For improvement data, identify if we have extreme outliers
    # Check if we have extreme values (beyond +/- 500%)
    has_extremes = np.any(valid_data > 500) or np.any(valid_data < -500)
    
    if has_extremes:
        print(f"Found extreme improvement values: min={np.min(valid_data):.1f}%, max={np.max(valid_data):.1f}%")
        # Hard clip to a reasonable range for visualization purposes
        clip_min = -200 if np.any(valid_data < 0) else 0
        clip_max = 200
        
        # Create a norm that focuses on the clipped range but indicates clipping
        return Normalize(vmin=clip_min, vmax=clip_max)
    else:
        # For data within reasonable range, use percentile-based scaling
        vmin = np.nanpercentile(valid_data, 10)
        vmax = np.nanpercentile(valid_data, 90)
        
        # Ensure symmetry around zero if we have both positive and negative values
        if vmin < 0 and vmax > 0:
            v_abs_max = max(abs(vmin), abs(vmax))
            vmin = -v_abs_max
            vmax = v_abs_max
            vcenter = 0
        # Handle cases where all data is positive
        elif vmin >= 0:
            vcenter = vmin + (vmax - vmin) / 2
        # Handle cases where all data is negative
        else:
            vmax = max(0.001, vmax)  # Ensure vmax is positive
            vcenter = vmin + (vmax - vmin) / 2
        
        # Add some padding to the range to prevent values from being at the extreme edges
        padding = 0.1 * (vmax - vmin)
        vmin -= padding
        vmax += padding
        
        # Ensure vmin < vcenter < vmax
        if not (vmin < vcenter < vmax):
            print(f"Warning: TwoSlopeNorm requirements not met (vmin={vmin}, vcenter={vcenter}, vmax={vmax})")
            return Normalize(vmin=vmin, vmax=max(vmax, 0.001))
            
        return TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)

def plot_heatmap(data, title, filename, cmap, improvement=False,
                 success_rate=False, fmt="%.2f", colorbar_label=""):
    if np.count_nonzero(~np.isnan(data)) == 0:
        print(f"Skipping {title}: no valid data.")
        return

    norm = get_robust_norm(data, improvement=improvement, success_rate=success_rate)
    masked = np.ma.masked_invalid(data.T)

    fig, ax = plt.subplots(figsize=default_figsize)
    ax.set_facecolor("#f0f0f0")

    im = ax.imshow(
        masked,
        aspect="auto",
        cmap=cmap,
        origin="lower",
        norm=norm,
        interpolation="nearest"
    )

    ax.set_xticks(np.arange(len(betas)))
    ax.set_xticklabels(betas)
    ax.set_yticks(np.arange(len(n_colloc)))
    ax.set_yticklabels(n_colloc)
    ax.set_xlim(-0.5, len(betas) - 0.5)
    ax.set_ylim(-0.5, len(n_colloc) - 0.5)

    ax.set_xlabel(r"$\beta$ (Convection Coefficient)")
    ax.set_ylabel("Collocation Points")
    ax.set_title(title, fontsize=label_fontsize)

    cbar = fig.colorbar(im)
    cbar.ax.tick_params(labelsize=ticks_fontsize)
    cbar.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter(fmt))
    if colorbar_label:
        cbar.set_label(colorbar_label, fontsize=label_fontsize)

    fig.tight_layout()
    output_path = os.path.join(result_dir, filename)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {title} to {output_path}")

def create_comparison_plots(pde):
    """Create comparison plots including success rate of Phase 2 runs."""
    global n_colloc, betas, seeds
    phase1_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    phase1_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    phase2_test_l2 = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    phase2_training_loss = np.full((len(betas), len(n_colloc), len(seeds)), np.nan)
    success_rates = np.full((len(betas), len(n_colloc)), np.nan)
    phase2_value_cache = {}

    for i, beta in enumerate(betas):
        for j, nc_val in enumerate(n_colloc):
            key = (beta, nc_val)
            phase2_value_cache[key] = {"test": [], "train": []}
            total_success_count = 0
            total_runs = 0

            for k, seed in enumerate(seeds):
                results = get_two_stage_results(pde, beta, seed, nc_val)

                phase1_test_l2[i, j, k] = results['phase1']['test_l2']
                phase1_training_loss[i, j, k] = results['phase1']['training_loss']

                valid_test_l2 = [v for v in results['phase2']['test_l2'] if v is not None]
                valid_train_loss = [v for v in results['phase2']['training_loss'] if v is not None]

                if valid_test_l2:
                    phase2_test_l2[i, j, k] = np.mean(valid_test_l2)
                    phase2_value_cache[key]['test'].extend(valid_test_l2)

                if valid_train_loss:
                    phase2_training_loss[i, j, k] = np.mean(valid_train_loss)
                    phase2_value_cache[key]['train'].extend(valid_train_loss)

                total_success_count += results['phase2']['success_count']
                total_runs += results['phase2']['total_count']

            if total_runs > 0:
                success_rates[i, j] = 100 * total_success_count / total_runs

    mean_p1_test_l2 = np.nanmean(phase1_test_l2, axis=2)
    mean_p2_test_l2 = np.nanmean(phase2_test_l2, axis=2)
    mean_p1_training_loss = np.nanmean(phase1_training_loss, axis=2)
    mean_p2_training_loss = np.nanmean(phase2_training_loss, axis=2)

    test_l2_improvement = np.full_like(mean_p1_test_l2, np.nan)
    training_loss_improvement = np.full_like(mean_p1_training_loss, np.nan)

    for i, beta in enumerate(betas):
        for j, nc_val in enumerate(n_colloc):
            key = (beta, nc_val)

            test_improvement_value = calculate_improvement(
                mean_p1_test_l2[i, j],
                phase2_value_cache[key]['test']
            )
            if test_improvement_value is not None:
                test_l2_improvement[i, j] = test_improvement_value

            train_improvement_value = calculate_improvement(
                mean_p1_training_loss[i, j],
                phase2_value_cache[key]['train']
            )
            if train_improvement_value is not None:
                training_loss_improvement[i, j] = train_improvement_value

    print(f"PDE: {pde}")
    valid_configs = np.count_nonzero(~np.isnan(test_l2_improvement))
    print(f"Found both Phase 1 and 2 data for {valid_configs}/{mean_p1_test_l2.size} configurations")
    valid_success_entries = np.count_nonzero(~np.isnan(success_rates))
    if valid_success_entries:
        avg_success_rate = np.nanmean(success_rates)
        print(f"Average Phase 2 success rate: {avg_success_rate:.2f}%")
    else:
        print("Average Phase 2 success rate: N/A")
    if valid_configs > 0:
        avg_test_improvement = np.nanmean(test_l2_improvement)
        avg_training_loss_improvement = np.nanmean(training_loss_improvement)
        print(f"Average test L2 improvement: {avg_test_improvement:.2f}%")
        print(f"Average training loss improvement: {avg_training_loss_improvement:.2f}%")

    metric_plots = [
        {
            "data": mean_p1_test_l2,
            "filename": f"{pde}_phase1_test.pdf",
            "cmap": "viridis_r",
            "fmt": "%.4f",
            "colorbar_label": "L2 Error"
        },
        {
            "data": mean_p2_test_l2,
            "filename": f"{pde}_phase2_test.pdf",
            "cmap": "viridis_r",
            "fmt": "%.4f",
            "colorbar_label": "L2 Error"
        },
        {
            "data": test_l2_improvement,
            "filename": f"{pde}_test_improvement.pdf",
            "cmap": "RdBu_r",
            "fmt": "%.1f",
            "colorbar_label": "Improvement (%)",
            "improvement": True
        },
        {
            "data": mean_p1_training_loss,
            "filename": f"{pde}_phase1_training.pdf",
            "cmap": "viridis_r",
            "fmt": "%.2e",
            "colorbar_label": "Loss"
        },
        {
            "data": mean_p2_training_loss,
            "filename": f"{pde}_phase2_training.pdf",
            "cmap": "viridis_r",
            "fmt": "%.2e",
            "colorbar_label": "Loss"
        },
        {
            "data": training_loss_improvement,
            "filename": f"{pde}_training_improvement.pdf",
            "cmap": "RdBu_r",
            "fmt": "%.1f",
            "colorbar_label": "Improvement (%)",
            "improvement": True
        },
    ]

    if show_success_rate:
        metric_plots.append({
            "data": success_rates,
            "filename": f"{pde}_success_rate.pdf",
            "cmap": "viridis",
            "fmt": "%.1f",
            "colorbar_label": "Success Rate (%)",
            "success_rate": True
        })

    for spec in metric_plots:
        plot_heatmap(
            data=spec["data"],
            title="",  # Empty title
            filename=spec["filename"],
            cmap=spec["cmap"],
            improvement=spec.get("improvement", False),
            success_rate=spec.get("success_rate", False),
            fmt=spec["fmt"],
            colorbar_label=spec["colorbar_label"]
        )

    return {
        'phase1_test': mean_p1_test_l2,
        'phase2_test': mean_p2_test_l2,
        'test_improvement': test_l2_improvement,
        'phase1_train': mean_p1_training_loss,
        'phase2_train': mean_p2_training_loss,
        'train_improvement': training_loss_improvement,
        'success_rates': success_rates
    }

def create_multi_panel_plot(pde, phase1_test, phase2_test, test_improvement,
                           phase1_train, phase2_train, train_improvement,
                           success_rates, has_both_phases, show_success_rate=True):
    """Create a 7-panel plot including Phase 2 success rates."""
    # Adjust figure size and layout based on whether success rate is shown
    if show_success_rate:
        fig, axs = plt.subplots(3, 3, figsize=(20, 20))
        axs = axs.ravel()
    else:
        fig, axs = plt.subplots(2, 3, figsize=(20, 13))
        axs = axs.ravel()
    
    panels = [
        # Row 1: Test Error
        {'data': phase1_test, 'title': 'Phase 1 (Adam+LBFGS)\nTest L2 Error', 
         'ax': axs[0], 'improvement': False, 'success_rate': False},
        {'data': phase2_test, 'title': 'Phase 2 (NNCG)\nTest L2 Error',
         'ax': axs[1], 'improvement': False, 'success_rate': False},
        {'data': test_improvement, 'title': 'Test L2 Error\nImprovement (%)',
         'ax': axs[2], 'improvement': True, 'success_rate': False},
        
        # Row 2: Training Loss
        {'data': phase1_train, 'title': 'Phase 1 (Adam+LBFGS)\nTraining Loss',
         'ax': axs[3], 'improvement': False, 'success_rate': False},
        {'data': phase2_train, 'title': 'Phase 2 (NNCG)\nTraining Loss',
         'ax': axs[4], 'improvement': False, 'success_rate': False},
        {'data': train_improvement, 'title': 'Training Loss\nImprovement (%)',
         'ax': axs[5], 'improvement': True, 'success_rate': False},
    ]
    
    # Add success rate panel only if requested
    if show_success_rate:
        panels.append({
            'data': success_rates, 'title': 'Phase 2\nSuccess Rate (%)',
            'ax': axs[6], 'improvement': False, 'success_rate': True
        })
    
    # Plot each panel
    for panel in panels:
        data = panel['data']
        ax = panel['ax']
        title = panel['title']
        is_improvement = panel['improvement']
        is_success_rate = panel['success_rate']
        
        if np.count_nonzero(~np.isnan(data)) == 0:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center')
            continue
            
        norm = get_robust_norm(data, improvement=is_improvement, success_rate=is_success_rate)
        cmap = 'coolwarm_r' if is_improvement else 'viridis_r'
        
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
                    if is_improvement:
                        text = f"{value:+.1f}%" if abs(value) < 1000 else f"{value:+.1e}%"
                    elif is_success_rate:
                        text = f"{value:.1f}%"
                    else:
                        if "Training Loss" in panel['title']:
                            text = f"{value:.2e}"
                        else:
                            text = f"{value:.4f}"
                    
                    if has_both_phases[i, j] and is_improvement:
                        text = text + "*"
                    
                    norm_value = np.clip((value - norm.vmin) / (norm.vmax - norm.vmin), 0, 1)
                    cell_color = "white" if (is_improvement and 0.3 < norm_value < 0.7) or (not is_improvement and norm_value > 0.5) else "black"
                    
                    ax.text(i + 0.5, j + 0.5, text, 
                            ha="center", va="center", fontsize=9,
                            color=cell_color)
        
        ax.set_aspect('equal')
        ax.set_xlabel('β (Convection Coefficient)', fontsize=12)
        ax.set_ylabel('Number of Collocation Points', fontsize=12)
        ax.set_title(title, fontsize=14)
        
        ax.set_xticks(np.arange(0.5, len(betas), 1))
        ax.set_yticks(np.arange(0.5, len(n_colloc), 1))
        ax.set_xticklabels(betas)
        ax.set_yticklabels(n_colloc)
        
        cb_label = "Success Rate (%)" if is_success_rate else ("Improvement (%)" if is_improvement else "Error")
        cbar = fig.colorbar(pcm, ax=ax, label=cb_label)
    
    # Remove empty subplots
    if show_success_rate:
        for ax in axs[7:]:
            ax.remove()
    
    fig.text(0.5, 0.01, "* = Configuration with both Phase 1 and Phase 2 data available", 
             ha='center', fontsize=12, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.suptitle(f'First-Order vs. Second-Order Optimizer Comparison\n{pde.capitalize()} PDE', fontsize=16)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(f'{result_dir}/{pde}_phase_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    for pde in pdes:
        print(f"\nProcessing PDE: {pde}")
        create_comparison_plots(pde)
    
    print(f"\nPlotting complete. Results saved to {result_dir}")

if __name__ == "__main__":
    main()