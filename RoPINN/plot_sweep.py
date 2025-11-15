import numpy as np
import matplotlib.pyplot as plt
import re
import os

# Define parameters
n_collocs = [2, 16, 128, 1024, 8192, 16384]
betas = [2, 5, 7, 15, 30, 70]
model = "PINN"
log_dir = "/scratch/kenzhong/ropinn_runs"
results_dir = "./results"

# Initialize arrays for L1 and L2 errors
l1_errors = np.full((len(n_collocs), len(betas)), np.nan)  # Swapped dimensions
l2_errors = np.full((len(n_collocs), len(betas)), np.nan)  # Swapped dimensions
losses = np.full((len(n_collocs), len(betas)), np.nan)     # Swapped dimensions

# Parse logs - note the swapped indices i and j
for j, beta in enumerate(betas):
    for i, n_colloc in enumerate(n_collocs):
        log_file = f"{log_dir}/conv_{model}_b{beta}_n{n_colloc}.out"
        if os.path.exists(log_file):
            with open(log_file, "r") as f:
                content = f.read()
                
                # Extract relative L1 error
                l1_matches = re.findall(r"relative L1 error: ([\d.]+)", content)
                if l1_matches:
                    l1_errors[i, j] = float(l1_matches[-1])
                
                # Extract relative L2 error
                l2_matches = re.findall(r"relative L2 error: ([\d.]+)", content)
                if l2_matches:
                    l2_errors[i, j] = float(l2_matches[-1])
                
                # Extract training loss
                loss_matches = re.findall(r"Train Loss: ([\d.]+)", content)
                if loss_matches:
                    losses[i, j] = float(loss_matches[-1])

# Print shapes and data
print(f"beta_values shape: {np.array(betas).shape}")
print(f"n_collocs shape: {np.array(n_collocs).shape}")
print(f"l1_errors shape: {l1_errors.shape}")
print(f"l2_errors shape: {l2_errors.shape}")
print(f"losses shape: {losses.shape}")

# Create visualization
plt.figure(figsize=(20, 6))

# Training Loss plot
plt.subplot(131)
im1 = plt.imshow(losses,
                aspect='auto',
                origin='lower',
                extent=[min(betas), max(betas), min(n_collocs), max(n_collocs)],  # Swapped axes
                cmap='viridis_r',
                norm=plt.Normalize(vmin=0, vmax=np.nanpercentile(losses, 95)))
cbar = plt.colorbar(im1, label='Final Training Loss')
# plt.yscale('log')  # Now y-scale is log
plt.xlabel('β (Convection Coefficient)')  # Swapped labels
plt.ylabel('Number of Collocation Points')  # Swapped labels
plt.title('Training Loss')

# L1 Error plot
plt.subplot(132)
im2 = plt.imshow(l1_errors,
                aspect='auto',
                origin='lower', 
                extent=[min(betas), max(betas), min(n_collocs), max(n_collocs)],  # Swapped axes
                cmap='viridis_r',
                norm=plt.Normalize(vmin=0, vmax=np.nanpercentile(l1_errors, 95)))
cbar = plt.colorbar(im2, label='Relative L1 Error')
# plt.yscale('log')  # Now y-scale is log
plt.xlabel('β (Convection Coefficient)')  # Swapped labels
plt.ylabel('Number of Collocation Points')  # Swapped labels
plt.title('L1 Error')

# L2 Error plot
plt.subplot(133)
im3 = plt.imshow(l2_errors,
                aspect='auto',
                origin='lower',
                extent=[min(betas), max(betas), min(n_collocs), max(n_collocs)],  # Swapped axes
                cmap='viridis_r', 
                norm=plt.Normalize(vmin=0, vmax=np.nanpercentile(l2_errors, 95)))
cbar = plt.colorbar(im3, label='Relative L2 Error')
# plt.yscale('log')  # Now y-scale is log
plt.xlabel('β (Convection Coefficient)')  # Swapped labels
plt.ylabel('Number of Collocation Points')  # Swapped labels
plt.title('L2 Error')

plt.tight_layout()
plt.savefig(f'./results/{model}_beta_collocation_study.png', dpi=300, bbox_inches='tight')
plt.savefig(f'./results/{model}_beta_collocation_study.pdf', bbox_inches='tight')
plt.close()

# Also output the raw data as CSV for further analysis
np.savetxt(f'./results/{model}_l1_errors.csv', l1_errors, delimiter=',')
np.savetxt(f'./results/{model}_l2_errors.csv', l2_errors, delimiter=',')
np.savetxt(f'./results/{model}_losses.csv', losses, delimiter=',')