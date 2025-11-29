import wandb
import argparse
import sys
import traceback
import torch
import os
import numpy as np
import math

from src.train_utils import get_pde, get_data, predict
from src.models import PINN

class CKA(object):
    def __init__(self):
        pass

    def centering(self, K):
        """Centering the kernel matrix K."""
        n = K.shape[0]
        unit = torch.ones([n, n])
        I = torch.eye(n)
        H = I - unit / n
        H = H.cuda()
        return H @ K @ H

    def rbf(self, X, sigma=None):
        """Compute the RBF kernel matrix."""
        GX = torch.dot(X, X.T)
        KX = torch.diag(GX) - GX + (torch.diag(GX) - GX).T
        if sigma is None:
            mdist = torch.median(KX[KX != 0])
            sigma = math.sqrt(mdist)
        KX *= -0.5 / (sigma * sigma)
        KX = torch.exp(KX)
        return KX

    def kernel_HSIC(self, X, Y, sigma):
        """Compute the kernelized Hilbert-Schmidt Independence Criterion (HSIC)."""
        return torch.sum(
            self.centering(self.rbf(X, sigma)) * self.centering(self.rbf(Y, sigma))
        )

    def linear_HSIC(self, X, Y):
        """Compute the linear HSIC."""
        L_X = X @ X.T
        L_Y = Y @ Y.T
        return torch.sum(self.centering(L_X) * self.centering(L_Y))

    def linear_CKA(self, X, Y):
        """Compute the linear CKA."""
        hsic = self.linear_HSIC(X, Y)
        var1 = torch.sqrt(self.linear_HSIC(X, X))
        var2 = torch.sqrt(self.linear_HSIC(Y, Y))
        return hsic / (var1 * var2)

    def kernel_CKA(self, X, Y, sigma=None):
        """Compute the kernel CKA."""
        hsic = self.kernel_HSIC(X, Y, sigma)
        var1 = torch.sqrt(self.kernel_HSIC(X, X, sigma))
        var2 = torch.sqrt(self.kernel_HSIC(Y, Y, sigma))
        return hsic / (var1 * var2)

# def compute_cka_matrix(model_list, x, t, device):
#     """Compute the CKA matrix for a list of models."""
#     linear_cka_matrix = np.zeros((len(model_list), len(model_list)))
#     for i in range(len(model_list)):
#         for j in range(len(model_list)):
#             if j <= i:
#                 linear_cka_matrix[i, j] = 0
#             else:
#                 model0 = model_list[i]
#                 model1 = model_list[j]
#                 X = torch.vstack(predict(x, t, model0)).cpu().detach().numpy()
#                 Y = torch.vstack(predict(x, t, model1)).cpu().detach().numpy()
#                 X = torch.tensor(X).float().to(device)
#                 Y = torch.tensor(Y).float().to(device)
#                 np_cka = CKA()
#                 cka_res = np_cka.linear_CKA(X, Y)
#                 linear_cka_matrix[i, j] = cka_res
#     return linear_cka_matrix

# def compute_cka_matrix(model_list, x, t, device):
#     linear_cka_matrix = np.zeros((len(model_list), len(model_list)))
#     for i in range(len(model_list)):
#         for j in range(len(model_list)):
#             if j <= i:
#                 linear_cka_matrix[i, j] = 0
#             else:
#                 model0 = model_list[i]
#                 model1 = model_list[j]
                
#                 # Compute predictions for model0
#                 preds0 = torch.vstack(predict(x, t, model0)).cpu().detach().numpy()
#                 # Print stats for model0's predictions
#                 print(f"Model {i} preds: mean={np.mean(preds0)}, std={np.std(preds0)}, min={np.min(preds0)}, max={np.max(preds0)}")
                
#                 # Compute predictions for model1
#                 preds1 = torch.vstack(predict(x, t, model1)).cpu().detach().numpy()
#                 # Print stats for model1's predictions
#                 print(f"Model {j} preds: mean={np.mean(preds1)}, std={np.std(preds1)}, min={np.min(preds1)}, max={np.max(preds1)}")
                
#                 # Proceed with CKA computation
#                 X = torch.tensor(preds0).float().to(device)
#                 Y = torch.tensor(preds1).float().to(device)
#                 np_cka = CKA()
#                 cka_res = np_cka.linear_CKA(X, Y)
#                 linear_cka_matrix[i, j] = cka_res
#     return linear_cka_matrix

def compute_cka_matrix(model_list, x, t, device):
    linear_cka_matrix = np.full((len(model_list), len(model_list)), np.nan)  # Init with NaN for skipped
    valid_models = []
    for i in range(len(model_list)):
        try:
            preds_i = torch.vstack(predict(x, t, model_list[i])).cpu().detach()
            if torch.isnan(preds_i).any() or torch.isinf(preds_i).any():  # Check NaN/Inf
                print(f"Skipping Model {i} due to NaN/Inf predictions")
                continue
            # Convert to NumPy early for stats
            preds_np = preds_i.numpy()
            print(f"Model {i} preds: mean={np.mean(preds_np)}, std={np.std(preds_np)}, min={np.min(preds_np)}, max={np.max(preds_np)}")
            valid_models.append((i, preds_np))  # Store NumPy preds
        except Exception as e:
            print(f"Error predicting for Model {i}: {e}")
            continue
    
    # Compute pairwise CKA for valid models
    for vi in range(len(valid_models)):
        i, preds_i = valid_models[vi]
        X = torch.tensor(preds_i).float().to(device)
        for vj in range(vi + 1, len(valid_models)):
            j, preds_j = valid_models[vj]
            Y = torch.tensor(preds_j).float().to(device)
            np_cka = CKA()
            cka_res = np_cka.linear_CKA(X, Y)
            linear_cka_matrix[i, j] = cka_res
            print(f"CKA between {i} and {j}: {cka_res}")  # Optional logging
    
    return linear_cka_matrix

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pde', type=str, default='convection', help='PDE type')
    parser.add_argument('--pde_params', nargs='+', type=str, default=None, help='PDE coefficients')
    parser.add_argument('--num_layers', type=int, default=4, help='number of layers of the neural net')
    parser.add_argument('--num_neurons', type=int, default=50, help='number of neurons per layer')
    parser.add_argument('--loss', type=str, default='mse', help='type of loss function')
    parser.add_argument('--num_x', type=int, default=257, help='number of spatial sample points (power of 2 + 1)')
    parser.add_argument('--num_t', type=int, default=101, help='number of temporal sample points')
    parser.add_argument('--num_res', type=int, default=10000, help='number of sampled residual points')
    parser.add_argument('--wandb_project', type=str, default='pinns', help='W&B project name')
    parser.add_argument('--device', type=str, default=0, help='GPU to use')
    parser.add_argument('--save_path', type=str, help='path to save the results of experiments')
    parser.add_argument('--model_folder', type=str, default='/scratch/kenzhong/nncg_runs/models', help='Folder to load models from')
    parser.add_argument('--n_colloc', type=int, default=10000, help='total number of collocation points for model filename filtering')

    args = parser.parse_args()

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'

    print("Collocation points: ", args.num_res)
    print("PDE coefficient: ", args.pde_params[1])

    model_list = []
    model_folder = args.model_folder  # Use provided folder
    for filename in os.listdir(model_folder):
        if filename.endswith(".pt") and f"b{args.pde_params[1]}" in filename and f"nc{args.n_colloc}" in filename:
            path = os.path.join(model_folder, filename)
            model = PINN(in_dim=2, hidden_dim=args.num_neurons, out_dim=1, num_layer=args.num_layers).to(device)
            model.load_state_dict(torch.load(path))
            model.eval()
            model_list.append(model)

    if not model_list:
        print(f"No models found in {model_folder} matching beta={args.pde_params[1]} and n_colloc={args.n_colloc}")
        return

    x_range, t_range, loss_func, pde_coefs = get_pde(args.pde, args.pde_params, args.loss)
    n_x_test = int((args.num_x - 1) / 2) + 1
    n_t_test = args.num_t
    x, t, data_params = get_data(x_range, t_range, n_x_test, n_t_test, random=False, device=device)

    metrics = {}
    linear_cka_matrix = compute_cka_matrix(model_list, x, t, device)
    metrics['linear_cka_matrix'] = linear_cka_matrix
    print("The CKA matrix is:")
    print(linear_cka_matrix)

    folder = os.path.join(args.save_path, "system_convection", f"N_f_{args.num_res}", f"beta_{float(args.pde_params[1])}")
    if not os.path.exists(folder):
        os.makedirs(folder)
    np.save(os.path.join(folder, 'cka_metric.npy'), metrics['linear_cka_matrix'])
    print(f"CKA metrics saved to {folder}")

if __name__ == "__main__":
    main()