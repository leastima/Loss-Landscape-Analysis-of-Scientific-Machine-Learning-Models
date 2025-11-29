import wandb
import argparse
import sys
import traceback
import torch
import os
import numpy as np
import math
import copy

from src.train_utils import get_pde, get_data, predict, get_ref_solutions, l2_relative_error
from src.models import PINN
from collections import OrderedDict

def compute_mode_connectivity(model_list, loss_func, x_range, t_range, num_x, num_t, num_res, device, pde, pde_params, pde_coefs):
    lmc_matrix = {}
    for i in range(len(model_list)):
        lmc_matrix[i] = {}
        for j in range(len(model_list)):
            lmc_matrix[i][j] = {}

            model1 = model_list[i].state_dict()
            model2 = model_list[j].state_dict()
            new_state_dict = OrderedDict()

            error_list = []
            loss_list = []
            for alpha in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
                for key in model1.keys():
                    if key in model2:
                        new_state_dict[key] = alpha * model1[key] + (1 - alpha) * model2[key]
                    else:
                        raise ValueError(f"Key '{key}' not found in model2")
                
                model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(device)
                model.load_state_dict(new_state_dict)
                model.eval()

                n_x_test = int((num_x - 1) / 2) + 1
                n_t_test = num_t
                x_test, t_test, data_params_test = get_data(x_range, t_range, n_x_test, 
                                                        n_t_test, random=False, device=device)

                with torch.no_grad():
                    predictions = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
                targets = get_ref_solutions(pde, pde_coefs, x_test, t_test, data_params_test)
                test_l2re = l2_relative_error(predictions, targets)
                error_list.append(test_l2re)

                x, t, data_params = get_data(x_range, t_range, num_x, num_t, random=True, num_res_samples=num_res, device=device)
                with torch.no_grad():
                    outputs = predict(x, t, model)
                loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
                loss = loss_res + loss_bc + loss_ic
                loss_list.append(loss.item())

            lmc_matrix[i][j]['loss'] = loss_list
            lmc_matrix[i][j]['error'] = error_list

    mc = np.zeros((len(model_list), len(model_list)))

    for i in range(len(model_list)):
        for j in range(len(model_list)):
            if j <= i:
                mc[i][j] = 0
            
            else:
                loss_list = lmc_matrix[i][j]['loss']  
                L_theta = loss_list[-1]
                L_theta_prime = loss_list[0]
                mid_losses = np.array(loss_list)
                midpoint = 0.5 * (L_theta + L_theta_prime)
                deviations = np.abs(midpoint - mid_losses)
                t_star_idx = np.argmax(deviations)
                L_gamma_t_star = mid_losses[t_star_idx]
                mc_val = midpoint - L_gamma_t_star
                mc[i][j] = mc_val

    return mc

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

    model_list = []
    model_folder = args.model_folder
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

    mc = compute_mode_connectivity(model_list, loss_func, x_range, t_range, args.num_x, args.num_t, args.num_res, device, args.pde, args.pde_params, pde_coefs)
    print("The mode connectivity matrix is:")
    print(mc)

    folder = os.path.join(args.save_path, "system_convection", f"N_f_{args.num_res}", f"beta_{float(args.pde_params[1])}")
    if not os.path.exists(folder):
        os.makedirs(folder)
    np.save(os.path.join(folder, 'mode_connectivity.npy'), mc)
    print(f"Mode connectivity metrics saved to {folder}")

if __name__ == "__main__":
    main()