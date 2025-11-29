# external libraries and packages
import wandb
import argparse
import sys
import traceback
import torch
import os
import numpy as np

from src.train_utils import set_random_seed, train, get_pde, get_data, predict, get_ref_solutions
from src.models import PINN, UnifiedPINN
from cka import compute_cka_matrix
from mode_connectivity import compute_mode_connectivity

def main():
    # Parse arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=1234, help='initial seed')
    parser.add_argument('--pde', type=str, default='convection', help='PDE type')
    parser.add_argument('--pde_params', nargs='+', type=str, default=None, help='PDE coefficients')
    parser.add_argument('--opt', type=str, default='lbfgs', help='optimizer to use')
    parser.add_argument('--opt_params', nargs='+', type=str, default=None, 
                        help='optimizer parameters; for --opt multiadam, use --opt_params loss_group_idx 1 2 ... to specify loss group indices')
    parser.add_argument('--num_layers', type=int, default=4, help='number of layers of the neural net')
    parser.add_argument('--num_neurons', type=int, default=50, help='number of neurons per layer')
    parser.add_argument('--loss', type=str, default='mse', help='type of loss function')
    parser.add_argument('--num_x', type=int, default=257, help='number of spatial sample points (power of 2 + 1)')
    parser.add_argument('--num_t', type=int, default=101, help='number of temporal sample points')
    parser.add_argument('--num_res', type=int, default=10000, help='number of sampled residual points')
    parser.add_argument('--epochs', type=int, default=1000, help='number of epochs to run')
    parser.add_argument('--wandb_project', type=str, default='pinns', help='W&B project name')
    parser.add_argument('--device', type=str, default=0, help='GPU to use')
    parser.add_argument('--save_model', type=str, default=None, help='Path to save model')
    parser.add_argument('--load_model', type=str, default=None, help='Path to load model')
    parser.add_argument('--evaluate_metrics', action='store_true', help='Evaluate CKA and mode connectivity metrics after training')
    parser.add_argument('--model_folder', type=str, default=None, help='Folder to load models from for metrics (if evaluate_metrics)')
    # Add new arguments for unified features
    parser.add_argument('--model_type', type=str, default='basic', choices=['basic', 'unified'], 
                       help='Model type: basic (original PINN) or unified (enhanced)')
    parser.add_argument('--activation', type=str, default='tanh', choices=['tanh', 'relu', 'sigmoid'],
                       help='Activation function for unified model')

    args = parser.parse_args()
    initial_seed = args.seed
    set_random_seed(initial_seed)

    experiment_args = {
        "initial_seed": args.seed,
        "pde": args.pde,
        "pde_params": args.pde_params,
        "opt": args.opt,
        "opt_params": args.opt_params,
        "num_layers": args.num_layers,
        "num_neurons": args.num_neurons,
        "loss": args.loss,
        "num_x": args.num_x,
        "num_t": args.num_t,
        "num_res": args.num_res,
        "epochs": args.epochs,
        "wandb_project": args.wandb_project,
        "device": f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    }

    # Print arguments (keep your original prints)

    with wandb.init(project=experiment_args["wandb_project"], config=experiment_args):
        # Choose model based on type
        if args.model_type == 'unified':
            model = UnifiedPINN(
                in_dim=2, 
                hidden_dim=experiment_args["num_neurons"], 
                out_dim=1,
                num_layer=experiment_args["num_layers"],
                activation=args.activation
            ).to(experiment_args["device"])
        else:
            # Use original PINN for backward compatibility
            model = PINN(
                in_dim=2, 
                hidden_dim=experiment_args["num_neurons"], 
                out_dim=1,
                num_layer=experiment_args["num_layers"]
            ).to(experiment_args["device"])
                     
        if args.load_model:
            print(f"Loading pretrained model from {args.load_model}")
            model.load_state_dict(torch.load(args.load_model))
            print("Model loaded successfully")
                     
        try:
            train(model,
                  proj_name=experiment_args["wandb_project"],
                  pde_name=experiment_args["pde"],
                  pde_params=experiment_args["pde_params"],
                  loss_name=experiment_args["loss"],
                  opt_name=experiment_args["opt"],
                  opt_params_list=experiment_args["opt_params"],
                  n_x=experiment_args["num_x"],
                  n_t=experiment_args["num_t"],
                  n_res=experiment_args["num_res"],
                  num_epochs=experiment_args["epochs"],
                  device=experiment_args["device"],
                  save_model_path=args.save_model)  # Pass for interim saves
            
            if args.save_model:
                print(f"Saving final model to {args.save_model}")
                os.makedirs(os.path.dirname(args.save_model), exist_ok=True)
                torch.save(model.state_dict(), args.save_model)
                print("Final model saved successfully")
                  
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            raise e

        # Evaluate metrics if specified
        if args.evaluate_metrics:
            # Load models from folder (use args.model_folder or default to your model_dir)
            model_folder = args.model_folder or '/scratch/kenzhong/nncg_runs/models'  # Adjust if needed
            model_list = []
            for filename in os.listdir(model_folder):
                if filename.endswith(".pt"):
                    path = os.path.join(model_folder, filename)
                    model = PINN(in_dim=2, hidden_dim=experiment_args["num_neurons"], out_dim=1, num_layer=experiment_args["num_layers"]).to(experiment_args["device"])
                    model.load_state_dict(torch.load(path))
                    model.eval()
                    model_list.append(model)

            x_range, t_range, loss_func, pde_coefs = get_pde(experiment_args["pde"], experiment_args["pde_params"], experiment_args["loss"])
            n_x_test = int((experiment_args["num_x"] - 1) / 2) + 1
            n_t_test = experiment_args["num_t"]
            x, t, data_params = get_data(x_range, t_range, n_x_test, n_t_test, random=False, device=experiment_args["device"])

            # CKA
            linear_cka_matrix = compute_cka_matrix(model_list, x, t, experiment_args["device"])
            print("The CKA matrix is:")
            print(linear_cka_matrix)

            # Mode Connectivity
            mc = compute_mode_connectivity(model_list, loss_func, x_range, t_range, experiment_args["num_x"], experiment_args["num_t"], experiment_args["num_res"], experiment_args["device"], experiment_args["pde"], experiment_args["pde_params"], pde_coefs)
            print("The mode connectivity matrix is:")
            print(mc)

            # Save metrics (use your output_dir)
            folder = '/scratch/kenzhong/nncg_runs/two_stage/system_convection/N_f_{experiment_args["num_res"]}/beta_{experiment_args["pde_params"][1]}'  # Adjust for PDE
            if not os.path.exists(folder):
                os.makedirs(folder)
            np.save(os.path.join(folder, 'cka_metric.npy'), linear_cka_matrix)
            np.save(os.path.join(folder, 'mode_connectivity.npy'), mc)
            print(f"Metrics saved to {folder}")

if __name__ == "__main__":
    main()