import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, LBFGS
from .opts.adam_lbfgs import Adam_LBFGS
from .opts.adam_lbfgs_nncg import Adam_LBFGS_NNCG
from .opts.adam_lbfgs_gd import Adam_LBFGS_GD
import random
import re
import wandb
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pyhessian import *
from src.hessian_analysis import (
    compute_all_components, compute_cross_overlap_matrix,
    compute_grad_hessian_all, subspace_overlap, save_component_eigenvectors,
    compute_ftop_all, eigenvalue_stats,
    LOSS_COMP_NAMES,
)

LOG_FREQ = 20  # Default; overridable via train(..., log_freq=N). Set log_freq > num_epochs to disable mid-training Hessian.

"""
Helper function for obtaining corresponding domain and loss function of the chosen PDE type. 

INPUT: 
- pde_name: string; name of the PDE problem
- pde_params_list: list of strings; coefficients of the PDE
- loss_name: string; name of the loss type
OUTPUT: 
- x_range: list of size 2; lower and upper bounds of spatial variable x
- t_range: list of size 2; lower and upper bounds of temporal variable t
- loss_func: loss function that takes (x,t,pred) and computes the total loss
- pde_coefs: dictionary containing coefficients of the PDE
"""
def get_pde(pde_name, pde_params_list, loss_name, gpinn=False, w_gpinn=1.0): 
    # determine loss type
    loss_options = {
        "l1": {"res": nn.L1Loss(), "bc": nn.L1Loss(), "ic": nn.L1Loss()},
        "mse": {"res": nn.MSELoss(), "bc": nn.MSELoss(), "ic": nn.MSELoss()},
        "huber": {"res": nn.HuberLoss(), "bc": nn.HuberLoss(), "ic": nn.HuberLoss()},
        "hybrid": {"res": nn.HuberLoss(), "bc": nn.MSELoss(), "ic": nn.MSELoss()}
    }
    try: 
        loss_type = loss_options[loss_name]
    except KeyError as ke:
        raise RuntimeError("{} is not a valid loss type.".format(ke))

    # parse PDE parameters
    pde_coefs = parse_params_list(pde_params_list)
    
    # determine pde type
    if pde_name == "convection": 
        if "beta" not in pde_coefs.keys(): 
            raise KeyError("beta is not specified for convection PDE.")

        x_range = [0, 2 * np.pi]
        t_range = [0, 1]

        def loss_func(x, t, pred): 
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            # create_graph=True so that loss_res is differentiable w.r.t. model params
            # (required for optimizer.backward() and overlap Hessian computation)
            u_x = torch.autograd.grad(outputs_res, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]

            residual = u_t + pde_coefs["beta"] * u_x
            loss_res = loss_type["res"](residual, torch.zeros_like(residual))

            if gpinn:
                # gPINN: add gradient of PDE residual w.r.t. x and t
                # create_graph=True so these terms properly contribute to optimizer gradients
                r_x = torch.autograd.grad(residual, x_res, grad_outputs=torch.ones_like(residual), retain_graph=True, create_graph=True)[0]
                r_t = torch.autograd.grad(residual, t_res, grad_outputs=torch.ones_like(residual), retain_graph=True, create_graph=True)[0]
                loss_res = loss_res + w_gpinn * (
                    loss_type["res"](r_x, torch.zeros_like(r_x)) +
                    loss_type["res"](r_t, torch.zeros_like(r_t)))

            loss_bc = loss_type["bc"](outputs_upper - outputs_lower, torch.zeros_like(outputs_upper))
            loss_ic = loss_type["ic"](outputs_left[:,0], torch.sin(x_left[:,0]))

            return loss_res, loss_bc, loss_ic

        def loss_func_list(x, t, pred):
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_x = torch.autograd.grad(outputs_res, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]
            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]

            return u_t + pde_coefs["beta"] * u_x, outputs_upper - outputs_lower, outputs_left[:, 0] - torch.sin(
                x_left[:, 0])

    elif pde_name == "reaction_diffusion":
        if not {"nu", "rho"} <= pde_coefs.keys():
            raise KeyError("nu or rho is not specified for reaction diffusion PDE.")

        x_range = [0, 2 * np.pi]
        t_range = [0, 1]

        def loss_func(x, t, pred): 
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_x = torch.autograd.grad(outputs_res, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                       create_graph=True)[0]
            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]

            loss_res = loss_type["res"](
                u_t - pde_coefs["nu"] * u_xx - pde_coefs["rho"] * outputs_res * (1 - outputs_res),
                torch.zeros_like(u_t))
            loss_bc = loss_type["bc"](outputs_upper - outputs_lower, torch.zeros_like(outputs_upper))
            # loss_ic = loss_type["ic"](outputs_left[:,0], torch.exp(-(1/2) * torch.square((x_left[:,0] - np.pi) / (np.pi / 4))))
            loss_ic = loss_type["ic"](outputs_left[:, 0], torch.exp(-2 * torch.square(x_left[:, 0] - np.pi)))

            # loss = loss_res + loss_bc + loss_ic

            return loss_res, loss_bc, loss_ic

        def loss_func_list(x, t, pred):
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_x = torch.autograd.grad(outputs_res, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                       create_graph=True)[0]
            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]

            return u_t - pde_coefs["nu"] * u_xx - pde_coefs["rho"] * outputs_res * (
                    1 - outputs_res), outputs_upper - outputs_lower, outputs_left[:, 0] - torch.exp(-2 * torch.square(x_left[:, 0] - np.pi))

    elif pde_name == "reaction":
        if "rho" not in pde_coefs.keys():
            raise KeyError("rho is not specified for reaction PDE.")

        x_range = [0, 2 * np.pi]
        t_range = [0, 1]

        def loss_func(x, t, pred):
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]

            loss_res = loss_type["res"](u_t - pde_coefs["rho"] * outputs_res * (1 - outputs_res), torch.zeros_like(u_t))
            loss_bc = loss_type["bc"](outputs_upper - outputs_lower, torch.zeros_like(outputs_upper))
            loss_ic = loss_type["ic"](outputs_left[:, 0],
                                      torch.exp(-(1 / 2) * torch.square((x_left[:, 0] - np.pi) / (np.pi / 4))))

            # loss = loss_res + loss_bc + loss_ic

            return loss_res, loss_bc, loss_ic

        def loss_func_list(x, t, pred):
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True,
                                      create_graph=True)[0]

            return u_t - pde_coefs["rho"] * outputs_res * (1 - outputs_res), \
                   outputs_upper - outputs_lower, \
                   outputs_left[:, 0] - torch.exp(-(1 / 2) * torch.square((x_left[:, 0] - np.pi) / (np.pi / 4)))

    elif pde_name == "wave":
        # Wave equation: u_tt - c^2 * u_xx = 0, x in [0,1], t in [0,1]
        # IC: u(x,0) = sin(pi*x) + 0.5*sin(beta*pi*x),  u_t(x,0) = 0
        # BC: u(0,t) = u(1,t) = 0
        # Exact: sin(pi*x)*cos(c*pi*t) + 0.5*sin(beta*pi*x)*cos(c*beta*pi*t)
        # Sweep c (wave speed); beta controls IC frequency (fixed externally, e.g. 2).
        if "c" not in pde_coefs.keys():
            raise KeyError("c (wave speed) is not specified for wave PDE.")
        if "beta" not in pde_coefs.keys():
            raise KeyError("beta (IC frequency) is not specified for wave PDE.")
        _c2   = float(pde_coefs["c"]) ** 2
        _beta = float(pde_coefs["beta"])

        x_range = [0, 1]
        t_range = [0, 1]

        def loss_func(x, t, pred):
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_x = torch.autograd.grad(outputs_res, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_tt = torch.autograd.grad(u_t, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]

            loss_res = loss_type["res"](u_tt - _c2 * u_xx, torch.zeros_like(u_tt))
            loss_bc  = (loss_type["bc"](outputs_upper, torch.zeros_like(outputs_upper)) +
                        loss_type["bc"](outputs_lower, torch.zeros_like(outputs_lower)))

            ui_t = torch.autograd.grad(outputs_left, t_left, grad_outputs=torch.ones_like(outputs_left), retain_graph=True, create_graph=True)[0]
            ic_target = torch.sin(np.pi * x_left[:, 0]) + 0.5 * torch.sin(_beta * np.pi * x_left[:, 0])
            loss_ic = (loss_type["ic"](outputs_left[:, 0], ic_target) +
                       loss_type["ic"](ui_t, torch.zeros_like(ui_t)))

            return loss_res, loss_bc, loss_ic

        def loss_func_list(x, t, pred):
            x_res, x_left, x_upper, x_lower = x
            t_res, t_left, t_upper, t_lower = t
            outputs_res, outputs_left, outputs_upper, outputs_lower = pred

            u_x = torch.autograd.grad(outputs_res, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_xx = torch.autograd.grad(u_x, x_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_t = torch.autograd.grad(outputs_res, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            u_tt = torch.autograd.grad(u_t, t_res, grad_outputs=torch.ones_like(outputs_res), retain_graph=True, create_graph=True)[0]
            ui_t = torch.autograd.grad(outputs_left, t_left, grad_outputs=torch.ones_like(outputs_left), retain_graph=True, create_graph=True)[0]

            ic_target = outputs_left[:, 0] - (torch.sin(np.pi * x_left[:, 0]) +
                                               0.5 * torch.sin(_beta * np.pi * x_left[:, 0]))
            return (u_tt - _c2 * u_xx,
                    outputs_upper,
                    outputs_lower,
                    ic_target,
                    ui_t)

    else:
        raise RuntimeError("{} is not a valid PDE name.".format(pde_name))

    return x_range, t_range, loss_func, pde_coefs, loss_func_list


"""
Helper function for computing reference solution to the given PDE at given points. 

INPUT: 
- pde_name: string; name of the PDE problem
- pde_coefs: dictionary containing coefficients of the PDE
- x: tuple of (x_res, x_left, x_upper, x_lower)
- t: tuple of (t_res, t_left, t_upper, t_lower)
- data_params: dictionary containing parameters used to generate the data
OUTPUT: 
- sol: 
"""


def get_ref_solutions(pde_name, pde_coefs, x, t, data_params):
    if pde_name == "convection":
        sol = np.vstack([np.sin(x[i].cpu().detach().numpy() - pde_coefs["beta"] * t[i].cpu().detach().numpy()) for i in
                         range(len(x))])

    elif pde_name == "reaction_diffusion":
        # unpack data-generation parameters
        x_range = data_params["x_range"]
        t_range = data_params["t_range"]
        x_num = data_params["x_num"]
        t_num = data_params["t_num"]
        res_idx = data_params["res_idx"]
        # generate grid
        x = np.linspace(x_range[0], x_range[1], x_num - 1, endpoint=False).reshape(-1, 1)  # exclude upper boundary
        t = np.linspace(t_range[0], t_range[1], t_num).reshape(-1, 1)
        x_mesh, t_mesh = np.meshgrid(x, t)
        # compute initial solution
        # u0 = np.exp(-(1/2) * np.square((x - np.pi) / (np.pi / 4))).flatten()
        u0 = np.exp(-2 * np.square((x - np.pi))).flatten()
        u = np.zeros((x_num, t_num))
        u[:-1, 0] = u0

        IKX_pos = 1j * np.arange(0, (x_num - 1) / 2 + 1, 1)
        IKX_neg = 1j * np.arange(-(x_num - 1) / 2 + 1, 0, 1)
        IKX = np.concatenate((IKX_pos, IKX_neg))
        IKX2 = IKX * IKX
        # perform time-marching
        t_step_size = (t_range[1] - t_range[0]) / (t_num - 1)
        u_t = u0.copy()
        for i in range(t_num - 1):
            # reaction component
            factor = u_t * np.exp(pde_coefs['rho'] * t_step_size)
            u_t = factor / (factor + (1 - u_t))
            # diffusion component
            factor = np.exp(pde_coefs['nu'] * IKX2 * t_step_size)
            u_hat = np.fft.fft(u_t) * factor
            u_t = np.real(np.fft.ifft(u_hat))
            u[:-1, i + 1] = u_t

        # add back solution on the upper boundary using the periodic boundary condition
        u[-1, :] = u[0, :]
        # split the solution
        sol_left = u[:, 0].reshape(-1, 1)
        sol_upper = u[-1, :].reshape(-1, 1)
        sol_lower = u[0, :].reshape(-1, 1)
        sol_res = u[1:-1, 1:].T.reshape(-1, 1)[res_idx]

        sol = np.vstack([sol_res, sol_left, sol_upper, sol_lower])

    elif pde_name == "reaction":
        def compute_sol(x, t):
            initial_func_term = np.exp(-(1 / 2) * np.square((x - np.pi) / (np.pi / 4)))
            exp_term = np.exp(pde_coefs['rho'] * t)
            return initial_func_term * exp_term / (initial_func_term * exp_term + 1 - initial_func_term)

        sol = np.vstack([compute_sol(x[i].cpu().detach().numpy(), t[i].cpu().detach().numpy()) for i in range(len(x))])

    elif pde_name == "wave":
        # Exact: sin(pi*x)*cos(c*pi*t) + 0.5*sin(beta*pi*x)*cos(c*beta*pi*t)
        def compute_sol(x, t):
            c    = float(pde_coefs["c"])
            beta = float(pde_coefs["beta"])
            return (np.sin(np.pi * x) * np.cos(c * np.pi * t) +
                    0.5 * np.sin(beta * np.pi * x) * np.cos(c * beta * np.pi * t))

        sol = np.vstack([compute_sol(x[i].cpu().detach().numpy(), t[i].cpu().detach().numpy()) for i in range(len(x))])

    else:
        raise RuntimeError("{} is not a valid PDE name.".format(pde_name))

    return sol


"""
Helper function for setting seed for the random number generator in various packages.

INPUT: 
- seed: integer
"""
def set_random_seed(seed): 
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

"""
Helper function for generating data on a grid. 

INPUT: 
- x_range: list of size 2; lower and upper bounds of spatial variable x
- t_range: list of size 2; lower and upper bounds of temporal variable t
- x_num: positive integer; number of x points
- t_num: positive integer; number of t points
- random: boolean; indication whether to (uniformly) randomly from the grid
- num_res_samples: positive integer; number of random samples to draw for residual points
- device: string; the device that the samples will be stored at
OUTPUT: 
- x: tuple of (x_res, x_left, x_upper, x_lower)
- t: tuple of (t_res, t_left, t_upper, t_lower)
- data_params: dictionary containing parameters used to generate the data 
               including x_range, t_range, x_num, t_num, grid_multiplier, and res_idx
where: 
> res: numpy array / tensor of size (x_num-2)(t_num-1) * 2 or num_res_samples * 2; residual points (interior grid or random samples from it)
> b_left: numpy array / tensor of size (x_num) * 2; initial points (corresponding to initial time step)
> b_upper: numpy array / tensor of size (t_num) * 2; upper boundary points
> b_lower: numpy array / tensor of size (t_num) * 2; lower boundary points
> res_idx: numpy array of length (x_num-2)(t_num-1) or num_res_samples; corresponding indices of the sampled residual points from the interior grid
"""


def get_data(x_range, t_range, x_num, t_num, random=False, num_res_samples=1e4, device='cpu'):
    # generate initial and boundary points
    x = np.linspace(x_range[0], x_range[1], x_num).reshape(-1, 1)
    t = np.linspace(t_range[0], t_range[1], t_num).reshape(-1, 1)
    # initial time
    x_left = x.copy()
    t_left = t_range[0] * np.ones([x_num, 1])
    # lower boundary
    x_lower = x_range[0] * np.ones([t_num, 1])
    t_lower = t.copy()
    # upper boundary
    x_upper = x_range[1] * np.ones([t_num, 1])
    t_upper = t.copy()
    # residual points
    x_mesh, t_mesh = np.meshgrid(x[1:-1], t[1:])
    data_params = {
        "x_range": x_range,
        "t_range": t_range,
        "x_num": x_num,
        "t_num": t_num
    }
    if random:
        mesh = np.hstack((x_mesh.flatten()[:, None], t_mesh.flatten()[:, None]))
        idx = np.random.choice(mesh.shape[0], num_res_samples, replace=False)
        x_res = mesh[idx, 0:1]
        t_res = mesh[idx, 1:2]
        data_params["res_idx"] = idx
    else:
        x_res = x_mesh.reshape(-1, 1)
        t_res = t_mesh.reshape(-1, 1)
        data_params["res_idx"] = np.arange((x_num - 2) * (t_num - 1))

    # move data to target device
    x_left = torch.tensor(x_left, dtype=torch.float32, requires_grad=True).to(device)
    t_left = torch.tensor(t_left, dtype=torch.float32, requires_grad=True).to(device)
    x_upper = torch.tensor(x_upper, dtype=torch.float32, requires_grad=True).to(device)
    t_upper = torch.tensor(t_upper, dtype=torch.float32, requires_grad=True).to(device)
    x_lower = torch.tensor(x_lower, dtype=torch.float32, requires_grad=True).to(device)
    t_lower = torch.tensor(t_lower, dtype=torch.float32, requires_grad=True).to(device)
    x_res = torch.tensor(x_res, dtype=torch.float32, requires_grad=True).to(device)
    t_res = torch.tensor(t_res, dtype=torch.float32, requires_grad=True).to(device)

    # form tuples
    x = (x_res, x_left, x_upper, x_lower)
    t = (t_res, t_left, t_upper, t_lower)

    return x, t, data_params


"""
Helper function for initializing neural net parameters. 
"""


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
        m.bias.data.fill_(0.0)

"""
Helper function for making predictions with PINN. 

INPUT: 
- x: tuple of (x_res, x_left, x_upper, x_lower)
- t: tuple of (t_res, t_left, t_upper, t_lower)
- model: PINN model
OUTPUT: 
- preds: tuple of (pred_res, pred_left, pred_upper, pred_lower)
where: 
> pred_res: predictions on residual points
> pred_left: predictions on initial points
> pred_upper: predictions on upper boundary points
> pred_lower: predictions on lower boundary points
"""
def predict(x, t, model): 
    x_res, x_left, x_upper, x_lower = x
    t_res, t_left, t_upper, t_lower = t
    
    pred_res = model(x_res, t_res)
    pred_left = model(x_left, t_left)
    pred_upper = model(x_upper, t_upper)
    pred_lower = model(x_lower, t_lower)

    preds = (pred_res, pred_left, pred_upper, pred_lower)

    return preds


def ensemble_pred(x, t, ensemble):
    x_res, x_left, x_upper, x_lower = x
    t_res, t_left, t_upper, t_lower = t
    pred_res_list = []
    pred_left_list = []
    pred_upper_list = []
    pred_lower_list = []

    for model in ensemble:
        pred_res = model(x_res, t_res)
        pred_left = model(x_left, t_left)
        pred_upper = model(x_upper, t_upper)
        pred_lower = model(x_lower, t_lower)
        pred_res_list.append(pred_res)
        pred_left_list.append(pred_left)
        pred_upper_list.append(pred_upper)
        pred_lower_list.append(pred_lower)

    pred_res_avg = sum(pred_res_list) / len(pred_res_list)
    pred_left_avg = sum(pred_left_list) / len(pred_left_list)
    pred_upper_avg = sum(pred_upper_list) / len(pred_upper_list)
    pred_lower_avg = sum(pred_lower_list) / len(pred_lower_list)

    pred_avg = (pred_res_avg, pred_left_avg, pred_upper_avg, pred_lower_avg)

    return pred_avg


"""
Helper function for computing l1 relative error. 

INPUT: 
- prediction: numpy array of predictions from the model
- target: numpy array of ground truths
OUTPUT: 
- error: scalar; computed relative error
"""


def l1_relative_error(prediction, target):
    return np.sum(np.abs(target - prediction)) / np.sum(np.abs(target))


"""
Helper function for computing l2 relative error. 

INPUT: 
- prediction: numpy array of predictions from the model
- target: numpy array of ground truths
OUTPUT: 
- error: scalar; computed relative error
"""


def l2_relative_error(prediction, target):
    return np.sqrt(np.sum((target - prediction) ** 2) / np.sum(target ** 2))


"""
Helper function for initializing the optimizer with specified parameters. 

INPUT: 
- opt_name: string; name of the optimizer
- opt_params: dictionary; arguments used to initialize the optimizer
- model_params: dictionary; contains Tensors of the model to be optimized
OUTPUT: 
- opt: torch.optim.Optimizer instance
"""


def get_opt(opt_name, opt_params, model_params, *, model=None):
    if opt_name == 'soap':
        from src.soap import SOAP
        soap_kw = {k: v for k, v in opt_params.items()
                   if k in ('lr', 'betas', 'eps', 'weight_decay',
                             'precondition_frequency', 'max_precond_dim',
                             'merge_dims', 'precondition_1d',
                             'normalize_grads', 'correct_bias', 'shampoo_beta',
                             'data_format')}
        return SOAP(model_params, **soap_kw)
    elif opt_name == 'kron':
        from src.kron import Kron
        kron_keys = (
            'lr', 'b1', 'weight_decay', 'preconditioner_update_probability',
            'max_size_triangular', 'min_ndim_triangular', 'memory_save_mode',
            'momentum_into_precond_update', 'precond_lr', 'precond_init_scale',
            'merge_dims', 'mu_dtype', 'precond_dtype',
        )
        kron_kw = {k: v for k, v in opt_params.items() if k in kron_keys}
        return Kron(model_params, **kron_kw)
    elif opt_name == 'muon':
        from src.muon import SingleDeviceMuonAuxAdam
        muon_keys = (
            'muon_lr', 'muon_momentum', 'muon_weight_decay', 'muon_ns_steps',
            'muon_nesterov', 'adam_lr', 'adam_betas', 'adam_eps', 'adam_weight_decay',
            'muon_ns_coeffs', 'muon_use_bf16_ns', 'pinn_hidden_muon_only',
        )
        muon_kw = {k: v for k, v in opt_params.items() if k in muon_keys}
        if 'muon_ns_coeffs' in muon_kw and isinstance(muon_kw['muon_ns_coeffs'], list):
            muon_kw['muon_ns_coeffs'] = tuple(float(x) for x in muon_kw['muon_ns_coeffs'])
        pinn_hidden = bool(muon_kw.pop('pinn_hidden_muon_only', False))
        return SingleDeviceMuonAuxAdam(
            model_params,
            model=model if pinn_hidden else None,
            pinn_hidden_muon_only=pinn_hidden,
            **muon_kw,
        )
    elif opt_name == 'sgd':
        from torch.optim import SGD
        return SGD(model_params, **opt_params)
    elif opt_name == 'adam':
        return Adam(model_params, **opt_params)
    elif opt_name == 'lbfgs':
        if "history_size" in opt_params:
            opt_params["history_size"] = int(opt_params["history_size"])
        return LBFGS(model_params, **opt_params, line_search_fn='strong_wolfe')
    elif opt_name == 'adam_lbfgs':
        if "switch_epochs" not in opt_params:
            raise KeyError("switch_epochs is not specified for Adam_LBFGS optimizer.")
        switch_epochs = opt_params["switch_epochs"]

        # Ensure switch_epochs is a list of integers
        if not isinstance(switch_epochs, list):
            switch_epochs = [switch_epochs]
        switch_epochs = [int(epoch) for epoch in switch_epochs]

        # Get parameters for Adam and LBFGS, remove the prefix "adam_" and "lbfgs_" from the keys
        adam_params = {k[5:]: v for k, v in opt_params.items() if k.startswith("adam_")}
        lbfgs_params = {k[6:]: v for k, v in opt_params.items() if k.startswith("lbfgs_")}
        lbfgs_params["line_search_fn"] = "strong_wolfe"
        
        # If max_iter or history_size is specified, convert them to integers
        if "max_iter" in lbfgs_params:
            lbfgs_params["max_iter"] = int(lbfgs_params["max_iter"])
        if "history_size" in lbfgs_params:
            lbfgs_params["history_size"] = int(lbfgs_params["history_size"])

        return Adam_LBFGS(model_params, switch_epochs, adam_params, lbfgs_params)
    elif opt_name == 'adam_lbfgs_nncg':
        if "switch_epoch_lbfgs" not in opt_params:
            raise KeyError("switch_epoch_lbfgs is not specified for Adam_LBFGS_NNCG optimizer.")
        if "switch_epoch_nncg" not in opt_params:
            raise KeyError("switch_epoch_nncg is not specified for Adam_LBFGS_NNCG optimizer.")
        if "precond_update_freq" not in opt_params:
            raise KeyError("precond_update_freq is not specified for Adam_LBFGS_NNCG optimizer.")
        switch_epoch_lbfgs = int(opt_params["switch_epoch_lbfgs"])
        switch_epoch_nncg = int(opt_params["switch_epoch_nncg"])
        precond_update_freq = int(opt_params["precond_update_freq"])

        # Get parameters for Adam, LBFGS, and NNCG, remove the prefix "adam_", "lbfgs_", and "nncg_" from the keys
        adam_params = {k[5:]: v for k, v in opt_params.items() if k.startswith("adam_")}
        lbfgs_params = {k[6:]: v for k, v in opt_params.items() if k.startswith("lbfgs_")}
        nncg_params = {k[5:]: v for k, v in opt_params.items() if k.startswith("nncg_")}
        lbfgs_params["line_search_fn"] = "strong_wolfe"
        nncg_params["line_search_fn"] = "armijo"

        nncg_params["verbose"] = True

        # If max_iter or history_size is specified, convert them to integers
        if "max_iter" in lbfgs_params:
            lbfgs_params["max_iter"] = int(lbfgs_params["max_iter"])
        if "history_size" in lbfgs_params:
            lbfgs_params["history_size"] = int(lbfgs_params["history_size"])
        if "rank" in nncg_params:
            nncg_params["rank"] = int(nncg_params["rank"])

        return Adam_LBFGS_NNCG(model_params, switch_epoch_lbfgs, switch_epoch_nncg, precond_update_freq, adam_params, lbfgs_params, nncg_params)
    elif opt_name == 'adam_lbfgs_gd':
        if "switch_epoch_lbfgs" not in opt_params:
            raise KeyError("switch_epoch_lbfgs is not specified for Adam_LBFGS_GD optimizer.")
        if "switch_epoch_gd" not in opt_params:
            raise KeyError("switch_epoch_gd is not specified for Adam_LBFGS_GD optimizer.")
        switch_epoch_lbfgs = int(opt_params["switch_epoch_lbfgs"])
        switch_epoch_gd = int(opt_params["switch_epoch_gd"])

        # Get parameters for Adam, LBFGS, and GD, remove the prefix "adam_", "lbfgs_", and "gd_" from the keys
        adam_params = {k[5:]: v for k, v in opt_params.items() if k.startswith("adam_")}
        lbfgs_params = {k[6:]: v for k, v in opt_params.items() if k.startswith("lbfgs_")}
        gd_params = {k[3:]: v for k, v in opt_params.items() if k.startswith("gd_")}
        lbfgs_params["line_search_fn"] = "strong_wolfe"
        gd_params["line_search_fn"] = "armijo"

        # If max_iter or history_size is specified, convert them to integers
        if "max_iter" in lbfgs_params:
            lbfgs_params["max_iter"] = int(lbfgs_params["max_iter"])
        if "history_size" in lbfgs_params:
            lbfgs_params["history_size"] = int(lbfgs_params["history_size"])

        return Adam_LBFGS_GD(model_params, switch_epoch_lbfgs, switch_epoch_gd, adam_params, lbfgs_params, gd_params)
    else:
        raise ValueError(f'Optimizer {opt_name} not supported')


"""
Helper function for parsing a mixed list of strings and numerical values. 

INPUT: 
- params_list: list of strings
OUTPUT: 
- params_dict: dictionary
"""


def parse_params_list(params_list):
    # return an empty dictionary if there is no parameters specified
    if params_list is None:
        return {}

    # Handle case where params_list is a list (from nargs='+')
    if isinstance(params_list, list):
        # If it's a list with one element, use that element
        if len(params_list) == 1:
            params_list = params_list[0]
        else:
            # If multiple elements, join them with space (legacy format)
            params_list = ' '.join(params_list)
    
    params_dict = json.loads(params_list)
    return params_dict

    # parse parameter names and specified (if any) values
    params_dict = {}
    current_parameter = None
    match_number = re.compile('-?\ *[0-9]+\.?[0-9]*(?:[Ee]\ *-?\ *[0-9]+)?')
    for token in params_list:
        # attempt to extract a number from the token
        parsed_number = re.search(match_number, token)
        # if no match is found, then the token is a parameter name
        if parsed_number is None:
            params_dict[token] = None
            current_parameter = token
        # if the token indeed is a number (integer, decimal, or in scientific notation)
        else:
            # if the current parameter is not specified yet, then the number is the value of the current parameter
            # otherwise, the number is appended to the list of values associated with current parameter
            if params_dict[current_parameter] is not None:
                if not isinstance(params_dict[current_parameter], list):
                    params_dict[current_parameter] = [params_dict[current_parameter]]
                params_dict[current_parameter].append(float(parsed_number.group()))
            else:
                params_dict[current_parameter] = float(parsed_number.group())

    return params_dict


"""
Helper function for forming optimizer parameters. 

INPUT: 
- opt_params_list: list of strings
OUTPUT: 
- opt_params: dictionary
"""


def get_opt_params(opt_params_list):
    return parse_params_list(opt_params_list)


"""
Helper function for getting the list of logging times.

INPUT:
- opt: optimizer to be used
- log_freq: integer; logging frequency
OUTPUT:
- log_times: list of positive integers; logging times
"""


# TODO: Make this robust to when log_freq does not match the max_iter of the LBFGS optimizer
def get_log_times(opt, log_freq, num_epochs):
    log_times = []
    if log_freq > num_epochs:
        # Disabled: no mid-training Hessian logging
        return []
    if isinstance(opt, (Adam_LBFGS_NNCG, Adam_LBFGS_GD)):
        # Get times up to opt.switch_epoch1, starting at log_freq (Adam)
        log_times = list(range(log_freq - 1, opt.switch_epoch1, log_freq))
        # Get times up to opt.switch_epoch2 (possibly including opt.switch_epoch2), starting at opt.switch_epoch1 (L-BFGS)
        log_times += list(range(opt.switch_epoch1, opt.switch_epoch2, 1))
        # Get times up to num_epochs (possibly including num_epochs), starting at opt.switch_epoch2 (NNCG/GD)
        log_times += list(range(opt.switch_epoch2 + log_freq - 1, num_epochs, log_freq))
    elif isinstance(opt, Adam_LBFGS):
        # Get times up to opt.switch_epochs[0], starting at log_freq (Adam)
        log_times = list(range(log_freq - 1, opt.switch_epochs[0], log_freq))
        # Get times up to num_epochs (possibly including num_epochs), starting at opt.switch_epochs[0] (L-BFGS)
        log_times += list(range(opt.switch_epochs[0], num_epochs, 1))
    elif isinstance(opt, Adam):
        # Get times up to num_epochs (possibly including num_epochs), starting at log_freq (Adam)
        log_times = list(range(log_freq - 1, num_epochs, log_freq))
    elif isinstance(opt, LBFGS):
        # Get all times up to num_epochs (possibly including num_epochs), starting at 1 (L-BFGS)
        log_times = list(range(0, num_epochs, 1))
    else:
        # Generic: log every log_freq epochs (covers SGD and any other optimizer)
        log_times = list(range(log_freq - 1, num_epochs, log_freq))

    return log_times


def alm(model, device, alm_mu=2, alm_L=1000, alm_beta=1.2, alm_iter=50, alm_hc=0b11110, weight_decay=0):
    """
    Generalized ALM (Augmented Lagrangian Method)

    Parameters
    ----------
    model : nn.Module
        The PINN model, must define loss_func_list(x, t, outputs)
    device : torch.device
        CUDA or CPU
    alm_mu : float
        Initial penalty coefficient
    alm_L : float
        Soft constraint weight
    alm_beta : float
        Multiplier for μ after each iteration
    alm_iter : int
        Number of ALM iterations
    alm_hc : int (bitmask)
        Binary flag controlling which losses use hard constraints.
        Each bit corresponds to one loss component in model.loss_func_list().

        Bit → Loss component mapping (example for PINNs):
            bit 0 → PDE residual (loss_res)
            bit 1 → Boundary condition (loss_bc)
            bit 2 → Initial condition (loss_ic)
            bit 3 → Additional boundary (loss_bc_1, optional)
            bit 4 → Additional initial (loss_ic_1, optional)
        Example:
            alm_hc = 0b10110  → use hard constraints on bit 1, 2 and 4 (bc, ic, ic_1)

    weight_decay : float
        L2 regularization weight
    """

    print(f'alm_L: {alm_L}, alm_beta: {alm_beta}, alm_iter: {alm_iter}')

    # === 初始化 ===
    loss_list = model.loss_func_list(model.train_x, model.train_t,
                                     predict(model.train_x, model.train_t, model))
    loss_vals = [torch.mean(l ** 2).item() for l in loss_list]
    print(f"PINN Loss : {loss_vals}")

    n_losses = len(loss_list)
    mu_all = alm_mu
    model.alm_loss = 0

    # 初始化每个loss的lambda
    lambda_list = []
    for loss_i in loss_list:
        lam = torch.zeros((len(loss_i), 1), device=device, dtype=torch.float32, requires_grad=True)
        lambda_list.append(lam)

    # === ALM主循环 ===
    for iter_idx in range(alm_iter):
        print(f"\n=== ALM Iter {iter_idx + 1}/{alm_iter} ===")

        # detach每个loss并更新lambda
        loss_list = model.loss_func_list(model.train_x, model.train_t,
                                         predict(model.train_x, model.train_t, model))
        for i, (loss_i, lam_i) in enumerate(zip(loss_list, lambda_list)):
            lambda_list[i] = lam_i + mu_all * loss_i.clone().detach().to(device).requires_grad_()

        mu_all *= alm_beta

        # === 定义closure ===
        def closure():
            model.opt.zero_grad()
            outputs = predict(model.train_x, model.train_t, model)
            losses = model.loss_func_list(model.train_x, model.train_t, outputs)
            loss_total = torch.tensor(0.0).to(device).requires_grad_()

            # 位掩码控制硬/软约束
            for i, (loss_i, lam_i) in enumerate(zip(losses, lambda_list)):
                if alm_hc & (1 << i):  # bit为1 → 硬约束
                    loss_total = loss_total + torch.mean(lam_i * loss_i) + 0.5 * mu_all * torch.mean(loss_i ** 2)
                else:  # bit为0 → 软约束
                    loss_total = loss_total + alm_L * torch.mean(loss_i ** 2)

            # L2正则化
            l2_norm = sum(p.pow(2.0).sum() for p in model.parameters())
            loss_total += weight_decay * l2_norm

            model.alm_loss = loss_total.item()
            loss_total.backward(retain_graph=True)

            return loss_total

        # === 优化一步 ===
        model.train()
        model.opt = get_opt(model.opt_name, model.opt_params, model.parameters(), model=model)
        model.opt.step(closure)

        # 打印每个loss信息
        losses_eval = model.loss_func_list(model.train_x, model.train_t,
                                           predict(model.train_x, model.train_t, model))
        loss_vals = [torch.mean(l ** 2).item() for l in losses_eval]
        print(f"Loss components: {loss_vals}")

    return model.alm_loss

def curriculum_learning(model, x, t, pde_name, pde_params, loss_name,
          opt_name,
          opt_params_list,
          n_x,
          n_t,
          n_res,
          num_epochs,
          device):
    learning_key = ''
    if pde_name == 'convection':
        learning_key = 'beta'
    elif pde_name == 'reaction':
        learning_key = 'rho'
    elif pde_name == 'wave':
        learning_key = 'c'

    low_bound = 0
    print(pde_params)
    pde_params_dict = parse_params_list(pde_params)
    temp_pde_params = pde_params_dict.copy()
    temp_pde_params[learning_key] = low_bound
    up_bound = pde_params_dict[learning_key]

    coef = low_bound
    delta_coef = 0.05
    while coef < up_bound:
        x_range, t_range, loss_func, pde_coefs, loss_func_list = get_pde(pde_name, json.dumps(temp_pde_params), loss_name)
        opt_params = get_opt_params(opt_params_list)
        opt = get_opt(opt_name, opt_params, model.parameters(), model=model)

        x, t, data_params = get_data(x_range, t_range, n_x, n_t, random=True, num_res_samples=n_res, device=device)

        for i in range(num_epochs):
            model.train()

            # Update the preconditioner for NysNewtonCG
            if isinstance(opt, Adam_LBFGS_NNCG) and i >= opt.switch_epoch2 and i % opt.precond_update_freq == 0:
                opt.zero_grad()
                outputs = predict(x, t, model)
                loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
                loss = loss_res + loss_bc + loss_ic
                grad_tuple = torch.autograd.grad(
                    loss, model.parameters(), create_graph=True)
                opt.nncg.update_preconditioner(grad_tuple)

            # Separate closure is needed for NysNewtonCG/GD
            if isinstance(opt, (Adam_LBFGS_NNCG, Adam_LBFGS_GD)) and i >= opt.switch_epoch2:
                def closure():
                    opt.zero_grad()
                    outputs = predict(x, t, model)
                    loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
                    loss = loss_res + loss_bc + loss_ic
                    grad_tuple = torch.autograd.grad(loss, model.parameters(), create_graph=True)
                    return loss, grad_tuple
            else:
                def closure():
                    opt.zero_grad()
                    outputs = predict(x, t, model)
                    loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
                    loss = loss_res + loss_bc + loss_ic
                    loss.backward()
                    return loss

            if isinstance(opt, (Adam_LBFGS_NNCG, Adam_LBFGS_GD)) and i >= opt.switch_epoch2:
                grad = opt.step(closure)
            else:
                opt.step(closure)

        coef = coef + delta_coef
        temp_pde_params[learning_key] = coef
        print('warm in :', coef, 'coef < up_bound :', coef < up_bound)

def train(model,
          proj_name,
          pde_name,
          pde_params,
          loss_name,
          opt_name,
          opt_params_list,
          n_x,
          n_t,
          n_res,
          num_epochs,
          device,
          folder,
          dataset_path,
          new_data,
          set_idx,
          sample_seed,
          initial_seed,
          hc,
          cl,
          L=1, alm_mu=2, alm_L=100, alm_beta=2, alm_iter=10, alm_hc=0b11110, weight_decay=0,
          save_training_curves=False,
          save_subspace_analysis=False, subspace_top_k=50, subspace_checkpoint_freq=200,
          log_freq=LOG_FREQ,
          ):
    record = {
        'loss': [],
        'Hessian/trace': [],
        'Hessian/top_eigenvalue': []
    }

    # for file
    if hc == 'alm':
        hc = '_alm'
    metric_file = os.path.join(folder, f"base_metrics.npy")
    record_path = os.path.join(folder, f"record.npy")
    density_path = os.path.join(folder, f"density_data.npz")
    if not os.path.exists(metric_file):
        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
        metrics = {
            'loss': [],
            'loss_res': [],
            'loss_bc': [],
            'loss_ic': [],
            'train/l1re': [],
            'train/l2re': [],
            'test/l1re': [],
            'test/l2re': [],
            'hessian_trace': [],
            'hessian_top_eigenvalue': []
        }
    else:
        metrics = np.load(metric_file, allow_pickle=True).item()

    set_random_seed(initial_seed)
    model.apply(init_weights)

    x_range, t_range, loss_func, pde_coefs, loss_func_list = get_pde(pde_name, pde_params, loss_name)
    opt_params = get_opt_params(opt_params_list)
    opt = get_opt(opt_name, opt_params, model.parameters(), model=model)

    model.opt = opt
    model.opt_name = opt_name
    model.opt_params = opt_params
    model.loss_func = loss_func
    model.loss_func_list = loss_func_list

    logging_times = get_log_times(opt, log_freq, num_epochs)
    # print(new_data)
    if new_data:
        if not os.path.exists(dataset_path):
            os.makedirs(dataset_path)
        set_random_seed(sample_seed)
        training_set = os.path.join(dataset_path, f'train_{set_idx}.pt')
        x, t, data_params = get_data(x_range, t_range, n_x, n_t, random=True, num_res_samples=n_res, device=device)
        wandb.log({'x': x, 't': t})  # Log training set
        torch.save({
            'x_res': x[0], 'x_left': x[1], 'x_upper': x[2], 'x_lower': x[3],
            't_res': t[0], 't_left': t[1], 't_upper': t[2], 't_lower': t[3],
            'data_params': data_params
        }, training_set)
        print("Training set has been generated!")
    else:
        training_set = os.path.join(dataset_path, f'train_{set_idx}.pt')
        try:
            data = torch.load(training_set, map_location=device, weights_only=False)
        except TypeError:
            data = torch.load(training_set, map_location=device)
        x = (data['x_res'], data['x_left'], data['x_upper'], data['x_lower'])
        t = (data['t_res'], data['t_left'], data['t_upper'], data['t_lower'])
        data_params = data['data_params']

    loss_res, loss_bc, loss_ic = loss_func(x, t, predict(x, t, model))
    loss = loss_res + loss_bc + loss_ic
    wandb.log({'loss': loss.item(),
               'loss_res': loss_res.item(),
               'loss_bc': loss_bc.item(),
               'loss_ic': loss_ic.item()})

    def _hessian_trace_eig(loss_comp=None, data=None):
        x_cur, t_cur = (x, t) if data is None else data
        h = hessian(model, predict, loss_func, data=(x_cur, t_cur), loss_comp=loss_comp, device=device)
        top_eig, _, _ = h.eigenvalues(top_n=1)
        return h.trace(), float(top_eig[0])

    hessian_comp = hessian(model, predict, loss_func, data=(x, t), device=device)
    top_eigenvalue, _, _ = hessian_comp.eigenvalues(top_n=1)
    trace = hessian_comp.trace()

    record['loss'].append(loss.item())
    record['Hessian/trace'].append(trace)
    record['Hessian/top_eigenvalue'].append(top_eigenvalue[0])
    print(f"The initial loss and Hessian metrics are {loss.item()}, {trace} and {top_eigenvalue[0]}, respectively.")

    # 训练前：总 + res/bc/ic 四项的 hessian trace、max_eigenvalue
    tr_res, eig_res = _hessian_trace_eig("res")
    tr_bc, eig_bc = _hessian_trace_eig("bc")
    tr_ic, eig_ic = _hessian_trace_eig("ic")

    os.makedirs(folder, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(folder, "model_before.pt"))
    metrics['before'] = {
        'loss_total': loss.item(),
        'loss_res': loss_res.item(),
        'loss_bc': loss_bc.item(),
        'loss_ic': loss_ic.item(),
        'hessian_trace': float(trace),
        'hessian_max_eigenvalue': float(top_eigenvalue[0]),
        'hessian_res_trace': float(tr_res),
        'hessian_res_max_eigenvalue': float(eig_res),
        'hessian_bc_trace': float(tr_bc),
        'hessian_bc_max_eigenvalue': float(eig_bc),
        'hessian_ic_trace': float(tr_ic),
        'hessian_ic_max_eigenvalue': float(eig_ic),
    }

    model.train_x = x
    model.train_t = t

    # ---------- 子空间分析 before ----------
    _sub_before_comps = None
    _sub_track_epochs = []
    _sub_track_overlaps = {name: [] for name in LOSS_COMP_NAMES}
    _sub_track_gh = {}
    _sub_track_ftop = {}
    _sub_dir = os.path.join(folder, "subspace_analysis")

    if save_subspace_analysis:
        print("[SubspaceAnalysis] Computing before-training eigenvectors ...")
        os.makedirs(_sub_dir, exist_ok=True)
        model.eval()
        _sub_before_comps = compute_all_components(
            model, predict, loss_func, x, t, subspace_top_k, device)
        save_component_eigenvectors(
            _sub_before_comps, os.path.join(_sub_dir, 'eigenvectors_before.npz'))
        np.save(os.path.join(_sub_dir, 'cross_component_before.npy'),
                compute_cross_overlap_matrix(_sub_before_comps))
        gh_before = compute_grad_hessian_all(
            model, predict, loss_func, x, t, device)
        np.save(os.path.join(_sub_dir, 'grad_hessian_before.npy'), gh_before)
        ftop_before = compute_ftop_all(
            _sub_before_comps, model, predict, loss_func, x, t, device)
        np.save(os.path.join(_sub_dir, 'ftop_before.npy'), ftop_before)
        _sub_track_gh = {k: [] for k in gh_before.keys()}
        _sub_track_ftop = {k: [] for k in ftop_before.keys()}
        print("[SubspaceAnalysis] Before-training analysis done.")

    # 当 save_training_curves 为 True 时，每 epoch 末尾记录 loss 与四种 hessian，训练结束后保存 log 曲线
    curve_epochs = []
    curve_loss_total = []
    curve_loss_res = []
    curve_loss_bc = []
    curve_loss_ic = []
    curve_hessian_trace = []
    curve_hessian_max_eig = []
    curve_hessian_res_trace = []
    curve_hessian_res_max_eig = []
    curve_hessian_bc_trace = []
    curve_hessian_bc_max_eig = []
    curve_hessian_ic_trace = []
    curve_hessian_ic_max_eig = []

    if cl:
        curriculum_learning(model, x, t, pde_name, pde_params, loss_name, opt_name, opt_params_list,
          n_x, n_t, n_res, num_epochs, device)

    for i in range(num_epochs):
        model.train()

        # Update the preconditioner for NysNewtonCG
        if isinstance(opt, Adam_LBFGS_NNCG) and i >= opt.switch_epoch2 and i % opt.precond_update_freq == 0:
            opt.zero_grad()
            outputs = predict(x, t, model)
            loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
            loss = loss_res + loss_bc + loss_ic
            grad_tuple = torch.autograd.grad(
                loss, model.parameters(), create_graph=True)
            opt.nncg.update_preconditioner(grad_tuple)

        # Separate closure is needed for NysNewtonCG/GD
        if isinstance(opt, (Adam_LBFGS_NNCG, Adam_LBFGS_GD)) and i >= opt.switch_epoch2:
            def closure():
                opt.zero_grad()
                outputs = predict(x, t, model)
                loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
                loss = L * loss_res + loss_bc + loss_ic
                grad_tuple = torch.autograd.grad(loss, model.parameters(), create_graph=True)
                return loss, grad_tuple
        else:
            def closure():
                opt.zero_grad()
                outputs = predict(x, t, model)
                loss_res, loss_bc, loss_ic = loss_func(x, t, outputs)
                loss = L * loss_res + loss_bc + loss_ic
                loss.backward()
                return loss

        if isinstance(opt, (Adam_LBFGS_NNCG, Adam_LBFGS_GD)) and i >= opt.switch_epoch2:
            grad = opt.step(closure)
        else:
            opt.step(closure)

        # record model parameters and loss
        model.eval()
        if i in logging_times:
            loss_res, loss_bc, loss_ic = loss_func(x, t, predict(x, t, model))
            loss = loss_res + loss_bc + loss_ic

            # Compute the gradient norm of the full objective function
            # NOTE: This will not work if we do minibatching
            if isinstance(opt, (Adam_LBFGS_NNCG, Adam_LBFGS_GD)) and i >= opt.switch_epoch2:
                grad_norm = torch.norm(grad).item()
            else:
                grad_norm = 0
                for p in model.parameters():
                    grad_norm += p.grad.norm().item() ** 2
                grad_norm = grad_norm ** 0.5

            if isinstance(opt, Adam_LBFGS_NNCG) and i >= opt.switch_epoch2:
                wandb.log({'step_size': opt.nncg.state_dict()['state'][0]['t']},
                          commit=False)
            elif isinstance(opt, Adam_LBFGS_GD) and i >= opt.switch_epoch2:
                wandb.log({'step_size': opt.gd.state_dict()['state'][0]['t']},
                          commit=False)

            wandb.log({'loss': loss.item(),
                       'loss_res': loss_res.item(),
                       'loss_bc': loss_bc.item(),
                       'loss_ic': loss_ic.item(),
                       'grad_norm': grad_norm})

            hessian_comp = hessian(model, predict, loss_func, data=(x, t), device=device)

            top_eigenvalue, _, _ = hessian_comp.eigenvalues(top_n=1)
            trace = hessian_comp.trace()

            record['loss'].append(loss.item())
            record['Hessian/trace'].append(trace)
            record['Hessian/top_eigenvalue'].append(top_eigenvalue[0])

            if (i + 1) % 100 == 0:
                print(
                    'epoch %d, loss: %.5e, Hessian trace: %.5e, Hessian top eigenvalue: %.5e' % (
                    i + 1, loss.item(), trace, top_eigenvalue[0])
                )

        # 每 epoch 末尾：若开启 save_training_curves，记录 loss（per-epoch Hessian 计算已禁用以节省时间）
        if save_training_curves:
            model.eval()
            lr, lb, li = loss_func(x, t, predict(x, t, model))
            lt = lr + lb + li
            curve_epochs.append(i + 1)
            curve_loss_total.append(lt.item())
            curve_loss_res.append(lr.item())
            curve_loss_bc.append(lb.item())
            curve_loss_ic.append(li.item())

        # 子空间分析：每 subspace_checkpoint_freq epoch 计算一次子空间 overlap + gradient-Hessian overlap + f_top
        if save_subspace_analysis and _sub_before_comps is not None \
                and (i + 1) % subspace_checkpoint_freq == 0:
            model.eval()
            cur_comps = compute_all_components(
                model, predict, loss_func, x, t, subspace_top_k, device)
            _sub_track_epochs.append(i + 1)
            for name in LOSS_COMP_NAMES:
                V_b = _sub_before_comps[name]['eigenvectors']
                V_c = cur_comps[name]['eigenvectors']
                _sub_track_overlaps[name].append(subspace_overlap(V_b, V_c))
            cur_gh = compute_grad_hessian_all(
                model, predict, loss_func, x, t, device)
            for k_key, v_val in cur_gh.items():
                _sub_track_gh[k_key].append(v_val)
            cur_ftop = compute_ftop_all(
                cur_comps, model, predict, loss_func, x, t, device)
            for k_key, v_val in cur_ftop.items():
                if k_key not in _sub_track_ftop:
                    _sub_track_ftop[k_key] = []
                _sub_track_ftop[k_key].append(v_val)

    # post train
    if 'alm' in hc:
        # Snapshot pretrain weights (the optimizer used in the main loop, e.g. LBFGS)
        # right before ALM starts. Lets downstream analysis compare LBFGS-pretrain
        # vs LBFGS+ALM checkpoints without having to redo the pretrain pass.
        pre_alm_path = os.path.join(folder, "model_pre_alm.pt")
        torch.save(model.state_dict(), pre_alm_path)
        print(f"[ckpt] saved pre-ALM weights -> {pre_alm_path}")
        # Last ALM inner objective (augmented Lagrangian on train collocation); see `alm()` closure.
        alm_obj_final = alm(model, device, alm_mu, alm_L, alm_beta, int(alm_iter), alm_hc, weight_decay)
        metrics['alm_augmented_loss_final'] = float(alm_obj_final)
        print(f"[alm] augmented Lagrangian objective (final inner step): {alm_obj_final:.5e}")

    # evaluate training loss
    loss_res, loss_bc, loss_ic = loss_func(x, t, predict(x, t, model))
    loss = L * loss_res + loss_bc + loss_ic

    model.train()
    model.zero_grad()
    loss.backward(retain_graph=False)
    grad_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            grad_norm += float(p.grad.norm().item() ** 2)
    grad_norm = grad_norm ** 0.5

    wandb.log({'loss': loss.item(),
               'loss_res': loss_res.item(),
               'loss_bc': loss_bc.item(),
               'loss_ic': loss_ic.item(),
               'grad_norm': grad_norm})
    print('Training loss: %.5e, loss_res: %.5e, loss_bc: %.5e, loss_ic: %.5e, grad_norm: %.5e' % (
    loss.item(), loss_res.item(), loss_bc.item(), loss_ic.item(), grad_norm))

    metrics['loss'].append(loss.item())
    metrics['loss_res'].append(loss_res.item())
    metrics['loss_bc'].append(loss_bc.item())
    metrics['loss_ic'].append(loss_ic.item())

    # evaluate errors
    with torch.no_grad():
        predictions = torch.vstack(predict(x, t, model)).cpu().detach().numpy()
    targets = get_ref_solutions(pde_name, pde_coefs, x, t, data_params)
    train_l1re = l1_relative_error(predictions, targets)
    train_l2re = l2_relative_error(predictions, targets)

    # coarse grid for testing
    n_x_test = int((n_x - 1) / 2) + 1
    n_t_test = n_t
    x_test, t_test, data_params_test = get_data(x_range, t_range, n_x_test, n_t_test, random=False, device=device)
    with torch.no_grad():
        predictions = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
    targets = get_ref_solutions(pde_name, pde_coefs, x_test, t_test, data_params_test)
    test_l1re = l1_relative_error(predictions, targets)
    test_l2re = l2_relative_error(predictions, targets)

    wandb.log({'train/l1re': train_l1re,
               'train/l2re': train_l2re,
               'test/l1re': test_l1re,
               'test/l2re': test_l2re})
    print('train/l1re: %.5e, train/l2re: %.5e, test/l1re: %.5e, test/l2re: %.5e' % (
    train_l1re, train_l2re, test_l1re, test_l2re))

    metrics['train/l1re'].append(train_l1re)
    metrics['train/l2re'].append(train_l2re)
    metrics['test/l1re'].append(test_l1re)
    metrics['test/l2re'].append(test_l2re)

    # for Hessian
    model.eval()
    outputs = predict(x, t, model)

    hessian_comp = hessian(model, predict, loss_func, data=(x, t), device=device)
    top_eigenvalue, _, _ = hessian_comp.eigenvalues(top_n=1)
    trace = hessian_comp.trace()
    density_eigen, density_weight = hessian_comp.density(num_run=10)

    # Spectral density for all 4 loss components (for plotting full Hessian spectrum)
    density_by_comp = {'total': (density_eigen, density_weight)}
    for loss_comp in ["res", "bc", "ic"]:
        h_comp = hessian(model, predict, loss_func, data=(x, t),
                         loss_comp=loss_comp, device=device)
        de, dw = h_comp.density(num_run=10)
        density_by_comp[loss_comp] = (de, dw)

    metrics['hessian_top_eigenvalue'].append(top_eigenvalue[0])
    metrics['hessian_trace'].append(trace)

    wandb.log({
        'hessian/trace': trace,
        'hessian/max_eigenvalue': top_eigenvalue[0]
    })
    print('hessian/trace: %.5e, hessian/max_eigenvalue: %.5e' % (trace, top_eigenvalue[0]))

    # ---- k (ZD dominant subspace dimension) --------------------------------
    # Reuse already-computed SLQ density to avoid a second Lanczos run.
    try:
        from src.pick_k import generate_density, compute_zd_k
        _top_k_max = 50
        _eigvals_lst, _ = hessian_comp.topk_eigenpairs(
            num_iter=max(100, int(_top_k_max * 1.6)), top_k=_top_k_max, num_run=1)
        _eigvals_full = np.array(_eigvals_lst[0]).ravel()
        _slq_eigs = np.array([np.array(e).real for e in density_eigen])
        _slq_ws   = np.array([np.array(w).real for w in density_weight])
        _slq_d, _slq_g = generate_density(_slq_eigs, _slq_ws)
        _k_val, _ = compute_zd_k(_eigvals_full[_eigvals_full > 0], _slq_d, _slq_g)
        metrics['k'] = int(_k_val)
        print(f'ZD k: {_k_val}')
    except Exception as _e:
        print(f'[WARN] k computation failed: {_e}')
        metrics['k'] = -1

    # ---- avg / min cross-component subspace overlap ------------------------
    # Compute top-20 eigenvectors for {total, res, bc, ic} and build 4×4 overlap matrix.
    try:
        _comp_data = compute_all_components(model, predict, loss_func, x, t, 20, device)
        _cross_mat = compute_cross_overlap_matrix(_comp_data)   # 4×4 float64
        _off_diag  = _cross_mat[~np.eye(4, dtype=bool)]
        metrics['avg_cross_overlap'] = float(np.nanmean(_off_diag))
        metrics['min_cross_overlap'] = float(np.nanmin(_off_diag))
        metrics['cross_overlap_matrix'] = _cross_mat.tolist()   # 4×4 list-of-lists, [total, res, bc, ic]
        print(f'avg_cross_overlap: {metrics["avg_cross_overlap"]:.4f}  '
              f'min_cross_overlap: {metrics["min_cross_overlap"]:.4f}')
    except Exception as _e:
        print(f'[WARN] cross-overlap computation failed: {_e}')
        metrics['avg_cross_overlap'] = float('nan')
        metrics['min_cross_overlap'] = float('nan')
        metrics['cross_overlap_matrix'] = None

    record['loss'].append(loss.item())
    record['Hessian/trace'].append(trace)
    record['Hessian/top_eigenvalue'].append(top_eigenvalue[0])

    # 训练后：总 + res/bc/ic 四项的 hessian trace、max_eigenvalue
    tr_res, eig_res = _hessian_trace_eig("res")
    tr_bc, eig_bc = _hessian_trace_eig("bc")
    tr_ic, eig_ic = _hessian_trace_eig("ic")

    torch.save(model.state_dict(), os.path.join(folder, "model_after.pt"))
    metrics['after'] = {
        'loss_total': float(loss.item()),
        'loss_res': float(loss_res.item()),
        'loss_bc': float(loss_bc.item()),
        'loss_ic': float(loss_ic.item()),
        'hessian_trace': float(trace),
        'hessian_max_eigenvalue': float(top_eigenvalue[0]),
        'hessian_res_trace': float(tr_res),
        'hessian_res_max_eigenvalue': float(eig_res),
        'hessian_bc_trace': float(tr_bc),
        'hessian_bc_max_eigenvalue': float(eig_bc),
        'hessian_ic_trace': float(tr_ic),
        'hessian_ic_max_eigenvalue': float(eig_ic),
    }

    # 训练后（test data）：用算 test error 的 x_test, t_test 算 test loss 与四项 Hessian
    model.eval()
    loss_res_test, loss_bc_test, loss_ic_test = loss_func(x_test, t_test, predict(x_test, t_test, model))
    loss_test = loss_res_test + loss_bc_test + loss_ic_test
    tr_test, eig_test = _hessian_trace_eig(None, (x_test, t_test))
    tr_res_t, eig_res_t = _hessian_trace_eig("res", (x_test, t_test))
    tr_bc_t, eig_bc_t = _hessian_trace_eig("bc", (x_test, t_test))
    tr_ic_t, eig_ic_t = _hessian_trace_eig("ic", (x_test, t_test))
    metrics['after_test'] = {
        'loss_total': float(loss_test.item()),
        'loss_res': float(loss_res_test.item()),
        'loss_bc': float(loss_bc_test.item()),
        'loss_ic': float(loss_ic_test.item()),
        'hessian_trace': float(tr_test),
        'hessian_max_eigenvalue': float(eig_test),
        'hessian_res_trace': float(tr_res_t),
        'hessian_res_max_eigenvalue': float(eig_res_t),
        'hessian_bc_trace': float(tr_bc_t),
        'hessian_bc_max_eigenvalue': float(eig_bc_t),
        'hessian_ic_trace': float(tr_ic_t),
        'hessian_ic_max_eigenvalue': float(eig_ic_t),
    }

    # ---------- 子空间分析 after ----------
    if save_subspace_analysis and _sub_before_comps is not None:
        print("[SubspaceAnalysis] Computing after-training eigenvectors ...")
        model.eval()
        _sub_after_comps = compute_all_components(
            model, predict, loss_func, x, t, subspace_top_k, device)
        save_component_eigenvectors(
            _sub_after_comps, os.path.join(_sub_dir, 'eigenvectors_after.npz'))
        np.save(os.path.join(_sub_dir, 'cross_component_after.npy'),
                compute_cross_overlap_matrix(_sub_after_comps))
        gh_after = compute_grad_hessian_all(
            model, predict, loss_func, x, t, device)
        np.save(os.path.join(_sub_dir, 'grad_hessian_after.npy'), gh_after)
        ftop_after = compute_ftop_all(
            _sub_after_comps, model, predict, loss_func, x, t, device)
        np.save(os.path.join(_sub_dir, 'ftop_after.npy'), ftop_after)

        # Append final point to trajectory
        _sub_track_epochs.append(num_epochs)
        for name in LOSS_COMP_NAMES:
            V_b = _sub_before_comps[name]['eigenvectors']
            V_a = _sub_after_comps[name]['eigenvectors']
            _sub_track_overlaps[name].append(subspace_overlap(V_b, V_a))
        for k_key, v_val in gh_after.items():
            if k_key not in _sub_track_gh:
                _sub_track_gh[k_key] = []
            _sub_track_gh[k_key].append(v_val)
        for k_key, v_val in ftop_after.items():
            if k_key not in _sub_track_ftop:
                _sub_track_ftop[k_key] = []
            _sub_track_ftop[k_key].append(v_val)

        # Save trajectory
        traj_save = {
            'epochs': np.array(_sub_track_epochs),
            **{f'overlap_{name}': np.array(vs)
               for name, vs in _sub_track_overlaps.items()},
            **{k: np.array(vs) for k, vs in _sub_track_gh.items()},
            **{k: np.array(vs) for k, vs in _sub_track_ftop.items()},
        }
        np.savez(os.path.join(_sub_dir, 'overlap_trajectory.npz'), **traj_save)
        print("[SubspaceAnalysis] After-training analysis done. Files saved to:", _sub_dir)

    # 训练结束后：若开启了 save_training_curves，将 loss 与 hessian 的 log 曲线保存到 folder
    if save_training_curves and len(curve_epochs) > 0:
        eps = 1e-20
        epochs = np.array(curve_epochs)
        os.makedirs(folder, exist_ok=True)
        np.savez(
            os.path.join(folder, "training_curves_data.npz"),
            epoch=epochs,
            loss_total=np.array(curve_loss_total),
            loss_res=np.array(curve_loss_res),
            loss_bc=np.array(curve_loss_bc),
            loss_ic=np.array(curve_loss_ic),
            hessian_trace=np.array(curve_hessian_trace),
            hessian_max_eig=np.array(curve_hessian_max_eig),
            hessian_res_trace=np.array(curve_hessian_res_trace),
            hessian_res_max_eig=np.array(curve_hessian_res_max_eig),
            hessian_bc_trace=np.array(curve_hessian_bc_trace),
            hessian_bc_max_eig=np.array(curve_hessian_bc_max_eig),
            hessian_ic_trace=np.array(curve_hessian_ic_trace),
            hessian_ic_max_eig=np.array(curve_hessian_ic_max_eig),
        )
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.semilogy(epochs, np.maximum(curve_loss_total, eps), label='total')
        ax.semilogy(epochs, np.maximum(curve_loss_res, eps), label='pde (res)')
        ax.semilogy(epochs, np.maximum(curve_loss_bc, eps), label='bc')
        ax.semilogy(epochs, np.maximum(curve_loss_ic, eps), label='ic')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (log scale)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.savefig(os.path.join(folder, "training_curves_loss_log.pdf"), bbox_inches='tight')
        plt.close(fig)
        # Hessian trace / max-eig plots: only if data was actually recorded
        if len(curve_hessian_trace) == len(curve_epochs) and len(curve_hessian_trace) > 0:
            fig, ax = plt.subplots(1, 1, figsize=(8, 5))
            ax.semilogy(epochs, np.maximum(curve_hessian_trace, eps), label='total')
            ax.semilogy(epochs, np.maximum(curve_hessian_res_trace, eps), label='pde (res)')
            ax.semilogy(epochs, np.maximum(curve_hessian_bc_trace, eps), label='bc')
            ax.semilogy(epochs, np.maximum(curve_hessian_ic_trace, eps), label='ic')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Hessian trace (log scale)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.savefig(os.path.join(folder, "training_curves_hessian_trace_log.pdf"), bbox_inches='tight')
            plt.close(fig)
            fig, ax = plt.subplots(1, 1, figsize=(8, 5))
            ax.semilogy(epochs, np.maximum(curve_hessian_max_eig, eps), label='total')
            ax.semilogy(epochs, np.maximum(curve_hessian_res_max_eig, eps), label='pde (res)')
            ax.semilogy(epochs, np.maximum(curve_hessian_bc_max_eig, eps), label='bc')
            ax.semilogy(epochs, np.maximum(curve_hessian_ic_max_eig, eps), label='ic')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Hessian max eigenvalue (log scale)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.savefig(os.path.join(folder, "training_curves_hessian_max_eig_log.pdf"), bbox_inches='tight')
            plt.close(fig)
        print("Training log curves saved to %s" % folder)

    os.makedirs(os.path.dirname(record_path), exist_ok=True)
    os.makedirs(os.path.dirname(density_path), exist_ok=True)
    np.save(metric_file, metrics)
    np.save(record_path, record)
    # Save spectral density for all loss components (each: list of runs, flatten for storage)
    def _flatten_density(eigen_list_full, weight_list_full):
        e = np.concatenate([np.asarray(r).flatten() for r in eigen_list_full])
        w = np.concatenate([np.asarray(r).flatten() for r in weight_list_full])
        return e, w
    density_save = {}
    for comp_name, (de, dw) in density_by_comp.items():
        ee, ww = _flatten_density(de, dw)
        density_save[f'eigen_{comp_name}'] = ee
        density_save[f'weight_{comp_name}'] = ww
    np.savez(density_path, **density_save)
