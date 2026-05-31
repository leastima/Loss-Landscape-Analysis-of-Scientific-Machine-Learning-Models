#!/usr/bin/env python3
"""Load model_pre_alm.pt and run ALM only (skip Adam/LBFGS pretrain)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import PINN
from src.train_utils import (
    alm,
    get_data,
    get_opt,
    get_opt_params,
    get_pde,
    get_ref_solutions,
    l1_relative_error,
    l2_relative_error,
    parse_params_list,
    predict,
    set_random_seed,
)


def _load_training_set(path: str, device: str):
    try:
        data = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        data = torch.load(path, map_location=device)
    x = (data['x_res'], data['x_left'], data['x_upper'], data['x_lower'])
    t = (data['t_res'], data['t_left'], data['t_upper'], data['t_lower'])
    return x, t, data['data_params']


def _rd_paths(save_path: str, pde_params: dict, num_res: int):
    folder = os.path.join(
        save_path,
        'system_reaction_diffusion',
        f'N_f_{num_res}',
        f'nu_{float(pde_params["nu"])}_rho_{float(pde_params["rho"])}',
    )
    dataset_path = os.path.join(
        './dataset',
        'system_reaction_diffusion',
        f'N_f_{num_res}',
        f'nu_{float(pde_params["nu"])}_rho_{float(pde_params["rho"])}',
    )
    return folder, dataset_path


def main():
    ap = argparse.ArgumentParser(description='ALM from saved model_pre_alm.pt')
    ap.add_argument('--pre-alm-path', type=str, required=True,
                    help='Path to model_pre_alm.pt (LBFGS pretrain checkpoint)')
    ap.add_argument('--save-path', type=str, default='output_rd_alm_alm_from_pretrain',
                    help='Output root (same layout as run_experiment)')
    ap.add_argument('--set-idx', type=int, default=3)
    ap.add_argument('--initial-seed', type=int, default=3,
                    help='Only used for output folder naming / metrics tag')
    ap.add_argument('--pde-params', type=str, default='{"nu":2, "rho":15}')
    ap.add_argument('--num-res', type=int, default=500)
    ap.add_argument('--num-x', type=int, default=257)
    ap.add_argument('--num-t', type=int, default=101)
    ap.add_argument('--num-layers', type=int, default=5)
    ap.add_argument('--num-neurons', type=int, default=50)
    ap.add_argument('--loss', type=str, default='mse')
    ap.add_argument('--L', type=float, default=1.0, help='PDE loss weight for reported train loss')
    ap.add_argument('--alm-mu', type=float, default=2.0)
    ap.add_argument('--alm-L', type=float, default=100.0)
    ap.add_argument('--alm-beta', type=float, default=1.05)
    ap.add_argument('--alm-iter', type=int, default=100)
    ap.add_argument('--alm-hc', type=int, default=0b11110)
    ap.add_argument('--alm-weight-decay', type=float, default=0.0)
    ap.add_argument('--opt', type=str, default='lbfgs',
                    help='Optimizer for ALM inner LBFGS steps')
    ap.add_argument('--opt-params', type=str,
                    default='{"max_iter": 10000, "history_size": 50}')
    ap.add_argument('--device', type=str, default='0')
    args = ap.parse_args()

    device = f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu'
    pde_params = parse_params_list(args.pde_params)
    opt_params = get_opt_params(args.opt_params)

    folder_root, dataset_path = _rd_paths(args.save_path, pde_params, args.num_res)
    out_dir = os.path.join(folder_root, f'set_{args.set_idx}', 'alm')
    os.makedirs(out_dir, exist_ok=True)

    train_pt = os.path.join(dataset_path, f'train_{args.set_idx}.pt')
    if not os.path.isfile(train_pt):
        raise FileNotFoundError(
            f'Missing collocation data: {train_pt}. '
            'Run run_experiment once with --new_data for this cell, or copy train_*.pt.'
        )
    if not os.path.isfile(args.pre_alm_path):
        raise FileNotFoundError(f'Missing checkpoint: {args.pre_alm_path}')

    print(f'[alm_from_pretrain] device={device}')
    print(f'[alm_from_pretrain] load weights <- {args.pre_alm_path}')
    print(f'[alm_from_pretrain] train data <- {train_pt}')
    print(f'[alm_from_pretrain] out_dir={out_dir}')
    print(f'[alm_from_pretrain] ALM: L={args.alm_L} beta={args.alm_beta} iter={args.alm_iter} hc={args.alm_hc}')

    x_range, t_range, loss_func, pde_coefs, loss_func_list = get_pde(
        'reaction_diffusion', args.pde_params, args.loss)
    x, t, data_params = _load_training_set(train_pt, device)

    model = PINN(in_dim=2, hidden_dim=args.num_neurons, out_dim=1,
                 num_layer=args.num_layers).to(device)
    state = torch.load(args.pre_alm_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model_loaded_pre_alm.pt'))

    model.train_x = x
    model.train_t = t
    model.loss_func = loss_func
    model.loss_func_list = loss_func_list
    model.opt_name = args.opt
    model.opt_params = opt_params
    model.opt = get_opt(args.opt, opt_params, model.parameters(), model=model)

    alm_obj = alm(
        model, device,
        alm_mu=args.alm_mu,
        alm_L=args.alm_L,
        alm_beta=args.alm_beta,
        alm_iter=int(args.alm_iter),
        alm_hc=args.alm_hc,
        weight_decay=args.alm_weight_decay,
    )

    model.eval()
    loss_res, loss_bc, loss_ic = loss_func(x, t, predict(x, t, model))
    loss_total = args.L * loss_res + loss_bc + loss_ic

    with torch.no_grad():
        pred_train = torch.vstack(predict(x, t, model)).cpu().detach().numpy()
    targets_train = get_ref_solutions('reaction_diffusion', pde_coefs, x, t, data_params)
    train_l1 = l1_relative_error(pred_train, targets_train)
    train_l2 = l2_relative_error(pred_train, targets_train)

    n_x_test = int((args.num_x - 1) / 2) + 1
    x_test, t_test, data_params_test = get_data(
        x_range, t_range, n_x_test, args.num_t, random=False, device=device)
    with torch.no_grad():
        pred_test = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
    targets_test = get_ref_solutions(
        'reaction_diffusion', pde_coefs, x_test, t_test, data_params_test)
    test_l1 = l1_relative_error(pred_test, targets_test)
    test_l2 = l2_relative_error(pred_test, targets_test)

    print('Training loss: %.5e, loss_res: %.5e, loss_bc: %.5e, loss_ic: %.5e' % (
        loss_total.item(), loss_res.item(), loss_bc.item(), loss_ic.item()))
    print('train/l1re: %.5e, train/l2re: %.5e, test/l1re: %.5e, test/l2re: %.5e' % (
        train_l1, train_l2, test_l1, test_l2))
    print(f'[alm] augmented Lagrangian objective (final): {alm_obj:.5e}')

    torch.save(model.state_dict(), os.path.join(out_dir, 'model_after.pt'))
    torch.save(model.state_dict(), os.path.join(out_dir, f'seed_{args.initial_seed}.pt'))

    metrics = {
        'pre_alm_path': os.path.abspath(args.pre_alm_path),
        'alm_augmented_loss_final': float(alm_obj),
        'loss': float(loss_total.item()),
        'loss_res': float(loss_res.item()),
        'loss_bc': float(loss_bc.item()),
        'loss_ic': float(loss_ic.item()),
        'train/l1re': float(train_l1),
        'train/l2re': float(train_l2),
        'test/l1re': float(test_l1),
        'test/l2re': float(test_l2),
        'alm_L': args.alm_L,
        'alm_beta': args.alm_beta,
        'alm_iter': args.alm_iter,
    }
    np.save(os.path.join(out_dir, 'base_metrics.npy'), metrics)
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'[done] metrics -> {out_dir}/metrics.json')


if __name__ == '__main__':
    main()
