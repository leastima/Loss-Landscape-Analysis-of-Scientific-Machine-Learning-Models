#!/usr/bin/env python3
"""
Train convection PINN with upstream SOAP vendored in ``src/soap.py``,
no Hessian / overlap — only train + test L² relative error.

Example (defaults: β=30, nf=5000, w=64, seed=0, 10k SOAP steps):

    python run_official_soap_conv_cell.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.models import PINN
from src.soap import SOAP
from src.train_utils import (
    get_data,
    get_pde,
    get_ref_solutions,
    init_weights,
    l2_relative_error,
    parse_params_list,
    predict,
    set_random_seed,
)


def eval_losses(model, x, t, loss_func):
    model.eval()
    with torch.enable_grad():
        out = predict(x, t, model)
        lr, lb, li = loss_func(x, t, out)
        tot = lr + lb + li
    return (
        float(tot.detach().cpu()),
        float(lr.detach().cpu()),
        float(lb.detach().cpu()),
        float(li.detach().cpu()),
    )


def eval_test_l2re(model, beta, data_params, x_range, t_range, device):
    pde_coefs = parse_params_list(json.dumps({'beta': float(beta)}))
    n_x_tr = int(data_params['x_num'])
    n_t_tr = int(data_params['t_num'])
    n_x_test = int((n_x_tr - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(
        x_range, t_range, n_x_test, n_t_tr, random=False,
        num_res_samples=1, device=device)
    model.eval()
    with torch.no_grad():
        preds = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    tgt = get_ref_solutions('convection', pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(preds, tgt))


def soap_step(model, opt, x, t, loss_func):
    model.train()
    opt.zero_grad()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    (lr + lb + li).backward()
    opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--nf', type=int, default=5000)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data-seed', type=int, default=0)
    ap.add_argument('--steps', type=int, default=10_000)
    ap.add_argument('--log-every', type=int, default=500)
    ap.add_argument('--device', type=str, default='cpu')
    args = ap.parse_args()

    device = args.device
    beta = float(args.beta)
    num_res = int(args.nf)
    width = int(args.width)
    seed = int(args.seed)
    steps = int(args.steps)
    log_every = max(1, int(args.log_every))

    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=width, out_dim=1, num_layer=4).to(device)
    model.apply(init_weights)

    set_random_seed(int(args.data_seed))
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': beta}), 'mse')
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=num_res, device=device)

    # Match ``run_conv_d4_train_overlap_curve`` SOAP hyperparams (upstream defaults otherwise).
    opt = SOAP(
        model.parameters(),
        lr=3e-3,
        weight_decay=0.0,
        precondition_frequency=10,
    )

    print(
        f'[official SOAP] beta={beta} nf={num_res} w={width} seed={seed} '
        f'steps={steps} device={device!r}', flush=True)
    print(f'  soap module: {os.path.join(ROOT, "src", "soap.py")}', flush=True)

    t0 = time.time()
    lt, lp, lb_, li_ = eval_losses(model, x, t, loss_func)
    te = eval_test_l2re(model, beta, data_params, x_range, t_range, device)
    print(f'  step 0  train={lt:.6e} pde={lp:.6e} bc={lb_:.6e} ic={li_:.6e} test_l2re={te:.6e}', flush=True)

    for s in range(1, steps + 1):
        soap_step(model, opt, x, t, loss_func)
        if s % log_every == 0 or s == steps:
            lt, lp, lb_, li_ = eval_losses(model, x, t, loss_func)
            te = eval_test_l2re(model, beta, data_params, x_range, t_range, device)
            print(
                f'  step {s:6d}  train={lt:.6e} pde={lp:.6e} bc={lb_:.6e} ic={li_:.6e} '
                f'test_l2re={te:.6e}  wall={time.time()-t0:.1f}s', flush=True)

    print(f'[done] final test_l2re={te:.6e}  total wall={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
