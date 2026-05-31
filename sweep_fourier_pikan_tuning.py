#!/usr/bin/env python3
"""
Hyperparameter sweep for ``PINNFourier`` (x-only embed) and ``PIKAN`` on the
same convection β=30 cell as ``tricks_smoke_beta30.py``.

Uses **input normalization** to [-1, 1] for x and t inside a thin wrapper so
RFF frequencies and Chebyshev features match the physical domain scale.

Example::

  python sweep_fourier_pikan_tuning.py --steps 10000 --out-json output/sweep_ff_pikan.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass

import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.models import PINN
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
from src.tricks import PIKAN, PINNFourier

DEVICE = 'cpu'
BETA_TARGET = 30.0
NUM_RES = 5000
WIDTH = 64
NUM_LAYER = 4
MODEL_SEED = 1
DATA_SEED = 0
X_RANGE = (0.0, 2.0 * math.pi)
T_RANGE = (0.0, 1.0)


class NormInputsWrapper(torch.nn.Module):
    """Map physical (x, t) to [-1, 1] before the inner network."""

    def __init__(self, inner: torch.nn.Module):
        super().__init__()
        self.inner = inner
        self.register_buffer('x0', torch.tensor(X_RANGE[0]))
        self.register_buffer('x1', torch.tensor(X_RANGE[1]))
        self.register_buffer('t0', torch.tensor(T_RANGE[0]))
        self.register_buffer('t1', torch.tensor(T_RANGE[1]))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        xn = 2.0 * (x - self.x0) / (self.x1 - self.x0 + 1e-30) - 1.0
        tn = 2.0 * (t - self.t0) / (self.t1 - self.t0 + 1e-30) - 1.0
        return self.inner(xn, tn)


def build_loss_and_data(beta: float):
    set_random_seed(DATA_SEED)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=int(NUM_RES), device=DEVICE)
    return x_range, t_range, loss_func, x, t, data_params


def eval_test_l2re(model, beta, x_train_tpl, t_train_tpl, data_params, x_range, t_range) -> float:
    pde_coefs = parse_params_list(json.dumps({'beta': float(beta)}))
    n_x_tr = int(data_params['x_num'])
    n_t_tr = int(data_params['t_num'])
    n_x_test = int((n_x_tr - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(
        x_range, t_range, n_x_test, n_t_tr, random=False,
        num_res_samples=1, device=DEVICE)
    model.eval()
    with torch.no_grad():
        preds = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    tgt = get_ref_solutions('convection', pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(preds, tgt))


def eval_losses(model, x, t, loss_func):
    model.eval()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    return (
        float((lr + lb + li).detach()),
        float(lr.detach()),
        float(lb.detach()),
        float(li.detach()),
    )


def train_adam(model, x, t, loss_func, *, steps: int, lr: float) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for _ in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        out = predict(x, t, model)
        lr_, lb_, li_ = loss_func(x, t, out)
        (lr_ + lb_ + li_).backward()
        opt.step()
    return time.time() - t0


def make_baseline(wrap_norm: bool) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PINN(in_dim=2, hidden_dim=WIDTH, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    m.apply(init_weights)
    return NormInputsWrapper(m).to(DEVICE) if wrap_norm else m


def make_fourier(
    *,
    mapping_size: int,
    sigmas: tuple[float, ...],
    ff_seed: int,
    wrap_norm: bool,
) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PINNFourier(
        in_dim=2,
        hidden_dim=WIDTH,
        num_layer=NUM_LAYER,
        mapping_size=mapping_size,
        sigmas=sigmas,
        embed_dims=(0,),
        seed=ff_seed,
    ).to(DEVICE)
    return NormInputsWrapper(m).to(DEVICE) if wrap_norm else m


def make_pikan(*, degree: int, wrap_norm: bool) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PIKAN(
        in_dim=2, hidden_dim=WIDTH, num_layer=NUM_LAYER, degree=degree
    ).to(DEVICE)
    return NormInputsWrapper(m).to(DEVICE) if wrap_norm else m


@dataclass
class Row:
    tag: str
    test_l2re: float
    train_loss: float
    loss_pde: float
    loss_bc: float
    loss_ic: float
    wall_s: float
    meta: dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=10_000)
    ap.add_argument('--out-json', type=str,
                    default=os.path.join(ROOT, 'output', 'sweep_ff_pikan_tuning.json'))
    args = ap.parse_args()
    steps = max(1, int(args.steps))

    x_range, t_range, lf, x, t, dp = build_loss_and_data(BETA_TARGET)

    fourier_specs = [
        (64, (1.0, 10.0), 0, 1e-3),
        (96, (1.0, 10.0), 1, 1e-3),
        (64, (0.5, 5.0), 2, 1e-3),
        (96, (5.0, 40.0), 3, 1e-3),
        (128, (2.0, 20.0), 4, 1e-3),
        (64, (1.0, 10.0), 0, 3e-4),
        (96, (10.0, 80.0), 5, 1e-3),
        (64, (1.0, 10.0), 0, 3e-3),
    ]

    job_list: list[dict] = [
        {'tag': 'mlp_baseline_phys', 'kind': 'mlp', 'norm': False, 'lr': 1e-3},
        {'tag': 'mlp_baseline_norm', 'kind': 'mlp', 'norm': True, 'lr': 1e-3},
    ]
    for ms, sig, off, lr in fourier_specs:
        job_list.append({
            'tag': f'fourier_ms{ms}_s{sig[0]:g}-{sig[1]:g}_o{off}_lr{lr:g}',
            'kind': 'fourier',
            'mapping_size': ms,
            'sigmas': sig,
            'ff_off': off,
            'norm': True,
            'lr': lr,
        })
    for deg, lr in [(3, 1e-3), (4, 1e-3), (5, 5e-4), (5, 1e-3), (5, 2e-3), (4, 3e-4)]:
        job_list.append({
            'tag': f'pikan_deg{deg}_lr{lr:g}',
            'kind': 'pikan',
            'degree': deg,
            'norm': True,
            'lr': lr,
        })

    rows: list[Row] = []
    for j in job_list:
        tag = j['tag']
        lr = float(j['lr'])
        print(f'\n[{tag}]  steps={steps}  lr={lr:g}', flush=True)
        if j['kind'] == 'mlp':
            model = make_baseline(wrap_norm=j['norm'])
        elif j['kind'] == 'fourier':
            model = make_fourier(
                mapping_size=int(j['mapping_size']),
                sigmas=tuple(j['sigmas']),
                ff_seed=MODEL_SEED + int(j['ff_off']),
                wrap_norm=j['norm'],
            )
        else:
            model = make_pikan(degree=int(j['degree']), wrap_norm=j['norm'])

        w = train_adam(model, x, t, lf, steps=steps, lr=lr)
        tot, lp, lb_, li_ = eval_losses(model, x, t, lf)
        te = eval_test_l2re(model, BETA_TARGET, x, t, dp, x_range, t_range)
        rows.append(Row(
            tag=tag, test_l2re=te, train_loss=tot,
            loss_pde=lp, loss_bc=lb_, loss_ic=li_, wall_s=w,
            meta={k: v for k, v in j.items() if k != 'tag'},
        ))
        print(f'  → test_l2re={te:.4f}  train={tot:.3e}  wall={w:.1f}s', flush=True)

    rows.sort(key=lambda r: r.test_l2re)
    print('\n=== sorted by test_l2re ===', flush=True)
    for r in rows:
        print(f'{r.test_l2re:.4f}  {r.tag}', flush=True)

    out_path = os.path.abspath(os.path.expanduser(args.out_json))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    def _serialize_row(r: Row) -> dict:
        d = asdict(r)
        m = dict(d['meta'])
        if 'sigmas' in m:
            m['sigmas'] = [float(x) for x in m['sigmas']]
        d['meta'] = m
        return d

    with open(out_path, 'w') as f:
        json.dump({
            'steps': steps,
            'beta': BETA_TARGET,
            'rows': [_serialize_row(r) for r in rows],
        }, f, indent=2)
    print(f'\n[saved] {out_path}', flush=True)


if __name__ == '__main__':
    main()
