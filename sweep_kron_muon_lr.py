#!/usr/bin/env python3
"""
LR sweep for Kron and Muon on the convection PINN setup.

Reuses the data/model construction and eval helpers from
``run_conv_d4_train_overlap_curve.py``. Skips the expensive Hessian probes —
this script only logs ``train_loss`` and ``test_l2re`` along training, so each
run is much cheaper than a full midcurve run.

Default cell: β=30, n_f=5000, width=64, seed=1 (matches the midcurve setup).

Examples
--------
  ./.venv/bin/python sweep_kron_muon_lr.py                 # default grid, default cell
  ./.venv/bin/python sweep_kron_muon_lr.py --steps 3000    # shorter
  ./.venv/bin/python sweep_kron_muon_lr.py \\
      --kron-lrs 1e-3,3e-3,1e-2,3e-2 \\
      --muon-lrs 0.002,0.005,0.01,0.02,0.05 \\
      --muon-aux-lrs 3e-4,1e-3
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

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.models import PINN
from src.train_utils import (
    get_data,
    get_opt,
    get_pde,
    init_weights,
    predict,
    set_random_seed,
)
from run_conv_d4_train_overlap_curve import eval_losses, eval_test_l2re

NUM_LAYERS = 4
DEVICE = 'cpu'
DATA_SEED = 0


def make_setup(beta: float, num_res: int, width: int, seed: int):
    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=width, out_dim=1, num_layer=NUM_LAYERS).to(DEVICE)
    model.apply(init_weights)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    set_random_seed(DATA_SEED)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse'
    )
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=int(num_res), device=DEVICE,
    )
    return model, init_sd, loss_func, x, t, data_params, x_range, t_range


def reset_model(model, init_sd):
    model.load_state_dict({k: v.clone() for k, v in init_sd.items()})


def step_once(model, opt, x, t, loss_func):
    model.train()
    opt.zero_grad()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    (lr + lb + li).backward()
    opt.step()


def make_kron_kwargs(lr: float, b1: float = 0.9) -> dict:
    return dict(
        lr=float(lr),
        b1=float(b1),
        weight_decay=0.0,
        memory_save_mode=None,
        merge_dims=True,
        precond_dtype=torch.float32,
    )


def make_muon_kwargs(
    muon_lr: float,
    momentum: float = 0.95,
    aux_lr: float = 1e-3,
) -> dict:
    return dict(
        muon_lr=float(muon_lr),
        muon_momentum=float(momentum),
        muon_weight_decay=0.0,
        muon_ns_steps=10,
        adam_lr=float(aux_lr),
        adam_betas=(0.9, 0.999),
        adam_eps=1e-10,
        adam_weight_decay=0.0,
        pinn_hidden_muon_only=True,
    )


def run_one(
    opt_name: str,
    opt_kwargs: dict,
    setup,
    beta: float,
    steps: int,
    log_every: int,
) -> dict:
    model, init_sd, loss_func, x, t, data_params, x_range, t_range = setup
    reset_model(model, init_sd)
    opt = get_opt(opt_name, opt_kwargs, list(model.parameters()), model=model)

    history = {'step': [], 'train_loss': [], 'test_l2re': []}

    def log(s: int):
        lt, *_ = eval_losses(model, x, t, loss_func)
        te = eval_test_l2re(model, beta, x, t, data_params, x_range, t_range)
        history['step'].append(int(s))
        history['train_loss'].append(float(lt))
        history['test_l2re'].append(float(te))

    log(0)
    t0 = time.time()
    nan_step = -1
    for s in range(1, steps + 1):
        step_once(model, opt, x, t, loss_func)
        if s % log_every == 0 or s == steps:
            log(s)
            if not np.isfinite(history['train_loss'][-1]):
                nan_step = s
                break
    history['wall_s'] = float(time.time() - t0)
    history['nan_step'] = int(nan_step)
    history['final_train_loss'] = float(history['train_loss'][-1])
    history['final_test_l2re'] = float(history['test_l2re'][-1])
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--num-res', type=int, default=5000)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--steps', type=int, default=5000,
                    help='Train steps for each (opt, lr) cell (no Hessian).')
    ap.add_argument('--log-every', type=int, default=250,
                    help='Log train_loss / test_l2re every N steps.')
    ap.add_argument(
        '--kron-lrs', type=str, default='1e-3,3e-3,1e-2,3e-2',
        help='Comma-separated LR list for Kron.',
    )
    ap.add_argument(
        '--muon-lrs', type=str, default='0.002,0.005,0.01,0.02,0.03,0.05',
        help='Comma-separated muon_lr list for Muon (hidden linear weights only).',
    )
    ap.add_argument(
        '--muon-aux-lr', type=float, default=1e-3,
        help='Default auxiliary Adam lr when --muon-aux-lrs is not set.',
    )
    ap.add_argument(
        '--muon-aux-lrs', type=str, default='',
        help='Optional comma-separated aux Adam lrs; if set, runs every (muon_lr × aux_lr) pair.',
    )
    ap.add_argument(
        '--muon-momentum', type=float, default=0.95,
        help='Muon momentum coefficient.',
    )
    ap.add_argument(
        '--out-dir', type=str,
        default=os.path.join(ROOT, 'output', 'lr_sweep_kronmuon'),
    )
    ap.add_argument(
        '--tag', type=str, default='',
        help='Optional suffix for output filenames.',
    )
    args = ap.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    os.makedirs(out_dir, exist_ok=True)

    cell_tag = (
        f'beta{args.beta:g}_nf{args.num_res}_w{args.width}_seed{args.seed}'
        + (f'_{args.tag}' if args.tag else '')
    )
    print(f'[sweep] cell={cell_tag}  steps={args.steps}  log_every={args.log_every}',
          flush=True)

    setup = make_setup(args.beta, args.num_res, args.width, args.seed)

    kron_lrs = [float(x.strip()) for x in args.kron_lrs.split(',') if x.strip()]
    muon_lrs = [float(x.strip()) for x in args.muon_lrs.split(',') if x.strip()]
    aux_lr_list = [float(x.strip()) for x in args.muon_aux_lrs.split(',') if x.strip()]
    if not aux_lr_list:
        aux_lr_list = [float(args.muon_aux_lr)]

    runs: list[dict] = []

    for lr in kron_lrs:
        tag = f'kron  lr={lr:g}'
        print(f'[sweep] start  {tag}', flush=True)
        h = run_one('kron', make_kron_kwargs(lr), setup, args.beta, args.steps, args.log_every)
        runs.append(dict(opt='kron', lr=lr, **h))
        print(
            f'[sweep] done   {tag}  train={h["final_train_loss"]:.3e}  '
            f'test={h["final_test_l2re"]:.3e}  wall={h["wall_s"]:.0f}s'
            + (f'  NaN@{h["nan_step"]}' if h['nan_step'] > 0 else ''),
            flush=True,
        )

    for aux_lr in aux_lr_list:
        for lr in muon_lrs:
            tag = (f'muon  muon_lr={lr:g}  aux_lr={aux_lr:g}  '
                   f'momentum={args.muon_momentum:g}')
            print(f'[sweep] start  {tag}', flush=True)
            h = run_one(
                'muon',
                make_muon_kwargs(lr, momentum=args.muon_momentum, aux_lr=aux_lr),
                setup, args.beta, args.steps, args.log_every,
            )
            runs.append(dict(opt='muon', lr=lr,
                             aux_lr=float(aux_lr),
                             momentum=float(args.muon_momentum),
                             **h))
            print(
                f'[sweep] done   {tag}  train={h["final_train_loss"]:.3e}  '
                f'test={h["final_test_l2re"]:.3e}  wall={h["wall_s"]:.0f}s'
                + (f'  NaN@{h["nan_step"]}' if h['nan_step'] > 0 else ''),
                flush=True,
            )

    json_path = os.path.join(out_dir, f'results_{cell_tag}.json')
    with open(json_path, 'w') as f:
        json.dump(
            {
                'cell': dict(beta=args.beta, num_res=args.num_res,
                             width=args.width, seed=args.seed,
                             steps=args.steps, log_every=args.log_every),
                'runs': runs,
            },
            f, indent=2,
        )
    print(f'[sweep] saved → {json_path}', flush=True)

    _plot_curves(runs, out_dir, cell_tag, args.steps)
    _plot_summary_bar(runs, out_dir, cell_tag)
    _print_table(runs)


def _plot_curves(runs, out_dir, cell_tag, steps):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), sharex=True)

    muon_aux_vals = {r.get('aux_lr') for r in runs if r['opt'] == 'muon'}
    multi_muon_aux = len(muon_aux_vals) > 1

    def _plot_block(ax_loss, ax_te, opt_name: str, color_map):
        any_drawn = False
        for r in runs:
            if r['opt'] != opt_name:
                continue
            xs = np.asarray(r['step'], dtype=np.float64)
            yl = np.asarray(r['train_loss'], dtype=np.float64)
            yt = np.asarray(r['test_l2re'], dtype=np.float64)
            if opt_name == 'muon' and multi_muon_aux:
                lab = f'μlr={r["lr"]:g} aux={r["aux_lr"]:g}'
            elif opt_name == 'muon':
                lab = f'μlr={r["lr"]:g}'
            else:
                lab = f'lr={r["lr"]:g}'
            ax_loss.plot(xs, np.maximum(yl, 1e-20), label=lab,
                         lw=1.4, marker='o', ms=2.5,
                         color=color_map(r['lr']))
            ax_te.plot(xs, np.maximum(yt, 1e-20), label=lab,
                       lw=1.4, marker='o', ms=2.5,
                       color=color_map(r['lr']))
            any_drawn = True
        for ax in (ax_loss, ax_te):
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
        ax_loss.set_title(f'{opt_name.upper()}  train loss')
        ax_te.set_title(f'{opt_name.upper()}  test L² rel. err.')
        if any_drawn:
            ax_loss.legend(fontsize=8, ncol=1)
            ax_te.legend(fontsize=8, ncol=1)

    kron_lrs = sorted({r['lr'] for r in runs if r['opt'] == 'kron'})
    muon_lrs = sorted({r['lr'] for r in runs if r['opt'] == 'muon'})

    def cmap_factory(lrs):
        if not lrs:
            return lambda v: 'C0'
        cmap = plt.cm.viridis(np.linspace(0.05, 0.9, len(lrs)))
        idx = {lr: i for i, lr in enumerate(lrs)}
        return lambda v: cmap[idx[v]]

    _plot_block(axes[0][0], axes[0][1], 'kron', cmap_factory(kron_lrs))
    _plot_block(axes[1][0], axes[1][1], 'muon', cmap_factory(muon_lrs))
    for ax in axes[-1]:
        ax.set_xlabel('train step')
    fig.suptitle(f'LR sweep — {cell_tag}  (steps={steps})', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(out_dir, f'curves_{cell_tag}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'[sweep] saved → {out}', flush=True)


def _plot_summary_bar(runs, out_dir, cell_tag):
    by_opt: dict[str, list] = {'kron': [], 'muon': []}
    for r in runs:
        if r['opt'] == 'kron':
            by_opt['kron'].append((r['lr'], r['final_train_loss'], r['final_test_l2re']))
        elif r['opt'] == 'muon':
            by_opt['muon'].append(
                (r['lr'], r.get('aux_lr', float('nan')),
                 r['final_train_loss'], r['final_test_l2re']))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for j, (name, items) in enumerate(by_opt.items()):
        if not items:
            axes[j].set_visible(False)
            continue
        if name == 'muon':
            items = sorted(items, key=lambda z: (z[1], z[0]))
            labels = [f'{lr:g}\naux{a:g}' for lr, a, *_ in items]
        else:
            items = sorted(items, key=lambda z: z[0])
            labels = [f'{lr:g}' for lr, *_ in items]
        if name == 'muon':
            train_vals = np.asarray([t for *_, t, __ in items], dtype=np.float64)
            test_vals = np.asarray([te for *_, te in items], dtype=np.float64)
        else:
            train_vals = np.asarray([t for _, t, __ in items], dtype=np.float64)
            test_vals = np.asarray([te for *_, te in items], dtype=np.float64)
        x = np.arange(len(items))
        ax = axes[j]
        ax.bar(x - 0.2, np.maximum(train_vals, 1e-20), width=0.4,
               label='final train loss', color='C0')
        ax.bar(x + 0.2, np.maximum(test_vals, 1e-20), width=0.4,
               label='final test L² rel. err.', color='C3')
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel('lr')
        ax.set_title(f'{name.upper()}  end metrics')
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'LR sweep summary — {cell_tag}', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(out_dir, f'summary_{cell_tag}.png')
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f'[sweep] saved → {out}', flush=True)


def _print_table(runs):
    print('\n=== summary (sorted by final test_l2re per optimizer) ===')
    for opt_name in ('kron', 'muon'):
        sub = [r for r in runs if r['opt'] == opt_name]
        if not sub:
            continue
        sub_sorted = sorted(sub, key=lambda r: (np.isnan(r['final_test_l2re']),
                                                r['final_test_l2re']))
        print(f'\n{opt_name.upper()}')
        if opt_name == 'muon' and len({r.get('aux_lr') for r in sub}) > 1:
            print(f'  {"μ_lr":>10s}  {"aux_lr":>10s}  {"train_loss":>12s}  '
                  f'{"test_l2re":>12s}  {"wall_s":>8s}')
            for r in sub_sorted:
                print(f'  {r["lr"]:>10.3g}  {r.get("aux_lr", float("nan")):>10.3g}  '
                      f'{r["final_train_loss"]:>12.3e}  {r["final_test_l2re"]:>12.3e}  '
                      f'{r["wall_s"]:>8.0f}'
                      + ('  NaN' if r['nan_step'] > 0 else ''))
        else:
            print(f'  {"lr":>10s}  {"train_loss":>12s}  {"test_l2re":>12s}  {"wall_s":>8s}')
            for r in sub_sorted:
                print(f'  {r["lr"]:>10.3g}  {r["final_train_loss"]:>12.3e}  '
                      f'{r["final_test_l2re"]:>12.3e}  {r["wall_s"]:>8.0f}'
                      + ('  NaN' if r['nan_step'] > 0 else ''))


if __name__ == '__main__':
    main()
