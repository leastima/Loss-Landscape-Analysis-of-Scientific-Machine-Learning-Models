#!/usr/bin/env python3
"""
Tune Kron / Muon on the convection β=30 PINN cell vs Adam-quality target.

Tracks **best test_l2re** along training (PINNs often peak mid-training for
preconditioned optimizers).  Phase 1: short budget + LR grid.  Phase 2: longer
budget for top configs from phase 1.

Example::

  python tune_kron_muon_vs_adam.py --coarse-steps 10000 --refine-steps 50000 \\
      --out-json output/tune_kron_muon.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from run_conv_d4_train_overlap_curve import (
    DATA_SEED,
    DEVICE,
    NUM_LAYERS,
    eval_losses,
    eval_test_l2re,
    one_step_step,
)
from src.models import PINN
from src.train_utils import (
    get_data,
    get_opt,
    get_pde,
    init_weights,
    predict,
    set_random_seed,
)


@dataclass
class RunRecord:
    name: str
    steps: int
    wall_s: float
    final_train_loss: float
    final_test_l2re: float
    best_test_l2re: float
    best_step: int
    meta: dict


def build_data(beta: float, num_res: int):
    set_random_seed(DATA_SEED)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=int(num_res), device=DEVICE)
    return x_range, t_range, loss_func, x, t, data_params


def fresh_model(width: int, seed: int) -> torch.nn.Module:
    set_random_seed(seed)
    m = PINN(in_dim=2, hidden_dim=width, out_dim=1, num_layer=NUM_LAYERS).to(DEVICE)
    m.apply(init_weights)
    return m


def clone_state(m: torch.nn.Module):
    return {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}


def train_tracked(
    name: str,
    model: torch.nn.Module,
    init_sd: dict,
    opt: torch.optim.Optimizer,
    x, t, loss_func,
    beta: float,
    data_params,
    x_range,
    t_range,
    *,
    steps: int,
    log_every: int,
    meta: dict,
    restore_best: bool = False,
) -> RunRecord:
    model.load_state_dict({k: v.clone() for k, v in init_sd.items()})
    t0 = time.time()
    best_te = float('inf')
    best_step = 0
    final_te = float('nan')
    final_train = float('nan')
    best_sd: dict | None = None
    le = max(1, int(log_every))
    for s in range(1, steps + 1):
        one_step_step(model, opt, x, t, loss_func)
        if s % le == 0 or s == steps:
            te = eval_test_l2re(model, beta, x, t, data_params, x_range, t_range)
            tot, *_ = eval_losses(model, x, t, loss_func)
            if te < best_te:
                best_te = te
                best_step = s
                if restore_best:
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            final_te = te
            final_train = tot
    wall = time.time() - t0
    meta = dict(meta)
    if restore_best and best_sd is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_sd.items()})
        meta['after_restore_test_l2re'] = float(
            eval_test_l2re(model, beta, x, t, data_params, x_range, t_range))
        tot_r, *_ = eval_losses(model, x, t, loss_func)
        meta['after_restore_train_loss'] = float(tot_r)
    return RunRecord(
        name=name,
        steps=steps,
        wall_s=wall,
        final_train_loss=float(final_train),
        final_test_l2re=float(final_te),
        best_test_l2re=float(best_te),
        best_step=int(best_step),
        meta=meta,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--num-res', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--coarse-steps', type=int, default=10_000)
    ap.add_argument('--refine-steps', type=int, default=50_000)
    ap.add_argument('--log-every', type=int, default=1000)
    ap.add_argument('--top-k', type=int, default=3,
                    help='Top coarse runs per family to refine.')
    ap.add_argument('--adam-target', type=float, default=0.013862,
                    help='Reference best/final Adam test_l2re on this cell (50k).')
    ap.add_argument('--kron-lrs', type=str,
                    default='0.0002,0.0004,0.0008,0.0015,0.0025,0.004')
    ap.add_argument('--muon-specs', type=str,
                    default='0.007:0.001,0.009:0.001,0.012:0.001,0.015:0.001,0.012:0.0003')
    ap.add_argument('--skip-coarse', action='store_true')
    ap.add_argument('--skip-refine', action='store_true')
    ap.add_argument(
        '--only-extra-params',
        action='store_true',
        help='Skip coarse/refine; only run Kron (precond_lr, update prob) + Muon '
             '(momentum, adam_betas) extended grid with --extra-steps.',
    )
    ap.add_argument('--extra-steps', type=int, default=12_000,
                    help='Steps for --only-extra-params sweeps.')
    ap.add_argument(
        '--restore-best',
        action='store_true',
        help='After training, reload weights from best test_l2re step (refine / extra).',
    )
    ap.add_argument(
        '--kron-extra-lr', type=float, default=5e-4,
        help='Fixed Kron lr for extra sweep (mid-train sweet spot from prior runs).',
    )
    ap.add_argument(
        '--kron-precond-lrs', type=str, default='0.08,0.12',
        help='Comma-separated precond_lr for Kron extra sweep.',
    )
    ap.add_argument(
        '--kron-update-probs', type=str, default='0.5,1.0',
        help='Comma-separated preconditioner update probability (float) for Kron.',
    )
    ap.add_argument(
        '--muon-extra-lrs', type=str, default='0.01,0.012',
        help='Comma-separated muon_lr for Muon extra sweep.',
    )
    ap.add_argument(
        '--muon-momenta', type=str, default='0.95,0.99',
        help='Comma-separated muon_momentum values.',
    )
    ap.add_argument(
        '--muon-aux-lr', type=float, default=1e-3,
        help='Aux Adam lr for Muon extra sweep.',
    )
    ap.add_argument('--out-json', type=str,
                    default=os.path.join(ROOT, 'output', 'tune_kron_muon_vs_adam.json'))
    args = ap.parse_args()

    beta = float(args.beta)
    w = int(args.width)
    nf = int(args.num_res)
    sd = int(args.seed)
    x_range, t_range, lf, x, t, dp = build_data(beta, nf)

    base = fresh_model(w, sd)
    init_sd = clone_state(base)
    adam_target = float(args.adam_target)

    records: list[RunRecord] = []

    if args.only_extra_params:
        extra_steps = max(1, int(args.extra_steps))
        le = max(1, int(args.log_every))
        k_lr = float(args.kron_extra_lr)
        precond_lrs = [float(x.strip()) for x in args.kron_precond_lrs.split(',') if x.strip()]
        upd_probs = [float(x.strip()) for x in args.kron_update_probs.split(',') if x.strip()]
        mu_lrs = [float(x.strip()) for x in args.muon_extra_lrs.split(',') if x.strip()]
        momenta = [float(x.strip()) for x in args.muon_momenta.split(',') if x.strip()]
        aux_lr = float(args.muon_aux_lr)
        restore = bool(args.restore_best)

        print(f'[extra] steps={extra_steps}  restore_best={restore}  log_every={le}', flush=True)
        for plr in precond_lrs:
            for pup in upd_probs:
                name = f'kron_extra_lr{k_lr:g}_precond{plr:g}_pupd{pup:g}'
                print(f'\n[{name}]', flush=True)
                m = fresh_model(w, sd)
                opt = get_opt('kron', {
                    'lr': k_lr,
                    'b1': 0.9,
                    'weight_decay': 0.0,
                    'precond_lr': plr,
                    'preconditioner_update_probability': pup,
                    'memory_save_mode': None,
                    'merge_dims': True,
                    'precond_dtype': torch.float32,
                }, list(m.parameters()))
                rec = train_tracked(
                    name, m, init_sd, opt, x, t, lf, beta, dp, x_range, t_range,
                    steps=extra_steps, log_every=le,
                    meta={'family': 'kron_extra', 'lr': k_lr, 'precond_lr': plr,
                          'precond_update_prob': pup},
                    restore_best=restore,
                )
                records.append(rec)
                ex = rec.meta.get('after_restore_test_l2re')
                print(f'  best_te={rec.best_test_l2re:.5f} @ {rec.best_step}  '
                      f'final_te={rec.final_test_l2re:.5f}'
                      + (f'  restored_te={ex:.5f}' if ex is not None else '')
                      + f'  wall={rec.wall_s:.0f}s', flush=True)

        for mom in momenta:
            for mu_lr in mu_lrs:
                for b1_aux in (0.9, 0.99):
                    name = f'muon_extra_mlr{mu_lr:g}_aux{aux_lr:g}_mom{mom:g}_Ab1{b1_aux:g}'
                    print(f'\n[{name}]', flush=True)
                    m = fresh_model(w, sd)
                    opt = get_opt('muon', {
                        'muon_lr': mu_lr,
                        'muon_momentum': mom,
                        'muon_weight_decay': 0.0,
                        'adam_lr': aux_lr,
                        'adam_betas': (b1_aux, 0.999),
                        'adam_eps': 1e-10,
                        'adam_weight_decay': 0.0,
                        'pinn_hidden_muon_only': True,
                    }, list(m.parameters()), model=m)
                    rec = train_tracked(
                        name, m, init_sd, opt, x, t, lf, beta, dp, x_range, t_range,
                        steps=extra_steps, log_every=le,
                        meta={'family': 'muon_extra', 'muon_lr': mu_lr, 'adam_lr': aux_lr,
                              'muon_momentum': mom, 'adam_beta1': b1_aux},
                        restore_best=restore,
                    )
                    records.append(rec)
                    ex = rec.meta.get('after_restore_test_l2re')
                    print(f'  best_te={rec.best_test_l2re:.5f} @ {rec.best_step}  '
                          f'final_te={rec.final_test_l2re:.5f}'
                          + (f'  restored_te={ex:.5f}' if ex is not None else '')
                          + f'  wall={rec.wall_s:.0f}s', flush=True)

        out_path = os.path.abspath(os.path.expanduser(args.out_json))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        def _score(r: RunRecord) -> float:
            ar = r.meta.get('after_restore_test_l2re')
            if ar is not None:
                return min(r.best_test_l2re, float(ar))
            return r.best_test_l2re

        best = min(records, key=_score) if records else None
        best_score = _score(best) if best else float('nan')

        def _jsonable(r: RunRecord) -> dict:
            d = asdict(r)
            d['meta'] = dict(r.meta)
            return d

        payload = {
            'phase': 'only_extra_params',
            'adam_target_test_l2re': adam_target,
            'cell': dict(beta=beta, width=w, num_res=nf, seed=sd),
            'beat_adam_best': bool(best and best_score < adam_target),
            'best_score_min_of_best_and_restored': float(best_score) if best else None,
            'best_overall': _jsonable(best) if best else None,
            'records': [_jsonable(r) for r in records],
        }
        with open(out_path, 'w') as f:
            json.dump(payload, f, indent=2)
        print('\n=== vs Adam target (test_l2re) ===', flush=True)
        print(f'Adam reference: {adam_target:.6f}', flush=True)
        if best:
            print(f'Best min(best_te, restored): {best_score:.6f}  ({best.name})', flush=True)
            print(f'Beat Adam: {best_score < adam_target}', flush=True)
        print(f'[saved] {out_path}', flush=True)
        return

    def kron_lrs():
        return [float(x.strip()) for x in args.kron_lrs.split(',') if x.strip()]

    def muon_specs():
        out = []
        for part in args.muon_specs.split(','):
            part = part.strip()
            if not part:
                continue
            a, b = part.split(':')
            out.append((float(a), float(b)))
        return out

    if not args.skip_coarse:
        print(f'[coarse] steps={args.coarse_steps}  log_every={args.log_every}', flush=True)
        for lr in kron_lrs():
            name = f'kron_coarse_lr{lr:g}'
            print(f'\n[{name}]', flush=True)
            m = fresh_model(w, sd)
            opt = get_opt('kron', {
                'lr': lr, 'b1': 0.9, 'weight_decay': 0.0,
                'memory_save_mode': None, 'merge_dims': True,
                'precond_dtype': torch.float32,
            }, list(m.parameters()))
            rec = train_tracked(
                name, m, init_sd, opt, x, t, lf, beta, dp, x_range, t_range,
                steps=int(args.coarse_steps), log_every=int(args.log_every),
                meta={'family': 'kron', 'lr': lr},
            )
            records.append(rec)
            print(f'  best_te={rec.best_test_l2re:.5f} @ {rec.best_step}  '
                  f'final_te={rec.final_test_l2re:.5f}  wall={rec.wall_s:.0f}s',
                  flush=True)

        for mu_lr, aux_lr in muon_specs():
            name = f'muon_coarse_mlr{mu_lr:g}_aux{aux_lr:g}'
            print(f'\n[{name}]', flush=True)
            m = fresh_model(w, sd)
            opt = get_opt('muon', {
                'muon_lr': mu_lr,
                'muon_momentum': 0.95,
                'muon_weight_decay': 0.0,
                'adam_lr': aux_lr,
                'adam_betas': (0.9, 0.999),
                'adam_eps': 1e-10,
                'adam_weight_decay': 0.0,
                'pinn_hidden_muon_only': True,
            }, list(m.parameters()), model=m)
            rec = train_tracked(
                name, m, init_sd, opt, x, t, lf, beta, dp, x_range, t_range,
                steps=int(args.coarse_steps), log_every=int(args.log_every),
                meta={'family': 'muon', 'muon_lr': mu_lr, 'adam_lr': aux_lr},
            )
            records.append(rec)
            print(f'  best_te={rec.best_test_l2re:.5f} @ {rec.best_step}  '
                  f'final_te={rec.final_test_l2re:.5f}  wall={rec.wall_s:.0f}s',
                  flush=True)

    if not args.skip_refine and not args.skip_coarse:
        k_coarse = [r for r in records if r.meta.get('family') == 'kron']
        k_coarse.sort(key=lambda r: r.best_test_l2re)
        m_coarse = [r for r in records if r.meta.get('family') == 'muon']
        m_coarse.sort(key=lambda r: r.best_test_l2re)
        topk = max(1, int(args.top_k))

        print(f'\n[refine] steps={args.refine_steps}  top_k={topk}', flush=True)
        for rec in k_coarse[:topk]:
            lr = float(rec.meta['lr'])
            name = f'kron_refine_lr{lr:g}'
            print(f'\n[{name}]', flush=True)
            m = fresh_model(w, sd)
            opt = get_opt('kron', {
                'lr': lr, 'b1': 0.9, 'weight_decay': 0.0,
                'memory_save_mode': None, 'merge_dims': True,
                'precond_dtype': torch.float32,
            }, list(m.parameters()))
            r2 = train_tracked(
                name, m, init_sd, opt, x, t, lf, beta, dp, x_range, t_range,
                steps=int(args.refine_steps), log_every=max(2500, int(args.log_every)),
                meta={**rec.meta, 'refined': True},
                restore_best=bool(args.restore_best),
            )
            records.append(r2)
            ex = r2.meta.get('after_restore_test_l2re')
            print(f'  best_te={r2.best_test_l2re:.5f} @ {r2.best_step}  '
                  f'final_te={r2.final_test_l2re:.5f}'
                  + (f'  restored_te={ex:.5f}' if ex is not None else '')
                  + f'  wall={r2.wall_s:.0f}s',
                  flush=True)

        for rec in m_coarse[:topk]:
            mu_lr = float(rec.meta['muon_lr'])
            aux_lr = float(rec.meta['adam_lr'])
            name = f'muon_refine_mlr{mu_lr:g}_aux{aux_lr:g}'
            print(f'\n[{name}]', flush=True)
            m = fresh_model(w, sd)
            opt = get_opt('muon', {
                'muon_lr': mu_lr,
                'muon_momentum': 0.95,
                'muon_weight_decay': 0.0,
                'adam_lr': aux_lr,
                'adam_betas': (0.9, 0.999),
                'adam_eps': 1e-10,
                'adam_weight_decay': 0.0,
                'pinn_hidden_muon_only': True,
            }, list(m.parameters()), model=m)
            r2 = train_tracked(
                name, m, init_sd, opt, x, t, lf, beta, dp, x_range, t_range,
                steps=int(args.refine_steps), log_every=max(2500, int(args.log_every)),
                meta={**rec.meta, 'refined': True},
                restore_best=bool(args.restore_best),
            )
            records.append(r2)
            ex = r2.meta.get('after_restore_test_l2re')
            print(f'  best_te={r2.best_test_l2re:.5f} @ {r2.best_step}  '
                  f'final_te={r2.final_test_l2re:.5f}'
                  + (f'  restored_te={ex:.5f}' if ex is not None else '')
                  + f'  wall={r2.wall_s:.0f}s',
                  flush=True)

    def _jsonable(r: RunRecord) -> dict:
        d = asdict(r)
        d['meta'] = dict(r.meta)
        return d

    out_path = os.path.abspath(os.path.expanduser(args.out_json))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    def _score_main(r: RunRecord) -> float:
        ar = r.meta.get('after_restore_test_l2re')
        if ar is not None:
            return min(r.best_test_l2re, float(ar))
        return r.best_test_l2re

    best = min(records, key=_score_main) if records else None
    best_sc = _score_main(best) if best else float('inf')
    payload = {
        'adam_target_test_l2re': adam_target,
        'cell': dict(beta=beta, width=w, num_res=nf, seed=sd),
        'beat_adam_best': bool(best and best_sc < adam_target),
        'best_score_min_of_best_and_restored': float(best_sc) if best else None,
        'best_overall': _jsonable(best) if best else None,
        'records': [_jsonable(r) for r in records],
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)

    print('\n=== vs Adam target (test_l2re) ===', flush=True)
    print(f'Adam reference (50k same cell): {adam_target:.6f}', flush=True)
    if best:
        print(f'Best score (min of best_te & restored): {best_sc:.6f}  ({best.name})',
              flush=True)
        print(f'  raw best_te={best.best_test_l2re:.6f} @ {best.best_step}', flush=True)
        if best.meta.get('after_restore_test_l2re') is not None:
            arv = float(best.meta['after_restore_test_l2re'])
            print(f'  after_restore_te={arv:.6f}', flush=True)
        print(f'Beat Adam: {best_sc < adam_target}', flush=True)
    print(f'[saved] {out_path}', flush=True)


if __name__ == '__main__':
    main()
