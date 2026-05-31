#!/usr/bin/env python3
"""
tricks_smoke_beta30.py
======================
Smoke test for four PINN "tricks" on the same setup as
``output/exp_conv_d4_midcurve/convection_beta_30.0_nf5000_w64_d4_seed1``
(convection β=30, num_res=5000, width=64, depth=4, DATA_SEED=0, model_seed=1).

We fix a common Adam(``--steps``) backbone for every variant and report
**final** ``train_loss`` (per component) and ``test_l2re``.  This is meant to
verify that each trick is **wired correctly** and gives *some* improvement
over the vanilla MLP at the same compute, *not* to win against the full
Adam(40k) reference.

Variants
--------
- ``baseline`` : vanilla MLP + Adam (mirrors existing repo pipeline)
- ``fourier`` : multi-scale Gaussian FF + MLP backbone
- ``pikan``   : Chebyshev-KAN backbone (degree=5 by default)
- ``lr_anneal`` : vanilla MLP + cosine-LR + Wang 2021 grad-stat reweighting
- ``curriculum`` : vanilla MLP, β warm-up [5..30] (equal Adam budget per segment)

Usage
-----
  python tricks_smoke_beta30.py                       # all 5, 10k Adam each
  python tricks_smoke_beta30.py --variants baseline pikan
  python tricks_smoke_beta30.py --steps 5000          # quicker
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
from torch.optim import LBFGS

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
from src.tricks import (
    GradStatWeights,
    PIKAN,
    PINNFourier,
    beta_curriculum_schedule,
    cosine_lr,
)

# LBFGS hyperparams matched to ``run_conv_d4_train_overlap_curve.py``.
LBFGS_LR        = 1.0
LBFGS_HIST      = 100
LBFGS_OUTER_ROUNDS_DEF = 200
LBFGS_MAX_ITER_DEF     = 50


# ── shared experimental constants (match midcurve cell exactly) ──────────────
DEVICE        = 'cpu'
BETA_TARGET   = 30.0
NUM_RES       = 5000
WIDTH         = 64
NUM_LAYER     = 4
MODEL_SEED    = 1
DATA_SEED     = 0
ADAM_LR_DEF   = 1e-3
DEFAULT_STEPS = 10_000
LOSS_LOG_EVERY_DEF = 500


# ── data helper (identical convention to run_conv_d4_train_overlap_curve.py) ─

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


def eval_losses(model, x, t, loss_func) -> tuple[float, float, float, float]:
    model.eval()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    return (
        float((lr + lb + li).detach()),
        float(lr.detach()),
        float(lb.detach()),
        float(li.detach()),
    )


# ── model factories (with the same model_seed for fair comparison) ──────────

def _seeded_init(model_factory, model_seed: int):
    set_random_seed(model_seed)
    model = model_factory().to(DEVICE)
    return model


def make_baseline_mlp() -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PINN(in_dim=2, hidden_dim=WIDTH, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    m.apply(init_weights)
    return m


def make_fourier_mlp(mapping_size: int = 64,
                     sigmas: tuple[float, ...] = (1.0, 10.0),
                     embed_dims: tuple[int, ...] = (0, 1)) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PINNFourier(in_dim=2, hidden_dim=WIDTH, num_layer=NUM_LAYER,
                    mapping_size=mapping_size, sigmas=sigmas,
                    embed_dims=embed_dims, seed=MODEL_SEED).to(DEVICE)
    return m


def make_pikan(degree: int = 5) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    return PIKAN(in_dim=2, hidden_dim=WIDTH, num_layer=NUM_LAYER,
                 degree=degree).to(DEVICE)


# ── trainers ─────────────────────────────────────────────────────────────────


def _set_lr(opt, lr: float):
    for g in opt.param_groups:
        g['lr'] = lr


def train_adam_plain(model, x, t, loss_func, *,
                     steps: int, lr: float, log_every: int) -> dict:
    """Plain Adam, equal weights across (PDE, BC, IC).  Used by:
    ``baseline``, ``fourier``, ``pikan``, ``curriculum`` (per-segment)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for s in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        out = predict(x, t, model)
        lr_, lb_, li_ = loss_func(x, t, out)
        loss = lr_ + lb_ + li_
        loss.backward()
        opt.step()
        if log_every > 0 and (s % log_every == 0 or s == steps):
            print(f'    step {s:>5d}/{steps}  '
                  f'L_tot={loss.detach().item():.3e}  L_pde={lr_.detach().item():.3e}  '
                  f'L_bc={lb_.detach().item():.3e}  L_ic={li_.detach().item():.3e}',
                  flush=True)
    return {'wall_s': time.time() - t0}


def train_adam_lr_anneal_gradstat(model, x, t, loss_func, *,
                                  steps: int, lr0: float, log_every: int,
                                  reweight_every: int = 100,
                                  ema: float = 0.9) -> dict:
    """Cosine-LR + Wang 2021 gradient-statistics weight update."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr0)
    rw = GradStatWeights(ema=ema, mode='mean_mean', w_min=1e-2, w_max=1e3)
    t0 = time.time()
    w_bc = w_ic = 1.0
    for s in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        out = predict(x, t, model)
        lr_, lb_, li_ = loss_func(x, t, out)

        _set_lr(opt, cosine_lr(s, steps, lr0))

        if reweight_every > 0 and (s % reweight_every == 0 or s == 1):
            ws = rw.update(params, {'pde': lr_, 'bc': lb_, 'ic': li_}, anchor='pde')
            w_bc = float(ws.get('bc', w_bc))
            w_ic = float(ws.get('ic', w_ic))

        loss = lr_ + w_bc * lb_ + w_ic * li_
        loss.backward()
        opt.step()

        if log_every > 0 and (s % log_every == 0 or s == steps):
            print(f'    step {s:>5d}/{steps}  L_tot={loss.detach().item():.3e}  '
                  f'L_pde={lr_.detach().item():.3e}  L_bc={lb_.detach().item():.3e}  '
                  f'L_ic={li_.detach().item():.3e}  '
                  f'w_bc={w_bc:.2e}  w_ic={w_ic:.2e}  lr={opt.param_groups[0]["lr"]:.2e}',
                  flush=True)
    return {'wall_s': time.time() - t0, 'final_w_bc': w_bc, 'final_w_ic': w_ic}


def train_adam_curriculum_beta(model, *, steps: int, lr: float, log_every: int,
                               delta: float | None = 0.1,
                               segments: int | None = None) -> dict:
    """β warm-up: train on rising β grid, equal Adam budget per segment.

    Use either ``delta`` (segment width) or ``segments`` (count); ``delta``
    wins when both are set.  Default ``delta=0.1`` ⇒ 300 segments for β=30.
    """
    schedule = beta_curriculum_schedule(BETA_TARGET, segments=segments, delta=delta)
    per_seg = max(steps // len(schedule), 1)
    print(f'  [curriculum] {len(schedule)} β segments (last={schedule[-1]}, '
          f'first few={schedule[:5]}), ~{per_seg} Adam steps / segment',
          flush=True)
    t0 = time.time()
    last_data = None
    # With many short segments, only log at segment boundary.
    log_per_seg = max(1, per_seg) if per_seg <= log_every else log_every
    quiet = len(schedule) > 30
    for j, b in enumerate(schedule):
        x_range, t_range, lf_b, x_b, t_b, dp_b = build_loss_and_data(b)
        last_data = (x_range, t_range, lf_b, x_b, t_b, dp_b)
        # Only print every Nth segment when there are many.
        every = max(1, len(schedule) // 20)
        if not quiet or (j % every == 0) or (j + 1 == len(schedule)):
            print(f'  [curriculum] segment {j+1}/{len(schedule)}  β={b}', flush=True)
        train_adam_plain(model, x_b, t_b, lf_b,
                         steps=per_seg, lr=lr,
                         log_every=0 if quiet else log_per_seg)
    return {'wall_s': time.time() - t0, 'last_data': last_data,
            'beta_schedule_first5': schedule[:5],
            'beta_schedule_last5': schedule[-5:],
            'n_segments': len(schedule),
            'steps_per_segment': per_seg}


def train_lbfgs_chase(model, x, t, loss_func, *,
                      outer_rounds: int, max_iter: int,
                      log_every: int) -> dict:
    """Adam→LBFGS chase: ``outer_rounds`` calls to ``LBFGS.step(closure)`` with
    strong-Wolfe line search, mirroring ``run_conv_d4_train_overlap_curve.py``.
    """
    if outer_rounds <= 0:
        return {'wall_s': 0.0, 'lbfgs_outer': 0, 'lbfgs_max_iter': max_iter}
    opt = LBFGS(model.parameters(), lr=LBFGS_LR, max_iter=int(max_iter),
                history_size=LBFGS_HIST, line_search_fn='strong_wolfe')
    t0 = time.time()
    for r in range(1, outer_rounds + 1):
        model.train()

        def closure():
            opt.zero_grad()
            out = predict(x, t, model)
            lr_, lb_, li_ = loss_func(x, t, out)
            loss = lr_ + lb_ + li_
            loss.backward()
            return loss

        opt.step(closure)

        if log_every > 0 and (r % log_every == 0 or r == outer_rounds):
            # Note: ``loss_func`` does ``autograd.grad`` for u_x / u_t — must NOT
            # be called inside ``torch.no_grad()``.
            tot, l_pde, l_bc, l_ic = eval_losses(model, x, t, loss_func)
            print(f'    LBFGS round {r:>4d}/{outer_rounds}  '
                  f'L_tot={tot:.3e}  L_pde={l_pde:.3e}  '
                  f'L_bc={l_bc:.3e}  L_ic={l_ic:.3e}',
                  flush=True)
    return {'wall_s': time.time() - t0,
            'lbfgs_outer': int(outer_rounds),
            'lbfgs_max_iter': int(max_iter)}


# ── single variant runner ───────────────────────────────────────────────────


@dataclass
class VariantResult:
    name: str
    backbone: str
    steps: int
    train_loss_total: float = 0.0
    loss_pde: float = 0.0
    loss_bc: float = 0.0
    loss_ic: float = 0.0
    test_l2re: float = float('nan')
    wall_s: float = 0.0
    # Optional: post-LBFGS metrics, present when ``lbfgs_outer > 0``.
    train_loss_total_lbfgs: float | None = None
    loss_pde_lbfgs: float | None = None
    loss_bc_lbfgs: float | None = None
    loss_ic_lbfgs: float | None = None
    test_l2re_lbfgs: float | None = None
    lbfgs_wall_s: float = 0.0
    extra: dict = field(default_factory=dict)


def run_variant(name: str, *, steps: int, lr: float, log_every: int,
                lbfgs_rounds: int = 0, lbfgs_max_iter: int = LBFGS_MAX_ITER_DEF,
                lbfgs_log_every: int = 10,
                curriculum_delta: float | None = 0.1,
                ckpt_dir: str | None = None) -> VariantResult:
    """Runs one variant on the cell's data and returns final-state metrics
    (after Adam, and optionally after a subsequent LBFGS chase)."""
    print(f'\n{"="*70}\n[variant] {name}  (steps={steps}, lr={lr}, '
          f'LBFGS={lbfgs_rounds}x{lbfgs_max_iter})\n{"="*70}', flush=True)

    # Default: training data at target β=30; curriculum overrides this.
    x_range, t_range, lf, x, t, dp = build_loss_and_data(BETA_TARGET)

    if name == 'baseline':
        model = make_baseline_mlp()
        info = train_adam_plain(model, x, t, lf,
                                steps=steps, lr=lr, log_every=log_every)
        backbone = 'PINN-MLP(64x4, tanh)'

    elif name == 'fourier':
        model = make_fourier_mlp(mapping_size=64, sigmas=(1.0, 10.0),
                                 embed_dims=(0, 1))
        info = train_adam_plain(model, x, t, lf,
                                steps=steps, lr=lr, log_every=log_every)
        backbone = 'GaussianFF(σ=1,10; map=64; embed=x,t) + MLP(64x4)'

    elif name == 'fourier_x':
        model = make_fourier_mlp(mapping_size=64, sigmas=(1.0, 10.0),
                                 embed_dims=(0,))
        info = train_adam_plain(model, x, t, lf,
                                steps=steps, lr=lr, log_every=log_every)
        backbone = 'GaussianFF(σ=1,10; map=64; embed=x only) + MLP(64x4)'

    elif name == 'pikan':
        model = make_pikan(degree=5)
        info = train_adam_plain(model, x, t, lf,
                                steps=steps, lr=lr, log_every=log_every)
        backbone = 'ChebyKAN(64x4, deg=5)'

    elif name == 'lr_anneal':
        model = make_baseline_mlp()
        info = train_adam_lr_anneal_gradstat(
            model, x, t, lf, steps=steps, lr0=lr, log_every=log_every,
            reweight_every=100, ema=0.9)
        backbone = 'PINN-MLP(64x4) + cosineLR + Wang21 grad-stat weights'

    elif name == 'curriculum':
        model = make_baseline_mlp()
        info = train_adam_curriculum_beta(
            model, steps=steps, lr=lr, log_every=log_every,
            delta=curriculum_delta)
        x_range, t_range, lf, x, t, dp = build_loss_and_data(BETA_TARGET)
        backbone = (f'PINN-MLP(64x4) + β warm-up '
                    f'(δ={curriculum_delta}, {info["n_segments"]} segments)')

    else:
        raise ValueError(f'Unknown variant: {name}')

    L_tot, L_pde, L_bc, L_ic = eval_losses(model, x, t, lf)
    te = eval_test_l2re(model, BETA_TARGET, x, t, dp, x_range, t_range)

    res = VariantResult(
        name=name, backbone=backbone, steps=steps,
        train_loss_total=L_tot, loss_pde=L_pde, loss_bc=L_bc, loss_ic=L_ic,
        test_l2re=te, wall_s=float(info['wall_s']),
        extra={k: v for k, v in info.items()
               if k not in ('wall_s',) and k != 'last_data'},
    )
    print(f'  → after Adam  train={L_tot:.3e}  pde={L_pde:.3e}  bc={L_bc:.3e}  '
          f'ic={L_ic:.3e}  test_l2re={te:.4f}  wall={res.wall_s:.1f}s', flush=True)

    # Persist Adam-end state so a failed LBFGS chase doesn't waste Adam compute.
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'{name}_adam.pt')
        torch.save(model.state_dict(), ckpt_path)
        print(f'  [ckpt] saved Adam-end weights → {ckpt_path}', flush=True)

    if lbfgs_rounds > 0:
        print(f'  [LBFGS chase] {lbfgs_rounds} outer × {lbfgs_max_iter} max_iter '
              f'(line=strong_wolfe, hist={LBFGS_HIST})', flush=True)
        info_lb = train_lbfgs_chase(
            model, x, t, lf,
            outer_rounds=lbfgs_rounds, max_iter=lbfgs_max_iter,
            log_every=lbfgs_log_every)
        L_tot2, L_pde2, L_bc2, L_ic2 = eval_losses(model, x, t, lf)
        te2 = eval_test_l2re(model, BETA_TARGET, x, t, dp, x_range, t_range)
        res.train_loss_total_lbfgs = L_tot2
        res.loss_pde_lbfgs = L_pde2
        res.loss_bc_lbfgs = L_bc2
        res.loss_ic_lbfgs = L_ic2
        res.test_l2re_lbfgs = te2
        res.lbfgs_wall_s = float(info_lb['wall_s'])
        res.extra.update({k: v for k, v in info_lb.items() if k != 'wall_s'})
        print(f'  → after LBFGS train={L_tot2:.3e}  pde={L_pde2:.3e}  '
              f'bc={L_bc2:.3e}  ic={L_ic2:.3e}  test_l2re={te2:.4f}  '
              f'wall={res.lbfgs_wall_s:.1f}s', flush=True)

    return res


# ── orchestration ───────────────────────────────────────────────────────────


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+',
                    default=['baseline', 'fourier', 'fourier_x',
                             'pikan', 'lr_anneal', 'curriculum'])
    ap.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    ap.add_argument('--lr', type=float, default=ADAM_LR_DEF)
    ap.add_argument('--log-every', type=int, default=LOSS_LOG_EVERY_DEF)
    ap.add_argument('--lbfgs-rounds', type=int, default=0,
                    help='outer LBFGS rounds after Adam (0 = skip)')
    ap.add_argument('--lbfgs-max-iter', type=int, default=LBFGS_MAX_ITER_DEF)
    ap.add_argument('--lbfgs-log-every', type=int, default=10)
    ap.add_argument('--curriculum-delta', type=float, default=0.1,
                    help='β segment width for the "curriculum" variant')
    ap.add_argument('--ckpt-dir', default=None,
                    help='if set, save Adam-end weights here (per variant)')
    ap.add_argument('--out-json', default=os.path.join(
        ROOT, 'output', 'tricks_smoke_beta30.json'))
    args = ap.parse_args()

    print(f'[setup] β={BETA_TARGET}  width={WIDTH}  depth={NUM_LAYER}  '
          f'n_res={NUM_RES}  data_seed={DATA_SEED}  model_seed={MODEL_SEED}  '
          f'steps={args.steps}  lr={args.lr}  '
          f'LBFGS={args.lbfgs_rounds}x{args.lbfgs_max_iter}  '
          f'curriculum_delta={args.curriculum_delta}', flush=True)

    results: list[VariantResult] = []
    for name in args.variants:
        r = run_variant(name, steps=args.steps, lr=args.lr,
                        log_every=args.log_every,
                        lbfgs_rounds=args.lbfgs_rounds,
                        lbfgs_max_iter=args.lbfgs_max_iter,
                        lbfgs_log_every=args.lbfgs_log_every,
                        curriculum_delta=args.curriculum_delta,
                        ckpt_dir=args.ckpt_dir)
        results.append(r)

    print('\n' + '=' * 90)
    print(f'  Summary  (β=30, w=64, d=4, n_f=5000, seed=1, Adam-lr={args.lr}, '
          f'steps={args.steps}, LBFGS={args.lbfgs_rounds}x{args.lbfgs_max_iter})')
    print('=' * 90)
    print(f'{"variant":<14s} {"phase":<8s} {"L_tot":>10s} {"L_pde":>10s} '
          f'{"L_bc":>10s} {"L_ic":>10s} {"test L²RE":>10s} {"wall(s)":>8s}')
    for r in results:
        print(f'{r.name:<14s} {"adam":<8s} {r.train_loss_total:>10.3e} '
              f'{r.loss_pde:>10.3e} {r.loss_bc:>10.3e} {r.loss_ic:>10.3e} '
              f'{r.test_l2re:>10.4f} {r.wall_s:>8.1f}')
        if r.test_l2re_lbfgs is not None:
            print(f'{"":<14s} {"+lbfgs":<8s} {r.train_loss_total_lbfgs:>10.3e} '
                  f'{r.loss_pde_lbfgs:>10.3e} {r.loss_bc_lbfgs:>10.3e} '
                  f'{r.loss_ic_lbfgs:>10.3e} {r.test_l2re_lbfgs:>10.4f} '
                  f'{r.lbfgs_wall_s:>8.1f}')

    # Persist for quick reload / further analysis.
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    payload = {
        'cell': 'output/exp_conv_d4_midcurve/convection_beta_30.0_nf5000_w64_d4_seed1',
        'beta': BETA_TARGET, 'width': WIDTH, 'num_layer': NUM_LAYER,
        'num_res': NUM_RES, 'data_seed': DATA_SEED, 'model_seed': MODEL_SEED,
        'adam_steps': args.steps, 'adam_lr': args.lr,
        'lbfgs_rounds': args.lbfgs_rounds,
        'lbfgs_max_iter': args.lbfgs_max_iter,
        'curriculum_delta': args.curriculum_delta,
        'results': [asdict(r) for r in results],
    }
    with open(args.out_json, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'\n[done] → {args.out_json}', flush=True)


if __name__ == '__main__':
    main()
