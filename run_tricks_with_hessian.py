#!/usr/bin/env python3
"""
run_tricks_with_hessian.py
==========================
For each trick (curriculum, fourier_x, hard_fourier_x, pikan, kan, mlp), train on a
convection cell (default layout: β × n_f × w64 × d4 × seed) with the *best* optimizer
combination (50k Adam + LBFGS chase) and emit a ``history.npz`` /
``model_config.json`` in the **same layout** the existing optimizer dirs
(``adam/``, ``lbfgs/``, ``soap/``, ``kron/``, ``muon/``) use, so
``plot_overlap_agg_setup`` can pick them up automatically.

Hessian probes use sparser cadence than the optimizer reference (probe every
``--adam-hess-every`` Adam steps and every ``--lbfgs-hess-every`` LBFGS
outer rounds), to keep wall-time tractable for the heavier backbones (PIKAN
and B-spline ``kan`` have more parameters than the baseline MLP).

For *all* probes we always evaluate the Hessian / overlap on the **target
β** loss function and data — independent of which β segment the
curriculum is currently warming up to — so the curves are directly
comparable to the existing optimizer curves.

Usage:
    python run_tricks_with_hessian.py --beta 50 --num-res 5000 --model-seed 1 \\
        --cell output/beta50_tricks/convection_beta_50.0_nf5000_w64_d4_seed1 \\
        --tricks mlp hard_fourier_x fourier_x pikan kan cl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.optim import LBFGS

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.models import PINN
from src.train_utils import (
    get_data,
    get_pde,
    init_weights,
    parse_params_list,
    predict,
    set_random_seed,
    l2_relative_error,
)
from src.train_utils import get_ref_solutions
from src.kan_spline import PINNSplineKAN
from src.tricks import (
    PIKAN,
    PINNFourier,
    PINNHardFourierX,
    beta_curriculum_schedule,
)
from run_conv_d4_train_overlap_curve import _hessian_bundle, eval_losses

# ── shared experimental constants (override via CLI where supported) ─────
DEVICE          = 'cpu'
BETA_TARGET     = 30.0   # default --beta
NUM_RES         = 5000   # default --num-res (matches midcurve nf5000 layout)
WIDTH           = 64
NUM_LAYER       = 4
MODEL_SEED      = 1
DATA_SEED       = 0
ADAM_LR         = 1e-3
LBFGS_LR        = 1.0
LBFGS_HIST      = 100

DEFAULT_ADAM_STEPS       = 50_000
DEFAULT_LBFGS_OUTER      = 200
DEFAULT_LBFGS_MAX_ITER   = 50
DEFAULT_ADAM_HESS_EVERY  = 1000     # 51 probes during 50k Adam
DEFAULT_LBFGS_HESS_EVERY = 5        # 41 probes for 200-round LBFGS

# Curriculum-specific (selected from earlier sweep — δ=0.1 / 300 segments
# was best on this cell, beating SOAP-level test L²RE).
DEFAULT_CURRICULUM_DELTA = 0.1


# ── helpers (mirror ``tricks_smoke_beta30.py``) ───────────────────────────


def build_loss_and_data(beta: float, num_res: int):
    set_random_seed(DATA_SEED)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=int(num_res), device=DEVICE)
    return x_range, t_range, loss_func, x, t, data_params


def eval_test_l2re(model, beta, data_params, x_range, t_range) -> float:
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


def make_baseline_mlp() -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PINN(in_dim=2, hidden_dim=WIDTH, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    m.apply(init_weights)
    return m


def make_fourier_x(
    mapping_size: int = 4,
    sigmas: tuple[float, ...] = (0.1, 1.0),
) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    return PINNFourier(in_dim=2, hidden_dim=WIDTH, num_layer=NUM_LAYER,
                       mapping_size=int(mapping_size), sigmas=tuple(float(s) for s in sigmas),
                       embed_dims=(0,), seed=MODEL_SEED).to(DEVICE)


def make_hard_fourier_x() -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    m = PINNHardFourierX(hidden_dim=WIDTH, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    m.apply(init_weights)
    return m


def make_pikan(degree: int = 5) -> torch.nn.Module:
    set_random_seed(MODEL_SEED)
    return PIKAN(in_dim=2, hidden_dim=WIDTH, num_layer=NUM_LAYER,
                 degree=int(degree)).to(DEVICE)


def make_spline_kan(
    grid_size: int = 5,
    spline_order: int = 3,
) -> torch.nn.Module:
    """B-spline KAN (Liu et al. 2024 style; see ``src.kan_spline``)."""
    return PINNSplineKAN(
        hidden_dim=WIDTH,
        num_layer=NUM_LAYER,
        grid_size=int(grid_size),
        spline_order=int(spline_order),
        seed=MODEL_SEED,
    ).to(DEVICE)


# ── core trainer ─────────────────────────────────────────────────────────


def run_trick(trick: str, *, cell_dir: str,
              beta: float,
              num_res: int,
              adam_steps: int, lbfgs_outer: int, lbfgs_max_iter: int,
              adam_hess_every: int, lbfgs_hess_every: int,
              curriculum_delta: float,
              pikan_degree: int = 5,
              kan_grid_size: int = 5,
              kan_spline_order: int = 3,
              fourier_mapping_size: int = 4,
              fourier_sigmas: tuple[float, ...] = (0.1, 1.0),
              loss_log_every: int = 5000,
              no_hessian: bool = False) -> str:
    out_dir = os.path.join(cell_dir, trick)
    os.makedirs(out_dir, exist_ok=True)
    print(f'\n[{trick}] β={beta:g} nf={num_res} → {out_dir}', flush=True)

    # 1. Target-β loss + data, used for *all* Hessian probes and the LBFGS chase.
    x_range, t_range, lf_target, x, t, dp = build_loss_and_data(beta, num_res)

    # 2. Build trick model.
    if trick in ('curriculum', 'mlp'):
        # ``mlp`` is the no-trick baseline: same backbone as the existing
        # ``adam``/``soap``/``lbfgs`` runs, just trained with the Adam→LBFGS
        # schedule the tricks use, so the trick curves can be read against
        # an apples-to-apples reference.
        model = make_baseline_mlp()
    elif trick == 'fourier_x':
        model = make_fourier_x(fourier_mapping_size, fourier_sigmas)
    elif trick == 'hard_fourier_x':
        model = make_hard_fourier_x()
    elif trick == 'pikan':
        model = make_pikan(pikan_degree)
    elif trick == 'kan':
        model = make_spline_kan(kan_grid_size, kan_spline_order)
    else:
        raise ValueError(f'Unknown trick: {trick}')

    P_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  model = {trick}, #params = {P_count}', flush=True)

    rows: list[dict] = []

    def record(step: int, phase: str, *, do_hess: bool):
        L_tot, L_pde, L_bc, L_ic = eval_losses(model, x, t, lf_target)
        te = eval_test_l2re(model, beta, dp, x_range, t_range)
        rec = dict(phase=phase, step=int(step), train_loss=L_tot,
                   loss_pde=L_pde, loss_bc=L_bc, loss_ic=L_ic, test_l2re=te)
        if do_hess and not no_hessian:
            t_h = time.time()
            rec.update(_hessian_bundle(model, x, t, lf_target, torch, step))
            print(f'    [hess @ step {step}] '
                  f'k_zd_pde={int(rec["k_zd_pde"])} '
                  f'ov_total_pde={float(rec["ov_total_pde"]):.4f}  '
                  f'ov_pde_bc={float(rec["ov_pde_bc"]):.4f}  '
                  f'ov_pde_ic={float(rec["ov_pde_ic"]):.4f}  '
                  f'wall={time.time()-t_h:.1f}s', flush=True)
        rows.append(rec)

    # 3. Initial metrics (optional full Hessian / overlap probe)
    print(f'  [step 0] initial {"metrics" if no_hessian else "Hessian"}', flush=True)
    record(0, phase=trick, do_hess=True)

    # 4. Adam phase
    t_adam0 = time.time()
    if trick == 'curriculum':
        schedule = beta_curriculum_schedule(beta, delta=curriculum_delta)
        per_seg = max(adam_steps // len(schedule), 1)
        print(f'  [curriculum] {len(schedule)} β segments (last={schedule[-1]}), '
              f'~{per_seg} Adam steps / segment', flush=True)
        cum_step = 0
        last_log = 0
        for j, b_seg in enumerate(schedule):
            _, _, lf_seg, x_seg, t_seg, _ = build_loss_and_data(b_seg, num_res)
            opt = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
            for _ in range(per_seg):
                model.train()
                opt.zero_grad()
                out = predict(x_seg, t_seg, model)
                lr_, lb_, li_ = lf_seg(x_seg, t_seg, out)
                (lr_ + lb_ + li_).backward()
                opt.step()
                cum_step += 1
                if cum_step - last_log >= loss_log_every:
                    last_log = cum_step
                    print(f'    [curriculum step {cum_step}/{adam_steps}] '
                          f'segment {j+1}/{len(schedule)} β={b_seg}', flush=True)
                if no_hessian:
                    if cum_step % loss_log_every == 0:
                        record(cum_step, phase='adam', do_hess=True)
                elif cum_step % adam_hess_every == 0:
                    record(cum_step, phase='adam', do_hess=True)
        # End-of-Adam record (skip duplicate when no_hessian already logged last step)
        if no_hessian:
            if cum_step % loss_log_every != 0:
                record(cum_step, phase='adam', do_hess=True)
        elif cum_step % adam_hess_every != 0:
            record(cum_step, phase='adam', do_hess=True)
        adam_final_step = cum_step
    else:
        opt = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
        for s in range(1, adam_steps + 1):
            model.train()
            opt.zero_grad()
            out = predict(x, t, model)
            lr_, lb_, li_ = lf_target(x, t, out)
            (lr_ + lb_ + li_).backward()
            opt.step()
            if s % loss_log_every == 0 or s == adam_steps:
                with torch.no_grad():
                    pass  # quick log only
                print(f'    [{trick} step {s}/{adam_steps}]  '
                      f'last_loss={(lr_+lb_+li_).item():.3e}', flush=True)
            if no_hessian:
                if s % loss_log_every == 0 or s == adam_steps:
                    record(s, phase='adam', do_hess=True)
            elif s % adam_hess_every == 0 or s == adam_steps:
                record(s, phase='adam', do_hess=True)
        adam_final_step = adam_steps

    print(f'  [{trick}] Adam phase wall: {time.time()-t_adam0:.1f}s, '
          f'cum_step={adam_final_step}', flush=True)

    # 5. LBFGS chase phase (always at target β).
    t_lb0 = time.time()
    if lbfgs_outer > 0:
        print(f'  [{trick}] LBFGS chase: {lbfgs_outer} outer × {lbfgs_max_iter} '
              f'max_iter (line=strong_wolfe, hist={LBFGS_HIST})', flush=True)
        opt = LBFGS(model.parameters(), lr=LBFGS_LR, max_iter=int(lbfgs_max_iter),
                    history_size=LBFGS_HIST, line_search_fn='strong_wolfe')
        for r in range(1, lbfgs_outer + 1):
            model.train()

            def closure():
                opt.zero_grad()
                out = predict(x, t, model)
                lr_, lb_, li_ = lf_target(x, t, out)
                loss = lr_ + lb_ + li_
                loss.backward()
                return loss

            opt.step(closure)
            if no_hessian:
                if r == lbfgs_outer:
                    record(adam_final_step + r, phase='lbfgs', do_hess=True)
            elif r % lbfgs_hess_every == 0 or r == lbfgs_outer:
                record(adam_final_step + r, phase='lbfgs', do_hess=True)
    else:
        print(f'  [{trick}] LBFGS chase skipped (lbfgs_outer=0)', flush=True)
    print(f'  [{trick}] LBFGS phase wall: {time.time()-t_lb0:.1f}s', flush=True)

    # 6. Save history.npz with the same column union as existing modes.
    all_keys = set()
    for r in rows:
        all_keys.update(r.keys())
    arrays = {}
    for k in all_keys:
        # ``phase`` is a string column → keep as object array.
        if k == 'phase':
            arrays[k] = np.array([r.get(k, '') for r in rows], dtype=object)
        else:
            arrays[k] = np.array([r.get(k, np.nan) for r in rows], dtype=np.float64)
    out_npz = os.path.join(out_dir, 'history.npz')
    np.savez_compressed(out_npz, **arrays)

    # 7. Save model_config.json.  ``adam_steps`` + ``lbfgs_outer_rounds``
    # together define the x-axis budget; ``plot_overlap_agg_setup`` falls
    # back to ``max(step)`` for unknown modes, which equals
    # adam_steps + lbfgs_outer_rounds for our combined trajectory.
    cfg = {
        'mode':                  trick,
        'hidden_dim':            WIDTH,
        'num_layer':             NUM_LAYER,
        'beta':                  float(beta),
        'num_res':               int(num_res),
        'seed':                  MODEL_SEED,
        'adam_steps':            int(adam_steps),
        'lbfgs_outer_rounds':    int(lbfgs_outer),
        'lbfgs_max_iter':        int(lbfgs_max_iter),
        'adam_hess_every':       int(adam_hess_every),
        'lbfgs_hess_every':      int(lbfgs_hess_every),
        'no_hessian':            bool(no_hessian),
        'phase_layout':          'adam_then_lbfgs_continuous_step',
        'p_count':               int(P_count),
    }
    if trick == 'curriculum':
        cfg['curriculum_delta'] = float(curriculum_delta)
    if trick == 'pikan':
        cfg['pikan_degree'] = int(pikan_degree)
    if trick == 'fourier_x':
        cfg['fourier_mapping_size'] = int(fourier_mapping_size)
        cfg['fourier_sigmas'] = [float(s) for s in fourier_sigmas]
    with open(os.path.join(out_dir, 'model_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    torch.save(model.state_dict(), os.path.join(out_dir, 'model_final.pt'))
    print(f'  [{trick}] saved weights → {os.path.join(out_dir, "model_final.pt")}', flush=True)

    # Final summary line.
    last = rows[-1]
    print(f'  [{trick}] FINAL  step={int(last["step"])}  '
          f'train={last["train_loss"]:.3e}  pde={last["loss_pde"]:.3e}  '
          f'bc={last["loss_bc"]:.3e}  ic={last["loss_ic"]:.3e}  '
          f'test_l2re={last["test_l2re"]:.4f}', flush=True)
    return out_npz


def _parse_sigmas(s: str) -> tuple[float, ...]:
    t = (s or '').strip()
    if not t:
        return (0.1, 1.0)
    return tuple(float(x.strip()) for x in t.split(',') if x.strip())


def _normalize_trick(name: str) -> str:
    t = name.strip().lower()
    if t == 'cl':
        return 'curriculum'
    return t


def main():
    global MODEL_SEED
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=BETA_TARGET,
                    help='Target convection β (Hessian / LBFGS / non-curriculum train).')
    ap.add_argument('--num-res', type=int, default=NUM_RES,
                    help='Collocation count (num_res_samples).')
    ap.add_argument('--model-seed', type=int, default=MODEL_SEED,
                    help='Weight init / Fourier-B seed (matches folder seed in --cell).')
    ap.add_argument('--cell', default='',
                    help='Output parent dir. If empty, '
                         f'output/tricks_runs/convection_beta_<β>_nf<num>_w{WIDTH}_d{NUM_LAYER}_seed<seed>')
    ap.add_argument('--tricks', nargs='+',
                    default=['fourier_x', 'pikan', 'curriculum', 'hard_fourier_x', 'mlp'])
    ap.add_argument('--pikan-degree', type=int, default=5,
                    help='Chebyshev degree for PIKAN (``pikan`` trick only).')
    ap.add_argument('--kan-grid-size', type=int, default=5,
                    help='B-spline grid size for ``kan`` (spline KAN, Liu et al. 2024 style).')
    ap.add_argument('--kan-spline-order', type=int, default=3,
                    help='B-spline order (cubic=3) for ``kan``.')
    ap.add_argument('--fourier-mapping-size', type=int, default=4,
                    help='Gaussian FF mapping_size per σ (``fourier_x`` only).')
    ap.add_argument('--fourier-sigmas', type=str, default='0.1,1.0',
                    help='Comma-separated σ list for ``fourier_x`` (one GaussianFF per σ).')
    ap.add_argument('--adam-steps', type=int, default=DEFAULT_ADAM_STEPS)
    ap.add_argument('--lbfgs-outer', type=int, default=DEFAULT_LBFGS_OUTER)
    ap.add_argument('--lbfgs-max-iter', type=int, default=DEFAULT_LBFGS_MAX_ITER)
    ap.add_argument('--adam-hess-every', type=int, default=DEFAULT_ADAM_HESS_EVERY)
    ap.add_argument('--lbfgs-hess-every', type=int, default=DEFAULT_LBFGS_HESS_EVERY)
    ap.add_argument('--curriculum-delta', type=float, default=DEFAULT_CURRICULUM_DELTA)
    ap.add_argument('--no-hessian', action='store_true',
                    help='skip all Hessian / overlap probes (still logs train loss '
                         'every --loss-log-every Adam steps; one LBFGS record at last outer)')
    ap.add_argument('--loss-log-every', type=int, default=5000,
                    help='Adam loss logging / no-hessian history cadence')
    args = ap.parse_args()

    MODEL_SEED = int(args.model_seed)

    sigmas = _parse_sigmas(args.fourier_sigmas)
    cell = (args.cell or '').strip()
    if not cell:
        cell = os.path.join(
            ROOT, 'output', 'tricks_runs',
            f'convection_beta_{float(args.beta)}_nf{int(args.num_res)}_w{WIDTH}'
            f'_d{NUM_LAYER}_seed{int(args.model_seed)}')
    cell = os.path.abspath(os.path.expanduser(cell))
    os.makedirs(cell, exist_ok=True)

    tricks = [_normalize_trick(x) for x in args.tricks]

    print(f'[setup] cell={cell}  tricks={tricks}  β={args.beta:g}  nf={args.num_res}', flush=True)
    print(f'[setup] adam_steps={args.adam_steps}  lbfgs={args.lbfgs_outer}x{args.lbfgs_max_iter}  '
          f'hess_every adam/lbfgs = {args.adam_hess_every}/{args.lbfgs_hess_every}  '
          f'no_hessian={bool(args.no_hessian)}  pikan_deg={args.pikan_degree}  '
          f'kan_G={args.kan_grid_size}  kan_k={args.kan_spline_order}  '
          f'ff_ms={args.fourier_mapping_size}  ff_σ={sigmas}',
          flush=True)

    for trick in tricks:
        t0 = time.time()
        run_trick(
            trick, cell_dir=cell,
            beta=float(args.beta),
            num_res=int(args.num_res),
            adam_steps=args.adam_steps,
            lbfgs_outer=args.lbfgs_outer,
            lbfgs_max_iter=args.lbfgs_max_iter,
            adam_hess_every=args.adam_hess_every,
            lbfgs_hess_every=args.lbfgs_hess_every,
            curriculum_delta=args.curriculum_delta,
            pikan_degree=int(args.pikan_degree),
            kan_grid_size=int(args.kan_grid_size),
            kan_spline_order=int(args.kan_spline_order),
            fourier_mapping_size=int(args.fourier_mapping_size),
            fourier_sigmas=sigmas,
            loss_log_every=int(args.loss_log_every),
            no_hessian=bool(args.no_hessian),
        )
        print(f'[done] {trick}  total wall {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
