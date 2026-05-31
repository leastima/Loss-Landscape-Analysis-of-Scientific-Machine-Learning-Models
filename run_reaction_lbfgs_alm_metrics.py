#!/usr/bin/env python3
"""
Reaction (Fisher–KPP): same init + collocation, two training branches per ρ:

  1) LBFGS-only  — ``train_for_epochs`` (same contract as ``run_paper_analysis``).
  2) LBFGS → ALM — same LBFGS pretrain, then ``train_utils.alm`` (bitmask
     ``0b11110`` matching ``run_paper_analysis``).

For each requested ρ, ``num_res=5000``, seed 0 (init + data), 4-layer MLP,
saves ``checkpoint_lbfgs.pt`` / ``checkpoint_lbfgs_alm.pt`` and writes
``metrics.json`` with training losses, test L² relative error, and (unless
``--skip-overlap``) the six subspace overlaps **once at the end of each branch
only** — same ``_hessian_bundle`` as ``run_conv_d4_train_overlap_curve``, but
**never** during the LBFGS / ALM iterations.

**Curriculum mode** (``--mode curriculum``): one model, fixed collocation
(``DATA_SEED``), ρ starts at ``--rho-start`` and increases by ``--rho-step`` per
segment; each segment runs ``--lbfgs-epochs`` L-BFGS steps with a **fresh**
optimizer (same ``LBFGS_CFG`` as the fixed-ρ runs). At ρ in ``--record-at``
(default ``2 4 6 8 10``), writes the same metrics into ``checkpoints`` in
``metrics.json``.

Example
-------
    python run_reaction_lbfgs_alm_metrics.py --dry-run
    python run_reaction_lbfgs_alm_metrics.py --rhos 2 10 --lbfgs-epochs 1000
    python run_reaction_lbfgs_alm_metrics.py --rhos 4 6 8
    python run_reaction_lbfgs_alm_metrics.py --mode curriculum --rho-start 2 --rho-end 10 --rho-step 1 --record-at 2 4 6 8 10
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
from src.train_utils import (
    get_data,
    get_opt,
    get_pde,
    get_ref_solutions,
    l2_relative_error,
    parse_params_list,
    predict,
    set_random_seed,
    alm as alm_fn,
)
from run_paper_analysis import (
    ALM_BETA,
    ALM_ITER,
    ALM_L,
    ALM_LBFGS_CFG,
    LBFGS_CFG,
    train_for_epochs,
    _init_model,
)
from run_conv_d4_train_overlap_curve import (
    DEVICE,
    OVERLAP_PAIRS,
    _hessian_bundle,
    eval_losses,
)

N_X = 257
N_T = 101
DEFAULT_WIDTH = 64
DEFAULT_DEPTH = 4
DATA_SEED = 0
INIT_SEED = 0
OUT_BASE = os.path.join(ROOT, 'output', 'reaction_lbfgs_alm')


def _out_dir(rho: float, num_res: int, width: int, depth: int, seed: int) -> str:
    return os.path.join(
        OUT_BASE,
        f'reaction_rho_{float(rho)}_nf{int(num_res)}_w{int(width)}'
        f'_d{int(depth)}_seed{int(seed)}',
    )


def _train_lbfgs(model, x, t, loss_func, n_epochs: int) -> None:
    opt = get_opt('lbfgs', dict(LBFGS_CFG), model.parameters())
    train_for_epochs(model, opt, x, t, loss_func, n_epochs)


def _reaction_test_l2re(
    model, rho: float, x_range, t_range, data_params, device: str,
) -> float:
    pde_coefs = parse_params_list(json.dumps({'rho': float(rho)}))
    n_x_tr = int(data_params['x_num'])
    n_t_tr = int(data_params['t_num'])
    n_x_test = int((n_x_tr - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(
        x_range, t_range, n_x_test, n_t_tr, random=False,
        num_res_samples=1, device=device,
    )
    model.eval()
    with torch.no_grad():
        preds = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    tgt = get_ref_solutions('reaction', pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(preds, tgt))


def _overlap_stats(flat: dict) -> dict[str, float]:
    keys = [f'ov_{a}_{b}' for a, b in OVERLAP_PAIRS]
    vals = [float(flat[k]) for k in keys if k in flat and np.isfinite(flat[k])]
    if not vals:
        return {'ov_mean': float('nan'), 'ov_max': float('nan'), 'ov_min': float('nan')}
    arr = np.array(vals, dtype=np.float64)
    return {'ov_mean': float(np.mean(arr)), 'ov_max': float(np.max(arr)), 'ov_min': float(np.min(arr))}


def _jsonable(obj):
    """Recursively turn numpy / nested dicts / lists into JSON-serializable data."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.floating, np.integer)):
        return float(obj) if isinstance(obj, np.floating) else int(obj)
    if isinstance(obj, (float, int)) and not isinstance(obj, bool):
        return obj
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


def measure_reaction_final(
    tag: str,
    model: PINN,
    x,
    t,
    loss_func,
    rho: float,
    x_range,
    t_range,
    data_params,
    *,
    skip_overlap: bool,
) -> dict:
    """Train loss + test L²RE + optional Hessian overlaps (post-train snapshot)."""
    lt, lr, lb, li = eval_losses(model, x, t, loss_func)
    te = _reaction_test_l2re(model, rho, x_range, t_range, data_params, DEVICE)
    row: dict = {
        'tag': tag,
        'train_loss_total': lt,
        'train_loss_pde': lr,
        'train_loss_bc': lb,
        'train_loss_ic': li,
        'test_l2re': te,
    }
    if skip_overlap:
        row['hess_wall_s'] = 0.0
        row['ov_mean'] = float('nan')
        row['ov_max'] = float('nan')
        row['ov_min'] = float('nan')
        return row
    t_h0 = time.time()
    hb = _hessian_bundle(model, x, t, loss_func, torch, global_step=0)
    row['hess_wall_s'] = time.time() - t_h0
    row.update(_overlap_stats(hb))
    for a, b in OVERLAP_PAIRS:
        k = f'ov_{a}_{b}'
        if k in hb:
            row[k] = float(hb[k])
    return row


def _cl_out_dir(
    rho_start: float,
    rho_end: float,
    num_res: int,
    width: int,
    depth: int,
    seed: int,
) -> str:
    return os.path.join(
        OUT_BASE,
        f'reaction_cl_rho{float(rho_start):g}to{float(rho_end):g}_nf{int(num_res)}'
        f'_w{int(width)}_d{int(depth)}_seed{int(seed)}',
    )


def run_curriculum_rho(
    *,
    rho_start: float,
    rho_end: float,
    rho_step: float,
    record_at: list[float],
    num_res: int,
    width: int,
    depth: int,
    seed: int,
    lbfgs_epochs: int,
    dry_run: bool,
    skip_overlap: bool,
) -> dict:
    """Single trajectory: ρ increases segment-wise; metrics at ``record_at``."""
    od = _cl_out_dir(rho_start, rho_end, num_res, width, depth, seed)
    record_set = {float(r) for r in record_at}
    stages: list[float] = []
    r = float(rho_start)
    while r <= float(rho_end) + 1e-9:
        stages.append(float(r))
        r += float(rho_step)

    if dry_run:
        print(f'[dry-run] curriculum CL {stages} → {od}')
        return {'kind': 'curriculum', 'out_dir': od, 'stages': stages, 'dry_run': True}

    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, 'model_config.json'), 'w') as cf:
        json.dump({
            'pde': 'reaction', 'mode': 'curriculum_rho',
            'rho_start': float(rho_start), 'rho_end': float(rho_end),
            'rho_step': float(rho_step), 'stages': stages,
            'record_at': sorted(record_set),
            'num_res': int(num_res), 'hidden_dim': width, 'num_layer': depth,
            'init_seed': seed, 'data_seed': DATA_SEED, 'n_x': N_X, 'n_t': N_T,
            'lbfgs_epochs_per_stage': int(lbfgs_epochs),
            'lbfgs_cfg': LBFGS_CFG, 'skip_overlap': bool(skip_overlap),
        }, cf, indent=2)

    set_random_seed(DATA_SEED)
    x_range0, t_range0, _, _, _ = get_pde(
        'reaction', json.dumps({'rho': float(rho_start)}), 'mse')
    x, t, data_params = get_data(
        x_range0, t_range0, N_X, N_T, random=True,
        num_res_samples=int(num_res), device=DEVICE,
    )

    def fresh_model() -> PINN:
        set_random_seed(seed)
        m = PINN(in_dim=2, hidden_dim=width, out_dim=1, num_layer=depth).to(DEVICE)
        _init_model(m, 'original')
        return m

    t_wall0 = time.time()
    model = fresh_model()
    torch.save(model.state_dict(), os.path.join(od, 'checkpoint_init.pt'))

    checkpoints: list[dict] = []
    for rho in stages:
        x_range, t_range, loss_func, _, _ = get_pde(
            'reaction', json.dumps({'rho': float(rho)}), 'mse')
        print(f'[CL] ρ={rho:g}  L-BFGS {lbfgs_epochs} epochs…', flush=True)
        opt = get_opt('lbfgs', dict(LBFGS_CFG), model.parameters())
        t0 = time.time()
        train_for_epochs(model, opt, x, t, loss_func, lbfgs_epochs)
        seg_wall = time.time() - t0

        if float(rho) in record_set:
            snap = measure_reaction_final(
                'cl', model, x, t, loss_func, float(rho),
                x_range, t_range, data_params, skip_overlap=skip_overlap,
            )
            snap['stage_rho'] = float(rho)
            snap['wall_lbfgs_segment_s'] = float(seg_wall)
            checkpoints.append(snap)
            torch.save(
                model.state_dict(),
                os.path.join(od, f'checkpoint_cl_rho_{float(rho):g}.pt'),
            )
            print(
                f"  [record ρ={rho:g}]  loss={snap['train_loss_total']:.3e}  "
                f"test_l2re={snap['test_l2re']:.4f}  ov_mean={snap.get('ov_mean', float('nan')):.4f}",
                flush=True,
            )

    wall_total = time.time() - t_wall0
    torch.save(model.state_dict(), os.path.join(od, 'model_final.pt'))
    results: dict = {
        'kind': 'curriculum',
        'out_dir': od,
        'rho_start': float(rho_start),
        'rho_end': float(rho_end),
        'rho_step': float(rho_step),
        'stages': stages,
        'record_at': sorted(record_set),
        'num_res': num_res,
        'width': width,
        'depth': depth,
        'seed': seed,
        'data_seed': DATA_SEED,
        'lbfgs_epochs_per_stage': lbfgs_epochs,
        'lbfgs_cfg': LBFGS_CFG,
        'skip_overlap': bool(skip_overlap),
        'checkpoints': checkpoints,
        'wall_total_s': wall_total,
    }
    with open(os.path.join(od, 'metrics.json'), 'w') as f:
        json.dump(_jsonable(results), f, indent=2)
    print(f'[CL] done → {od}/metrics.json', flush=True)
    return results


def _run_summary_key(item: dict) -> str:
    if item.get('kind') == 'curriculum':
        return str(item.get('out_dir', 'curriculum_unknown'))
    return f"rho_{float(item.get('rho', float('nan'))):g}"


def _load_summary_runs(agg_path: str) -> list[dict]:
    if not os.path.isfile(agg_path):
        return []
    try:
        with open(agg_path) as f:
            d = json.load(f)
    except (json.JSONDecodeError, OSError):
        return []
    runs = d.get('runs', [])
    if isinstance(runs, list):
        return [r for r in runs if isinstance(r, dict)]
    return []


def _merge_summary_runs(prior: list[dict], new: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    for it in prior + new:
        merged[_run_summary_key(it)] = it
    return list(merged.values())


def run_one_rho(
    rho: float,
    *,
    num_res: int,
    width: int,
    depth: int,
    seed: int,
    lbfgs_epochs: int,
    alm_iter: int,
    dry_run: bool,
    skip_overlap: bool,
) -> dict:
    od = _out_dir(rho, num_res, width, depth, seed)
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, 'model_config.json'), 'w') as cf:
        json.dump({
            'pde': 'reaction', 'rho': float(rho), 'num_res': int(num_res),
            'hidden_dim': width, 'num_layer': depth, 'init_seed': seed,
            'data_seed': DATA_SEED, 'n_x': N_X, 'n_t': N_T,
            'lbfgs_epochs': lbfgs_epochs, 'alm_iter': alm_iter,
            'skip_overlap': bool(skip_overlap),
        }, cf, indent=2)

    # ── shared data (same collocation for both ρ if same DATA_SEED; here one ρ per call)
    set_random_seed(DATA_SEED)
    x_range, t_range, loss_func, _pde_coefs, loss_func_list = get_pde(
        'reaction', json.dumps({'rho': float(rho)}), 'mse')
    x, t, data_params = get_data(
        x_range, t_range, N_X, N_T, random=True,
        num_res_samples=int(num_res), device=DEVICE,
    )

    def fresh_model() -> PINN:
        set_random_seed(seed)
        m = PINN(in_dim=2, hidden_dim=width, out_dim=1, num_layer=depth).to(DEVICE)
        _init_model(m, 'original')
        return m

    if dry_run:
        print(f'[dry-run] would train ρ={rho} → {od}')
        return {'rho': rho, 'out_dir': od, 'dry_run': True}

    t_wall0 = time.time()
    init_sd = fresh_model().state_dict()

    def measure_final(tag: str, model: PINN) -> dict:
        return measure_reaction_final(
            tag, model, x, t, loss_func, float(rho),
            x_range, t_range, data_params, skip_overlap=skip_overlap,
        )

    results: dict = {'rho': rho, 'num_res': num_res, 'width': width, 'depth': depth,
                     'seed': seed, 'data_seed': DATA_SEED, 'lbfgs_epochs': lbfgs_epochs,
                     'alm_iter': alm_iter, 'skip_overlap': bool(skip_overlap), 'lbfgs_cfg': LBFGS_CFG, 'alm_cfg': {
                         'ALM_L': ALM_L, 'ALM_BETA': ALM_BETA, 'ALM_LBFGS_CFG': ALM_LBFGS_CFG,
                         'alm_hc': '0b11110',
                     }}

    # ── Branch A: LBFGS only ───────────────────────────────────────────────
    print(f'\n[ρ={rho}] LBFGS-only ({lbfgs_epochs} epochs)…', flush=True)
    m_a = fresh_model()
    m_a.load_state_dict(init_sd)
    t0 = time.time()
    _train_lbfgs(m_a, x, t, loss_func, lbfgs_epochs)
    results['wall_lbfgs_s'] = time.time() - t0
    torch.save(m_a.state_dict(), os.path.join(od, 'checkpoint_lbfgs.pt'))
    results['lbfgs'] = measure_final('lbfgs', m_a)
    del m_a

    # ── Branch B: same init → same LBFGS pretrain → ALM ─────────────────────
    print(f'[ρ={rho}] LBFGS pretrain + ALM ({alm_iter} outer)…', flush=True)
    m_b = fresh_model()
    m_b.load_state_dict(init_sd)
    t0 = time.time()
    _train_lbfgs(m_b, x, t, loss_func, lbfgs_epochs)
    results['wall_lbfgs_pre_alm_s'] = time.time() - t0

    m_b.train_x = x
    m_b.train_t = t
    m_b.loss_func_list = loss_func_list
    m_b.opt = get_opt('lbfgs', dict(ALM_LBFGS_CFG), m_b.parameters())
    m_b.opt_name = 'lbfgs'
    m_b.opt_params = dict(ALM_LBFGS_CFG)
    t0 = time.time()
    alm_fn(
        m_b, DEVICE,
        alm_mu=2, alm_L=ALM_L, alm_beta=ALM_BETA,
        alm_iter=int(alm_iter), alm_hc=0b11110, weight_decay=0,
    )
    results['wall_alm_s'] = time.time() - t0
    torch.save(m_b.state_dict(), os.path.join(od, 'checkpoint_lbfgs_alm.pt'))
    torch.save(init_sd, os.path.join(od, 'checkpoint_init.pt'))
    results['lbfgs_alm'] = measure_final('lbfgs_alm', m_b)
    del m_b

    results['wall_total_s'] = time.time() - t_wall0
    results['out_dir'] = od

    with open(os.path.join(od, 'metrics.json'), 'w') as f:
        json.dump(_jsonable(results), f, indent=2)
    print(f'[ρ={rho}] done → {od}/metrics.json', flush=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--mode', choices=('lbfgs-alm', 'curriculum'), default='lbfgs-alm',
        help='fixed-ρ LBFGS vs LBFGS+ALM, or ρ curriculum (single trajectory)',
    )
    ap.add_argument('--rhos', type=float, nargs='+', default=[2.0, 10.0])
    ap.add_argument('--rho-start', type=float, default=2.0)
    ap.add_argument('--rho-end', type=float, default=10.0)
    ap.add_argument('--rho-step', type=float, default=1.0)
    ap.add_argument('--record-at', type=float, nargs='+', default=[2.0, 4.0, 6.0, 8.0, 10.0])
    ap.add_argument('--num-res', type=int, default=5000)
    ap.add_argument('--hidden-dim', type=int, default=DEFAULT_WIDTH)
    ap.add_argument('--num-layers', type=int, default=DEFAULT_DEPTH)
    ap.add_argument('--seed', type=int, default=INIT_SEED, help='init seed (and model rebuild)')
    ap.add_argument('--lbfgs-epochs', type=int, default=1000,
                    help='L-BFGS outer steps per branch (same as run_paper_analysis TOTAL_EPOCHS)')
    ap.add_argument('--alm-iter', type=int, default=ALM_ITER)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--skip-overlap', action='store_true',
                    help='skip Hessian / overlap (only final train losses + test L2RE)')
    args = ap.parse_args()

    summary: list[dict] = []
    if args.mode == 'curriculum':
        summary.append(run_curriculum_rho(
            rho_start=args.rho_start,
            rho_end=args.rho_end,
            rho_step=args.rho_step,
            record_at=list(args.record_at),
            num_res=args.num_res,
            width=args.hidden_dim,
            depth=args.num_layers,
            seed=args.seed,
            lbfgs_epochs=args.lbfgs_epochs,
            dry_run=args.dry_run,
            skip_overlap=args.skip_overlap,
        ))
    else:
        for rho in args.rhos:
            summary.append(run_one_rho(
                float(rho),
                num_res=args.num_res,
                width=args.hidden_dim,
                depth=args.num_layers,
                seed=args.seed,
                lbfgs_epochs=args.lbfgs_epochs,
                alm_iter=args.alm_iter,
                dry_run=args.dry_run,
                skip_overlap=args.skip_overlap,
            ))

    if not args.dry_run:
        agg = os.path.join(OUT_BASE, 'summary_all.json')
        os.makedirs(OUT_BASE, exist_ok=True)
        prior = _load_summary_runs(agg)
        combined = _merge_summary_runs(prior, summary)
        with open(agg, 'w') as f:
            json.dump({'runs': _jsonable(combined)}, f, indent=2)
        print(f'\n[summary] → {agg}  ({len(combined)} run(s))', flush=True)

        # compact table
        print('\n=== metrics (train total / test L2RE / ov_mean) ===')
        for r in summary:
            if r.get('kind') == 'curriculum':
                print('  [curriculum] checkpoints:')
                for c in r.get('checkpoints', []):
                    pr = c.get('stage_rho', float('nan'))
                    print(
                        f"    ρ={pr:g}  loss={c.get('train_loss_total', float('nan')):.3e}  "
                        f"test={c.get('test_l2re', float('nan')):.4f}  "
                        f"ov_mean={c.get('ov_mean', float('nan')):.4f}",
                    )
                continue
            lb = r.get('lbfgs', {})
            la = r.get('lbfgs_alm', {})
            print(f"  ρ={r['rho']:.1f}  LBFGS:  loss={lb.get('train_loss_total', float('nan')):.3e}  "
                  f"test={lb.get('test_l2re', float('nan')):.4f}  ov_mean={lb.get('ov_mean', float('nan')):.4f}")
            print(f"       LBFGS+ALM: loss={la.get('train_loss_total', float('nan')):.3e}  "
                  f"test={la.get('test_l2re', float('nan')):.4f}  ov_mean={la.get('ov_mean', float('nan')):.4f}")


if __name__ == '__main__':
    main()
