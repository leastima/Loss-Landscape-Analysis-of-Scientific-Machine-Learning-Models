#!/usr/bin/env python3
"""
run_conv_d4_train_overlap_curve.py
===================================
Convection PINN (4-layer MLP, widths {16,64,256}), sweep β × n_res × seeds,
record **training curves** + **Hessian subspace overlaps** + **ZD k*** and
**subspace spectral scalars** along each trajectory, save checkpoints, and plot.

Training modes (each **standalone** from the **same** random init)
-------------------------------------------------------------------
``--modes`` selects which optimizers to run (default ``adam,lbfgs,soap``).
Each mode writes its own subdirectory — **no** Adam→L-BFGS→SOAP chain.

1. **adam** — ``ADAM_STEPS`` (default 40_000), ``lr=1e-3``.  By default (**no**
   ``--mid-hessian``) full Hessian+overlap runs **only once** at the **final**
   Adam step (plus loss logging every ``LOSS_LOG_EVERY`` without Hessian).
   Pass ``--mid-hessian`` to also probe every ``--hessian-every`` steps (slow).
   Adam/SOAP logging cadence: ``--loss-log-every`` (default ``LOSS_LOG_EVERY``).
2. **lbfgs** — **chunked** schedule (default **200** outer calls × ``max_iter=50`` each):
   each outer iteration runs **one** ``LBFGS.step(closure)`` (PyTorch may use fewer than
   50 inner iterations if it converges that sub-problem).  After **each** outer round we
   ``record`` loss/test.  Without ``--mid-hessian``, full Hessian+overlap runs **only** on
   the **last** outer round.  With ``--mid-hessian``, also on rounds where
   ``r % hess_every_outer == 0`` (``--lbfgs-hess-every-outer``, default **1**).  The
   ``history`` ``step`` field is the **outer round index** ``0 … R`` (not line-search
   closure count).  Old behaviour (one giant ``max_iter=10000``) is approximated by
   ``--lbfgs-outer-rounds 1 --lbfgs-max-iter 10000``.
3. **soap** — ``--soap-steps``; ``0`` means ``SOAP_STEPS_DEFAULT`` (**10_000**).
   Hessian timing matches Adam (end-only unless ``--mid-hessian``).

SOAP: ``src/soap.py`` (Vyas et al., arXiv:2409.11321) via ``get_opt('soap',…)``.

Hessian / overlap
-----------------
``pyhessian.hessian`` + ``pick_k_zd`` (same spirit as ``run_exp_zd``).
Overlap metric: ``‖Q_A[:,:k]^T Q_B[:,:k]‖_F^2 / k`` with
``k = min(k_ZD(A), k_ZD(B))``.

**Overlap pairs** are all unordered pairs among **{total, pde, bc, ic}** only
(``C(4,2)=6``).  Hessian components still include **BIC** (data loss) for
``k_zd_*`` and per-term spectral logs.

Each Hessian probe runs **5×** ``pick_k_zd``; the **6** overlaps are cheap
matrix products on cached bases.

Logged per component (at Hessian probes): ``k_zd``, **λ_max** / **λ_min**
(Ritz spectrum in the ZD-truncated subspace, descending order), **stable rank**
``(∑λ_i²)/λ_max²`` on that subspace, **condition number** ``λ_max/λ_min``.

Output layout
--------------
``output/exp_conv_d4_curve/convection_beta_{β}_nf{n}_w{w}_d4_seed{s}/{mode}/``
  - ``history.npz``, ``checkpoints/``, ``curve.png``, ``curve_spectral.png``

Default grid (edit ``BETAS`` / ``WIDTHS`` / ``NUM_RES`` / ``SEEDS`` at top of file):
  β ∈ {10,20,30,40,50} × width ∈ {4,16,32,64,128,256} × n_res ∈ {10,100,500,2000,5000,10000}
  × seeds {0,…,4} × modes {adam,lbfgs,soap}.  Hessian **only at end** unless ``--mid-hessian``.  Pass ``--no-hessian`` to skip **all**
  Hessian / overlap probes (including the final one); training still logs loss / test L²RE.

Resume a long sweep with ``--skip-existing`` (skip cells that already have final overlap in ``history.npz``).

Override parent directory with ``--out-root`` if needed.

CLI
---
    python run_conv_d4_train_overlap_curve.py --dry-run
    python run_conv_d4_train_overlap_curve.py --workers 6
    python run_conv_d4_train_overlap_curve.py --modes adam
    python run_conv_d4_train_overlap_curve.py --hessian-every 10000 --soap-steps 40000
    python run_conv_d4_train_overlap_curve.py --one 30,64,5000,0
    python run_conv_d4_train_overlap_curve.py --mid-hessian --hessian-every 5000 \\
        --out-root output/exp_conv_d4_midcurve --one 30,64,5000,0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import numpy as np
import torch
from torch.optim import LBFGS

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
    get_ref_solutions,
    init_weights,
    l2_relative_error,
    parse_params_list,
    predict,
    set_random_seed,
)
from src.pyhessian import hessian as hessian_cls
from src.pick_k import pick_k_zd

# ── experiment grid (user spec) ───────────────────────────────────────────
# Dense sweep (β × width × n_res × seeds × optimizers); Hessian only at end by default.
BETAS      = [10.0, 20.0, 30.0, 40.0, 50.0]
WIDTHS     = [4, 16, 32, 64, 128, 256]
NUM_RES    = [10, 100, 500, 2000, 5000, 10000]
SEEDS      = [0, 1, 2, 3, 4]
NUM_LAYERS = 4
DATA_SEED  = 0
DEVICE     = 'cpu'

ADAM_STEPS      = 40_000
ADAM_LR         = 1e-3
LOSS_LOG_EVERY  = 500          # lightweight loss logging
HESSIAN_EVERY   = 100          # Adam/SOAP default Hessian cadence (override --hessian-every)
SOAP_STEPS_DEFAULT = 10_000   # when --soap-steps 0 (SOAP need not match Adam length)
KRON_STEPS_DEFAULT = 10_000   # PSGD-Kron default budget when --kron-steps 0
MUON_STEPS_DEFAULT = 10_000   # Muon default budget when --muon-steps 0
# Tuned defaults from sweep on convection (β=30, w=64, n_f=5000, seed=1);
# Muon uses hidden-layer-only + adam_lr=1e-3 for first/last weights and biases — re-tune as needed.
KRON_LR_DEFAULT     = 5e-4    # best Kron lr in the sweep (test L²RE ~0.13 @ 5k steps)
MUON_LR_DEFAULT     = 5e-3    # starting point for muon_lr (see sweep_kron_muon_lr.py)
MUON_AUX_LR_DEFAULT = 1e-3    # Adam lr for biases + (when hidden-only) first/last linear weights
LBFGS_OUTER_ROUNDS_DEFAULT = 200   # number of LBFGS.step(closure) calls
LBFGS_MAX_ITER_PER_ROUND_DEFAULT = 50   # max_iter passed to torch LBFGS each call
LBFGS_HESS_EVERY_OUTER_DEFAULT = 1      # full Hessian every N outer rounds (and last)
LBFGS_LR        = 1.0
LBFGS_HIST      = 100

TOP_K_MAX    = 100
LANCZOS_ITER = 160
SLQ_ITER     = 100
SLQ_RUNS     = 1
ZD_EPS       = 1e-10

OUT_ROOT = os.path.join(ROOT, 'output', 'exp_conv_d4_curve')

COMPS = ['total', 'pde', 'bc', 'ic', 'BIC']
COMP_LOSS_KEY = {
    'total': None,
    'pde':   'res',
    'bc':    'bc',
    'ic':    'ic',
    'BIC':   'data',
}

OVERLAP_COMPS = ['total', 'pde', 'bc', 'ic']
# Unordered pairs among {total, pde, bc, ic} → C(4,2)=6 overlaps (exclude BIC pairs).
OVERLAP_PAIRS = [
    (OVERLAP_COMPS[i], OVERLAP_COMPS[j])
    for i in range(len(OVERLAP_COMPS))
    for j in range(i + 1, len(OVERLAP_COMPS))
]


def run_dir(beta: float, width: int, num_res: int, seed: int, mode: str) -> str:
    return os.path.join(
        OUT_ROOT,
        f'convection_beta_{float(beta)}_nf{int(num_res)}_w{int(width)}'
        f'_d{NUM_LAYERS}_seed{int(seed)}',
        str(mode),
    )


def subspace_overlap(Q1: np.ndarray, Q2: np.ndarray, k: int) -> float:
    if k <= 0:
        return float('nan')
    A = Q1[:, :k].T @ Q2[:, :k]
    return float(np.sum(A ** 2)) / k


def _ritz_subspace_scalars(eigvals_k: np.ndarray) -> tuple[float, float, float, float]:
    """From ZD-truncated Ritz eigenvalues (descending), return
    (λ_max, λ_min, stable_rank, cond) with stable_rank = (∑λ²)/λ_max²."""
    ev = np.asarray(eigvals_k, dtype=np.float64).ravel()
    if ev.size == 0:
        return (float('nan'),) * 4
    lam_max = float(ev[0])
    lam_min = float(ev[-1])
    if lam_max <= 0 or not np.isfinite(lam_max):
        return (lam_max, lam_min, float('nan'), float('nan'))
    stab = float(np.sum(ev ** 2) / (lam_max ** 2))
    cond = (lam_max / lam_min) if lam_min > 1e-30 else float('nan')
    return (lam_max, lam_min, stab, cond)


def _hessian_bundle(model, x, t, loss_func, torch_mod, global_step: int):
    """Return flat dict: k_zd_*, lam_max/min/stab_rank/cond_*, ov_*_*."""
    k_zd, eigvecs_full, spectral = {}, {}, {}
    P = None
    t0 = time.time()
    for comp in COMPS:
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])
        h = hessian_cls(
            model, predict, loss_func, data=(xf, tf),
            device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])
        if P is None:
            P = sum(p.numel() for p in h.params)
        torch_mod.manual_seed(int(global_step) * 7919 + hash(comp) % 997)
        out = pick_k_zd(
            h, top_k_max=TOP_K_MAX, eps_ratio=ZD_EPS,
            lanczos_iter=LANCZOS_ITER, slq_iter=SLQ_ITER, slq_runs=SLQ_RUNS,
            reorth='cgs2', final_qr=True)
        k_zd[comp] = int(out['k'])
        eigvecs_full[comp] = np.asarray(out['eigvecs_full'])
        evk = np.asarray(out['eigvals'])
        lm, ln, sr, cd = _ritz_subspace_scalars(evk)
        spectral[f'lam_max_{comp}'] = lm
        spectral[f'lam_min_{comp}'] = ln
        spectral[f'stab_rank_{comp}'] = sr
        spectral[f'cond_{comp}'] = cd

    flat = {f'k_zd_{c}': k_zd[c] for c in COMPS}
    flat.update(spectral)
    for a, b in OVERLAP_PAIRS:
        kp = min(k_zd[a], k_zd[b])
        flat[f'ov_{a}_{b}'] = subspace_overlap(
            eigvecs_full[a], eigvecs_full[b], kp)
        flat[f'kpair_{a}_{b}'] = float(kp)

    flat['_hess_wall_s'] = time.time() - t0
    flat['_hess_num_param'] = float(P)
    return flat


def eval_losses(model, x, t, loss_func):
    """Scalars detached after; forward/loss keep grad so convection ``grad(u,x)`` works."""
    model.eval()
    with torch.enable_grad():
        out = predict(x, t, model)
        lr, lb, li = loss_func(x, t, out)
        tot = lr + lb + li
    return (float(tot.detach().cpu()),
            float(lr.detach().cpu()),
            float(lb.detach().cpu()),
            float(li.detach().cpu()))


def eval_test_l2re(model, beta, x_train_tpl, t_train_tpl, data_params,
                   x_range, t_range):
    """Same test-resolution convention as run_paper_analysis.main_train tail."""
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


def adam_step(model, opt, x, t, loss_func):
    model.train()
    opt.zero_grad()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    (lr + lb + li).backward()
    opt.step()


def lbfgs_round_step(model, opt, x, t, loss_func):
    """One ``LBFGS.step(closure)`` (uses ``max_iter`` set on ``opt``)."""
    model.train()

    def closure():
        opt.zero_grad()
        out = predict(x, t, model)
        lr, lb, li = loss_func(x, t, out)
        loss = lr + lb + li
        loss.backward()
        return loss

    opt.step(closure)


def one_soap_step(model, opt, x, t, loss_func):
    model.train()
    opt.zero_grad()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    (lr + lb + li).backward()
    opt.step()


def one_step_step(model, opt, x, t, loss_func):
    """Generic single-step path for Adam-style optimizers (Kron, Muon, …)."""
    model.train()
    opt.zero_grad()
    out = predict(x, t, model)
    lr, lb, li = loss_func(x, t, out)
    (lr + lb + li).backward()
    opt.step()


def _append_row(rows: list, **kw):
    rows.append(dict(kw))


def _maybe_hessian(model, x, t, loss_func, torch_mod, step: int, do: bool):
    if not do:
        return {}
    return _hessian_bundle(model, x, t, loss_func, torch_mod, step)


VALID_MODES = frozenset({'adam', 'lbfgs', 'soap', 'kron', 'muon'})


def _run_has_final_overlap(od: str) -> bool:
    """True if ``history.npz`` exists with at least one finite overlap row (end probe)."""
    hp = os.path.join(od, 'history.npz')
    if not os.path.isfile(hp):
        return False
    try:
        z = np.load(hp)
        if 'ov_total_pde' not in z.files or len(z['train_loss']) < 1:
            return False
        for i in range(len(z['train_loss']) - 1, -1, -1):
            if np.isfinite(float(z['ov_total_pde'][i])):
                return True
    except Exception:
        return False
    return False


def parse_modes(s: str) -> list[str]:
    t = (s or '').strip()
    if not t:
        return ['adam', 'lbfgs', 'soap']
    out = [x.strip().lower() for x in t.split(',') if x.strip()]
    bad = [m for m in out if m not in VALID_MODES]
    if bad:
        raise SystemExit(f'Unknown --modes {bad!r}; allowed {sorted(VALID_MODES)}')
    return out


# Modes that share the "Adam-style" loop (no closure, single .step()).
SINGLE_STEP_MODES = frozenset({'soap', 'kron', 'muon'})


def run_single_mode(
    beta: float,
    width: int,
    num_res: int,
    seed: int,
    mode: str,
    dry_run: bool,
    adam_steps: int,
    soap_steps: int,
    hessian_every: int,
    lbfgs_outer_rounds: int,
    lbfgs_max_iter: int,
    lbfgs_hess_every_outer: int,
    mid_hessian: bool,
    loss_log_every: int,
    skip_existing: bool,
    kron_steps: int = 0,
    muon_steps: int = 0,
    kron_lr: float = KRON_LR_DEFAULT,
    muon_lr: float = MUON_LR_DEFAULT,
    muon_aux_lr: float = MUON_AUX_LR_DEFAULT,
    no_hessian: bool = False,
    kron_precond_lr: Optional[float] = None,
    kron_precond_update_prob: Optional[float] = None,
) -> bool:
    mode = str(mode).lower()
    if mode not in VALID_MODES:
        raise ValueError(mode)
    lle = max(1, int(loss_log_every))
    nh = bool(no_hessian)
    od = run_dir(beta, width, num_res, seed, mode)
    soap_budget = soap_steps if soap_steps > 0 else SOAP_STEPS_DEFAULT
    kron_budget = kron_steps if kron_steps > 0 else KRON_STEPS_DEFAULT
    muon_budget = muon_steps if muon_steps > 0 else MUON_STEPS_DEFAULT

    def _budget_for(m: str) -> int:
        if m == 'soap':
            return soap_budget
        if m == 'kron':
            return kron_budget
        if m == 'muon':
            return muon_budget
        return adam_steps

    if dry_run:
        extra = ''
        if mode in SINGLE_STEP_MODES:
            extra = f'  {mode}_budget={_budget_for(mode)}'
        if mode == 'lbfgs':
            extra = (f'  lbfgs_outer={lbfgs_outer_rounds}×max_iter={lbfgs_max_iter}  '
                     f'hess_every_outer={lbfgs_hess_every_outer}')
        mh = ('no_hessian' if nh else ('mid_hessian' if mid_hessian else 'hess_end_only'))
        print(f'[dry] {mode} → {od}  adam_steps={adam_steps}  {mh}  hessian_every={hessian_every}{extra}',
              flush=True)
        return True

    if skip_existing and _run_has_final_overlap(od):
        print(f'  [skip] done → {od}', flush=True)
        return True

    os.makedirs(od, exist_ok=True)
    ck = os.path.join(od, 'checkpoints')
    os.makedirs(ck, exist_ok=True)

    rows: list[dict] = []

    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=width, out_dim=1,
                 num_layer=NUM_LAYERS).to(DEVICE)
    model.apply(init_weights)

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    set_random_seed(DATA_SEED)
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=int(num_res), device=DEVICE)

    with open(os.path.join(od, 'model_config.json'), 'w') as f:
        json.dump({
            'mode': mode,
            'hidden_dim': width, 'num_layer': NUM_LAYERS,
            'beta': beta, 'num_res': num_res, 'seed': seed,
            'adam_steps': adam_steps,
            'soap_steps': soap_budget if mode == 'soap' else soap_steps,
            'kron_steps': kron_budget if mode == 'kron' else kron_steps,
            'muon_steps': muon_budget if mode == 'muon' else muon_steps,
            'kron_lr': float(kron_lr),
            'kron_precond_lr': kron_precond_lr,
            'kron_precond_update_prob': kron_precond_update_prob,
            'muon_lr': float(muon_lr),
            'muon_aux_lr': float(muon_aux_lr),
            'muon_pinn_hidden_only': True,
            'hessian_every': hessian_every,
            'soap_steps_default': SOAP_STEPS_DEFAULT,
            'kron_steps_default': KRON_STEPS_DEFAULT,
            'muon_steps_default': MUON_STEPS_DEFAULT,
            'lbfgs_outer_rounds': int(lbfgs_outer_rounds),
            'lbfgs_max_iter': int(lbfgs_max_iter),
            'lbfgs_hess_every_outer': int(lbfgs_hess_every_outer),
            'mid_hessian': bool(mid_hessian),
            'no_hessian': bool(nh),
            'loss_log_every': int(lle),
        }, f, indent=2)

    def record(phase: str, step: int, do_hess: bool):
        lt, lp, lb_, li_ = eval_losses(model, x, t, loss_func)
        te = eval_test_l2re(model, beta, x, t, data_params, x_range, t_range)
        rec = dict(phase=phase, step=int(step), train_loss=lt,
                   loss_pde=lp, loss_bc=lb_, loss_ic=li_, test_l2re=te)
        rec.update(_maybe_hessian(model, x, t, loss_func, torch, step, do_hess))
        _append_row(rows, **rec)

    tag = f'[{beta} w={width} nf={num_res} s={seed} {mode}]'

    if mode == 'adam':
        print(f'  {tag}  record @0', flush=True)
        record('adam', 0, do_hess=bool(mid_hessian) and not nh)
        torch.save(model.state_dict(), os.path.join(ck, 'ckpt_000000.pt'))
        adam = torch.optim.Adam(model.parameters(), lr=ADAM_LR)
        t0 = time.time()
        for s in range(1, adam_steps + 1):
            adam_step(model, adam, x, t, loss_func)
            log_loss = (s % lle == 0) or (s == adam_steps)
            if nh:
                log_hess = False
            elif mid_hessian:
                log_hess = (s % hessian_every == 0) or (s == adam_steps)
            else:
                log_hess = s == adam_steps
            if log_loss or log_hess:
                print(f'  {tag}  adam {s}/{adam_steps}  hess={log_hess}', flush=True)
                record('adam', s, do_hess=log_hess)
            if log_hess or s == adam_steps:
                torch.save(model.state_dict(), os.path.join(ck, f'ckpt_{s:06d}.pt'))
        print(f'  {tag}  Adam wall {time.time()-t0:.0f}s', flush=True)

    elif mode == 'lbfgs':
        model.load_state_dict({k: v.clone() for k, v in init_sd.items()})
        print(f'  {tag}  L-BFGS {lbfgs_outer_rounds}×step (max_iter={lbfgs_max_iter}) …',
              flush=True)
        record('lbfgs', 0, do_hess=bool(mid_hessian) and not nh)
        torch.save(model.state_dict(), os.path.join(ck, 'ckpt_round0000.pt'))
        lbfgs = LBFGS(
            model.parameters(), lr=LBFGS_LR, max_iter=int(lbfgs_max_iter),
            history_size=LBFGS_HIST, line_search_fn='strong_wolfe')
        t0 = time.time()
        R = int(lbfgs_outer_rounds)
        heo = max(1, int(lbfgs_hess_every_outer))
        for r in range(1, R + 1):
            lbfgs_round_step(model, lbfgs, x, t, loss_func)
            if nh:
                do_hess = False
            elif mid_hessian:
                do_hess = (r % heo == 0) or (r == R)
            else:
                do_hess = r == R
            if r <= 3 or r % 20 == 0 or r == R or (mid_hessian and do_hess):
                print(f'  {tag}  lbfgs round {r}/{R}  hess={do_hess}', flush=True)
            record('lbfgs', r, do_hess=do_hess)
            if do_hess or r == R:
                torch.save(model.state_dict(),
                           os.path.join(ck, f'ckpt_round{r:04d}.pt'))
        print(f'  {tag}  L-BFGS wall {time.time()-t0:.0f}s', flush=True)

    elif mode in SINGLE_STEP_MODES:
        model.load_state_dict({k: v.clone() for k, v in init_sd.items()})
        if mode == 'soap':
            opt = get_opt('soap', {
                'lr': 3e-3,
                'weight_decay': 0.0,
                'precondition_frequency': 10,
            }, model.parameters())
            budget = soap_budget
            label = 'SOAP'
        elif mode == 'kron':
            kron_kw: dict = {
                'lr': float(kron_lr),
                'b1': 0.9,
                'weight_decay': 0.0,
                'memory_save_mode': None,
                'merge_dims': True,
                'precond_dtype': torch.float32,
            }
            if kron_precond_lr is not None:
                kron_kw['precond_lr'] = float(kron_precond_lr)
            if kron_precond_update_prob is not None:
                kron_kw['preconditioner_update_probability'] = float(
                    kron_precond_update_prob)
            opt = get_opt('kron', kron_kw, list(model.parameters()))
            budget = kron_budget
            pl = '' if kron_precond_lr is None else f', precond_lr={kron_precond_lr:g}'
            pu = '' if kron_precond_update_prob is None else (
                f', pupd={kron_precond_update_prob:g}')
            label = f'Kron(lr={kron_lr:g}{pl}{pu})'
        else:  # muon
            opt = get_opt('muon', {
                'muon_lr': float(muon_lr),
                'muon_momentum': 0.95,
                'muon_weight_decay': 0.0,
                'adam_lr': float(muon_aux_lr),
                'adam_betas': (0.9, 0.999),
                'adam_eps': 1e-10,
                'adam_weight_decay': 0.0,
                'pinn_hidden_muon_only': True,
            }, list(model.parameters()), model=model)
            budget = muon_budget
            label = f'Muon(lr={muon_lr:g}, aux={muon_aux_lr:g})'
        print(f'  {tag}  {label} ×{budget} …', flush=True)
        record(mode, 0, do_hess=bool(mid_hessian) and not nh)
        torch.save(model.state_dict(), os.path.join(ck, 'ckpt_000000.pt'))
        t0 = time.time()
        for s in range(1, budget + 1):
            one_step_step(model, opt, x, t, loss_func)
            log_loss = (s % lle == 0) or (s == budget)
            if nh:
                log_hess = False
            elif mid_hessian:
                log_hess = (s % hessian_every == 0) or (s == budget)
            else:
                log_hess = s == budget
            if log_loss or log_hess:
                print(f'  {tag}  {mode} {s}/{budget}  hess={log_hess}', flush=True)
                record(mode, s, do_hess=log_hess)
            if log_hess or s == budget:
                torch.save(model.state_dict(), os.path.join(ck, f'ckpt_{s:06d}.pt'))
        print(f'  {tag}  {label} wall {time.time()-t0:.0f}s', flush=True)

    keys = sorted({k for r in rows for k in r})
    pack = {}
    for k in keys:
        vals = [r.get(k) for r in rows]
        if k == 'phase':
            pack[k] = np.array(vals, dtype=str)
        else:
            pack[k] = np.asarray(vals, dtype=np.float64)
    np.savez_compressed(os.path.join(od, 'history.npz'), **pack)

    title = (f'{mode.upper()}  β={beta:g}  w={width}  n_res={num_res}  seed={seed}')
    _plot_curves(rows, os.path.join(od, 'curve.png'), title=title)
    _plot_spectral(rows, os.path.join(od, 'curve_spectral.png'), title=title)
    print(f'  ✓ saved → {od}', flush=True)
    return True


def _plot_curves(rows, path, title):
    if not rows:
        return
    xs, lt, lp, lb_, li_, te = [], [], [], [], [], []
    k_series = {c: [] for c in COMPS}
    ov_series = {f'ov_{a}_{b}': [] for a, b in OVERLAP_PAIRS}

    for r in rows:
        st = int(r['step'])
        xs.append(float(st))
        lt.append(r['train_loss'])
        lp.append(r['loss_pde'])
        lb_.append(r['loss_bc'])
        li_.append(r['loss_ic'])
        te.append(r['test_l2re'])
        for c in COMPS:
            k_series[c].append(float(r.get(f'k_zd_{c}', np.nan)))
        for a, b in OVERLAP_PAIRS:
            key = f'ov_{a}_{b}'
            ov_series[key].append(float(r.get(key, np.nan)))

    cmap_k = plt.cm.tab10(np.linspace(0, 1, max(len(COMPS), 2)))
    cmap_ov = plt.cm.tab20(np.linspace(0, 1, max(len(OVERLAP_PAIRS), 2)))

    fig, axes = plt.subplots(
        4, 1, figsize=(11, 14.0), sharex=True,
        gridspec_kw={'height_ratios': [1.0, 1.0, 1.15, 2.2]},
    )

    axes[0].plot(xs, lt, label='total', lw=1.2)
    axes[0].plot(xs, lp, label='pde', lw=1.0, alpha=0.85)
    axes[0].plot(xs, lb_, label='bc', lw=1.0, alpha=0.85)
    axes[0].plot(xs, li_, label='ic', lw=1.0, alpha=0.85)
    axes[0].set_ylabel('train loss')
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title(title, fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(xs, te, color='darkred', lw=1.2)
    axes[1].set_ylabel('test L²-RE')
    axes[1].grid(True, alpha=0.3)

    for i, c in enumerate(COMPS):
        axes[2].plot(
            xs, k_series[c], color=cmap_k[i % len(cmap_k)], marker='o', ms=2,
            lw=1.0, label=c, alpha=0.9)
    axes[2].set_ylabel('k_ZD')
    axes[2].legend(ncol=5, fontsize=7, loc='upper right')
    axes[2].grid(True, alpha=0.3)

    ax_ov = axes[3]
    for idx, (a, b) in enumerate(OVERLAP_PAIRS):
        key = f'ov_{a}_{b}'
        ys = np.asarray(ov_series[key], dtype=np.float64)
        lab = f'{a}↔{b}'
        ax_ov.plot(xs, ys, color=cmap_ov[idx % len(cmap_ov)], marker='o', ms=2.5,
                   lw=1.0, label=lab, alpha=0.9)
    ax_ov.set_ylabel('subspace overlap')
    ax_ov.set_xlabel('step (Adam/SOAP) or L-BFGS outer round')
    ax_ov.set_ylim(-0.03, 1.05)
    ax_ov.grid(True, alpha=0.3)
    ax_ov.legend(ncol=2, fontsize=7, loc='upper center',
                 bbox_to_anchor=(0.5, -0.22), frameon=True)

    fig.tight_layout(rect=[0, 0.18, 1, 1])
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


def _plot_spectral(rows, path, title):
    if not rows:
        return
    xs = [float(r['step']) for r in rows]
    cmap = plt.cm.tab10(np.linspace(0, 1, max(len(COMPS), 2)))
    metrics = [
        ('lam_max', r'$\lambda_{\max}$ (ZD subspace)'),
        ('lam_min', r'$\lambda_{\min}$ (ZD subspace)'),
        ('stab_rank', r'stable rank $(\sum\lambda_i^2)/\lambda_{\max}^2$'),
        ('cond', 'cond. nb. $\\lambda_{\\max}/\\lambda_{\\min}$'),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(11, 12.0), sharex=True)
    for ax, (prefix, ylab) in zip(axes, metrics):
        for i, c in enumerate(COMPS):
            key = f'{prefix}_{c}'
            ys = [float(r.get(key, np.nan)) for r in rows]
            ax.plot(xs, ys, color=cmap[i % len(cmap)], lw=1.0, marker='o', ms=2,
                    label=c, alpha=0.9)
        ax.set_ylabel(ylab, fontsize=9)
        ax.grid(True, alpha=0.3)
    axes[0].set_title(title + '  — Hessian probes', fontsize=11)
    axes[0].legend(ncol=5, fontsize=7, loc='upper right')
    axes[-1].set_xlabel('train step / L-BFGS outer round')
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


# Mode metadata used by ``plot_overlap_agg_setup``.  Three groups:
#
# * ``optimizers`` — single-optimizer-from-init runs (5 modes, solid lines).
# * ``AL``        — Adam→LBFGS chase variants (4 modes incl. plain MLP A+L
#                   baseline + 3 tricks).  Solid lines because each is in
#                   its own figure.
# * ``all``       — both groups in one figure (legacy combined view).
_MODE_META = {
    'adam':       dict(label='Adam',              color='C0', ls='-',  group='optimizers'),
    'lbfgs':      dict(label='L-BFGS',            color='C1', ls='-',  group='optimizers'),
    'soap':       dict(label='SOAP',              color='C2', ls='-',  group='optimizers'),
    'kron':       dict(label='Kron',              color='C3', ls='-',  group='optimizers'),
    'muon':       dict(label='Muon',              color='C4', ls='-',  group='optimizers'),
    'mlp':        dict(label='MLP (A+L)',         color='C0', ls='-',  group='AL'),
    'curriculum': dict(label='Curriculum (A+L)',  color='C5', ls='-',  group='AL'),
    'fourier_x':  dict(label='Fourier_x (A+L)',   color='C6', ls='-',  group='AL'),
    'pikan':      dict(label='PIKAN (A+L)',       color='C8', ls='-',  group='AL'),
}


def plot_overlap_agg_setup(
    setup_dir: str,
    out_name: str | None = None,
    dpi: int = 130,
    group: str = 'all',
) -> bool:
    """
    For one convection grid folder (parent of ``adam/``, ``lbfgs/``, ``soap/``, …),
    write a **5×1** figure (shared normalized progress ``x ∈ [0,1]``):

    * Row 1: **train loss** (``train_loss`` from ``history.npz``) — one curve per mode.
    * Row 2: **test L² relative error** (``test_l2re``).
    * Rows 3–5: **mean / max / min** over the 6 subspace overlap pairs.

    ``group`` selects which modes are drawn:

    * ``'optimizers'`` — Adam / L-BFGS / SOAP / Kron / Muon (single-optimizer-from-init).
    * ``'AL'``         — MLP / Curriculum / Fourier_x / PIKAN (all Adam→LBFGS chase).
    * ``'all'``        — every available mode in one figure (legacy combined view;
                         AL modes drawn dashed to distinguish from optimizers).

    ``out_name`` defaults to a group-specific filename when ``None``.

    The horizontal axis is **normalized progress** in ``[0, 1]`` for each optimizer:
    ``step / budget`` from ``model_config.json`` (``adam_steps``, ``soap_steps``,
    ``lbfgs_outer_rounds``, …), so different step/round counts align visually.
    """
    ov_keys = [f'ov_{a}_{b}' for a, b in OVERLAP_PAIRS]
    if group == 'optimizers':
        active_modes = [m for m, meta in _MODE_META.items() if meta['group'] == 'optimizers']
        default_name = 'overlap_agg_optimizers.png'
        suptitle_tag = 'single optimizers'
        legend_ncol  = 3
    elif group == 'AL':
        active_modes = [m for m, meta in _MODE_META.items() if meta['group'] == 'AL']
        default_name = 'overlap_agg_AL.png'
        suptitle_tag = 'Adam→LBFGS variants'
        legend_ncol  = 2
    elif group == 'all':
        active_modes = list(_MODE_META.keys())
        default_name = 'overlap_agg_avg_max_min.png'
        suptitle_tag = 'optimizers + Adam→LBFGS variants'
        legend_ncol  = 4
    else:
        raise ValueError(f'unknown group {group!r}')
    if out_name is None:
        out_name = default_name
    modes       = active_modes
    mode_labels = [_MODE_META[m]['label'] for m in modes]
    colors      = [_MODE_META[m]['color'] for m in modes]
    # In the combined view, dash-out AL modes so they read against the solid
    # optimizer lines.  In single-group views all curves are solid for clarity.
    if group == 'all':
        linestyles = ['--' if _MODE_META[m]['group'] == 'AL' else '-' for m in modes]
    else:
        linestyles = [_MODE_META[m]['ls'] for m in modes]
    cfg_key_for = {
        'adam':  'adam_steps',
        'soap':  'soap_steps',
        'kron':  'kron_steps',
        'muon':  'muon_steps',
        'lbfgs': 'lbfgs_outer_rounds',
        # AL modes write a continuous step counter (Adam steps then LBFGS
        # outer rounds), so ``cfg_key_for.get`` returns ``None`` and
        # ``_budget_denom`` falls back to ``max(step)`` — which equals
        # ``adam_steps + lbfgs_outer_rounds`` and normalizes correctly.
    }

    def _budget_denom(mode: str, z) -> float:
        cfg_path = os.path.join(setup_dir, mode, 'model_config.json')
        st = np.asarray(z['step'], dtype=np.float64)
        fall = float(np.nanmax(st)) if st.size and np.isfinite(np.nanmax(st)) else 1.0
        if fall <= 0:
            fall = 1.0
        if not os.path.isfile(cfg_path):
            return fall
        with open(cfg_path, 'r') as f:
            cfg = json.load(f)
        v = cfg.get(cfg_key_for.get(mode))
        if v is not None and float(v) > 0:
            return float(v)
        return fall

    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                            np.ndarray | None, np.ndarray | None]] = {}
    for mode in modes:
        p = os.path.join(setup_dir, mode, 'history.npz')
        if not os.path.isfile(p):
            continue
        z = np.load(p, allow_pickle=True)
        if 'step' not in z.files:
            continue
        cols = [np.asarray(z[k], dtype=np.float64) for k in ov_keys if k in z.files]
        if not cols:
            continue
        M = np.column_stack(cols)
        steps = np.asarray(z['step'], dtype=np.float64)
        denom = _budget_denom(mode, z)
        xn = np.clip(steps / denom, 0.0, 1.0)
        tl = (np.asarray(z['train_loss'], dtype=np.float64)
               if 'train_loss' in z.files else None)
        te = (np.asarray(z['test_l2re'], dtype=np.float64)
              if 'test_l2re' in z.files else None)
        series[mode] = (
            xn,
            np.nanmean(M, axis=1),
            np.nanmax(M, axis=1),
            np.nanmin(M, axis=1),
            tl,
            te,
        )

    if not series:
        return False

    fig, axes = plt.subplots(
        5, 1, figsize=(10, 12.0), sharex=True,
        gridspec_kw={'height_ratios': [1.0, 1.0, 1.05, 1.05, 1.05]},
    )

    # --- train loss (log scale) ---
    ax_tl = axes[0]
    for mode, lab, c, ls in zip(modes, mode_labels, colors, linestyles):
        if mode not in series:
            continue
        tl = series[mode][4]
        if tl is None:
            continue
        ax_tl.plot(series[mode][0], np.maximum(tl, 1e-16),
                   lw=1.1, color=c, ls=ls, label=lab, alpha=0.95)
    ax_tl.set_ylabel('train loss', fontsize=9)
    ax_tl.set_yscale('log')
    ax_tl.grid(True, alpha=0.3, which='both')
    ax_tl.legend(loc='upper right', fontsize=8, ncol=legend_ncol)

    # --- test L²-RE (log scale) ---
    ax_te = axes[1]
    for mode, lab, c, ls in zip(modes, mode_labels, colors, linestyles):
        if mode not in series:
            continue
        te = series[mode][5]
        if te is None:
            continue
        ax_te.plot(series[mode][0], np.maximum(te, 1e-16),
                   lw=1.1, color=c, ls=ls, label=lab, alpha=0.95)
    ax_te.set_ylabel('test L²-RE', fontsize=9)
    ax_te.set_yscale('log')
    ax_te.grid(True, alpha=0.3, which='both')
    ax_te.legend(loc='upper right', fontsize=8, ncol=legend_ncol)

    y_labels = [
        'mean(6 ov. pairs)',
        'max(6 ov. pairs)',
        'min(6 ov. pairs)',
    ]
    stat_idx = [1, 2, 3]  # into tuple (xn, mean, max, min, tl, te)

    for row, ax, ylab, j in zip(range(3), axes[2:], y_labels, stat_idx):
        for mode, lab, c, ls in zip(modes, mode_labels, colors, linestyles):
            if mode not in series:
                continue
            t = series[mode]
            ax.plot(t[0], t[j], lw=1.1, color=c, ls=ls, label=lab, alpha=0.95)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc='upper right', fontsize=8, ncol=legend_ncol)
    base = os.path.basename(os.path.normpath(setup_dir))
    fig.suptitle(
        f'{base}  — train / test / overlap  ({suptitle_tag})',
        fontsize=11, y=1.01,
    )
    if group == 'optimizers':
        xlab = 'normalized progress  (Adam/SOAP/Kron/Muon: step / step-budget;  L-BFGS: outer / outer-budget)'
    elif group == 'AL':
        xlab = 'normalized progress  (combined Adam-step + LBFGS-round counter / total)'
    else:
        xlab = ('normalized progress  (optimizers: step / step-budget or outer / outer-budget;  '
                'AL variants (dashed): combined Adam-step + LBFGS-round counter / total)')
    axes[-1].set_xlabel(xlab, fontsize=9)
    fig.tight_layout()
    out = os.path.join(setup_dir, out_name)
    fig.savefig(out, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'  [overlap_agg] saved → {out}', flush=True)
    return True


def all_grid_runs():
    for b in BETAS:
        for w in WIDTHS:
            for nf in NUM_RES:
                for s in SEEDS:
                    yield b, w, nf, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--workers', type=int, default=6,
                    help='Parallel thread workers when running the full grid (default 6). '
                         'Use 1 for sequential.')
    ap.add_argument(
        '--modes', type=str, default='adam,lbfgs,soap',
        help='Comma-separated subset of {adam,lbfgs,soap}; each mode is a '
             'standalone run from the same init, in its own subdirectory.')
    ap.add_argument(
        '--hessian-every', type=int, default=None,
        help=f'With --mid-hessian: Adam/SOAP full Hessian every N train steps '
             f'(default {HESSIAN_EVERY}). Ignored when Hessian is end-of-mode only.')
    ap.add_argument(
        '--lbfgs-outer-rounds', type=int, default=LBFGS_OUTER_ROUNDS_DEFAULT,
        help='L-BFGS: number of sequential LBFGS.step(closure) calls (outer rounds).')
    ap.add_argument(
        '--lbfgs-max-iter', type=int, default=LBFGS_MAX_ITER_PER_ROUND_DEFAULT,
        help='L-BFGS: PyTorch max_iter **per** outer round (each .step).')
    ap.add_argument(
        '--mid-hessian', action='store_true',
        help='Also run full Hessian during training (Adam/SOAP: every --hessian-every; '
             'L-BFGS: every --lbfgs-hess-every-outer). Default is end-of-mode only (fast).')
    ap.add_argument(
        '--no-hessian', action='store_true',
        help='Never run Hessian / overlap (overrides --mid-hessian and end-of-train probes). '
             'Still logs train loss / test L²RE and saves checkpoints at each mode end.')
    ap.add_argument(
        '--lbfgs-hess-every-outer', type=int, default=LBFGS_HESS_EVERY_OUTER_DEFAULT,
        help='L-BFGS: with --mid-hessian, full Hessian every N outer rounds (and always '
             'on last round). Ignored when --mid-hessian is off.')
    ap.add_argument(
        '--soap-steps', type=int, default=0,
        help=f'SOAP steps; 0 → use SOAP_STEPS_DEFAULT={SOAP_STEPS_DEFAULT} (not Adam length). '
             f'Set explicitly e.g. 40000 to match Adam.')
    ap.add_argument(
        '--kron-steps', type=int, default=0,
        help=f'PSGD-Kron steps; 0 → KRON_STEPS_DEFAULT={KRON_STEPS_DEFAULT}.')
    ap.add_argument(
        '--kron-lr', type=float, default=KRON_LR_DEFAULT,
        help=f'PSGD-Kron learning rate (default {KRON_LR_DEFAULT:g}, tuned on β=30 cell).')
    ap.add_argument(
        '--kron-precond-lr', type=float, default=None,
        help='Optional PSGD-Kron precond_lr passed to get_opt (library default if omitted).')
    ap.add_argument(
        '--kron-precond-update-prob', type=float, default=None,
        help='Optional preconditioner_update_probability in (0,1]; library default if omitted.',
    )
    ap.add_argument(
        '--muon-steps', type=int, default=0,
        help=f'Muon steps; 0 → MUON_STEPS_DEFAULT={MUON_STEPS_DEFAULT}.')
    ap.add_argument(
        '--muon-lr', type=float, default=MUON_LR_DEFAULT,
        help=f'Muon learning rate (default {MUON_LR_DEFAULT:g}, tuned on β=30 cell).')
    ap.add_argument(
        '--muon-aux-lr', type=float, default=MUON_AUX_LR_DEFAULT,
        help='Muon auxiliary Adam lr: biases and (with default hidden-only Muon) first/last '
             f'linear weights (default {MUON_AUX_LR_DEFAULT:g}, matches ADAM_LR).')
    ap.add_argument('--adam-steps', type=int, default=ADAM_STEPS,
                    help='Adam training steps.')
    ap.add_argument(
        '--loss-log-every', type=int, default=None,
        help=f'Adam/SOAP: log train/test (and print) every N steps (default {LOSS_LOG_EVERY}).')
    ap.add_argument('--one', type=str, default='',
                    help='Single cell "beta,width,num_res,seed" e.g. 30,64,5000,0')
    ap.add_argument(
        '--out-root', type=str, default='',
        help='If set, write results under this directory instead of '
             'output/exp_conv_d4_curve (same convection_beta_* / mode layout).')
    ap.add_argument(
        '--skip-existing', action='store_true',
        help='Skip a cell if its mode dir already has history.npz with a final overlap probe '
             '(resume long sweeps).',
    )
    args = ap.parse_args()

    global OUT_ROOT
    _oroot = (args.out_root or '').strip()
    if _oroot:
        OUT_ROOT = os.path.abspath(os.path.expanduser(_oroot))

    modes = parse_modes(args.modes)
    hess_ev = args.hessian_every if args.hessian_every is not None else HESSIAN_EVERY
    lb_or = int(args.lbfgs_outer_rounds)
    lb_mi = int(args.lbfgs_max_iter)
    lb_ho = int(args.lbfgs_hess_every_outer)
    lle = int(args.loss_log_every) if args.loss_log_every is not None else LOSS_LOG_EVERY
    lle = max(1, lle)
    os.makedirs(OUT_ROOT, exist_ok=True)

    mh = bool(args.mid_hessian)
    nh = bool(args.no_hessian)
    sk = bool(args.skip_existing)
    ks = int(args.kron_steps)
    ms = int(args.muon_steps)
    klr = float(args.kron_lr)
    kpl = args.kron_precond_lr
    kpp = args.kron_precond_update_prob
    mlr = float(args.muon_lr)
    malr = float(args.muon_aux_lr)
    jobs = [
        (b, w, nf, s, m, args.soap_steps, args.adam_steps, hess_ev, lb_or, lb_mi, lb_ho,
         mh, lle, sk, ks, ms, klr, mlr, malr, nh, kpl, kpp)
        for b, w, nf, s in all_grid_runs()
        for m in modes
    ]

    if args.one:
        a = [float(x) if '.' in x else int(x) for x in args.one.split(',')]
        beta, w, nf, sd = a[0], int(a[1]), int(a[2]), int(a[3])
        jobs = [
            (beta, w, nf, sd, m, args.soap_steps, args.adam_steps, hess_ev, lb_or, lb_mi, lb_ho,
             mh, lle, sk, ks, ms, klr, mlr, malr, nh, kpl, kpp)
            for m in modes
        ]

    hess_mode = 'none' if nh else ('mid' if mh else 'end_only')
    skip_note = ', skip_existing=on' if sk else ''
    print(
        f'[plan] {len(jobs)} runs (modes={modes}, hessian={hess_mode}, hessian_every={hess_ev}, '
        f'loss_log_every={lle}, lbfgs={lb_or}×max_iter={lb_mi}, hess_every_outer={lb_ho}'
        f'{skip_note}) → {OUT_ROOT}',
        flush=True,
    )
    if args.dry_run:
        for j in jobs:
            (b, w, nf, s, m, ns, ad, he, lo, lm, lho, mid_h, log_ev, skp, kst, mst,
             klr_j, mlr_j, malr_j, nh_j, kpl_j, kpp_j) = j
            run_single_mode(
                b, w, nf, s, m, True, ad, ns, he, lo, lm, lho, mid_h, log_ev, skp,
                kron_steps=kst, muon_steps=mst,
                kron_lr=klr_j, muon_lr=mlr_j, muon_aux_lr=malr_j,
                no_hessian=nh_j,
                kron_precond_lr=kpl_j, kron_precond_update_prob=kpp_j,
            )
        return

    if args.workers <= 1:
        for j in jobs:
            (b, w, nf, s, m, ns, ad, he, lo, lm, lho, mid_h, log_ev, skp, kst, mst,
             klr_j, mlr_j, malr_j, nh_j, kpl_j, kpp_j) = j
            run_single_mode(
                b, w, nf, s, m, False, ad, ns, he, lo, lm, lho, mid_h, log_ev, skp,
                kron_steps=kst, muon_steps=mst,
                kron_lr=klr_j, muon_lr=mlr_j, muon_aux_lr=malr_j,
                no_hessian=nh_j,
                kron_precond_lr=kpl_j, kron_precond_update_prob=kpp_j,
            )
        return

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(
                run_single_mode,
                j[0], j[1], j[2], j[3], j[4], False, j[6], j[5], j[7], j[8], j[9], j[10], j[11], j[12], j[13],
                kron_steps=j[14], muon_steps=j[15],
                kron_lr=j[16], muon_lr=j[17], muon_aux_lr=j[18],
                no_hessian=j[19],
                kron_precond_lr=j[20], kron_precond_update_prob=j[21],
            )
            for j in jobs
        ]
        for f in as_completed(futs):
            f.result()


if __name__ == '__main__':
    main()
