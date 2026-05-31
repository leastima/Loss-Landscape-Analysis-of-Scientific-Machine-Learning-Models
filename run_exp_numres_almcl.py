#!/usr/bin/env python3
"""
run_exp_numres_almcl.py
=======================
Three convection-PDE experiments, each producing one phase plot image:

  1. exp_numres : β × num_res phase plot
       fixed: width=64, depth=4, method=lbfgs, seeds=[0,1,2]
       sweep: β ∈ {10,30,50,100},  num_res ∈ {100, 1000, 5000, 10000}

  2. exp_alm    : β × width phase plot  (ALM training)
       fixed: num_res=10000, depth=4, method=alm (L-BFGS pre-train + ALM refine)
       sweep: β ∈ {10,30,50,100},  width ∈ {16, 64, 256}

  3. exp_cl     : β × width phase plot  (CL training)
       fixed: num_res=10000, depth=4, method=cl (CL warm-up + L-BFGS fine-tune)
       sweep: β ∈ {10,30,50,100},  width ∈ {16, 64, 256}

All experiments run sequentially.  Outputs:
  output/exp_numres/phase_plot.png
  output/exp_alm/phase_plot.png
  output/exp_cl/phase_plot.png

CLI:
  python run_exp_numres_almcl.py                      # full pipeline
  python run_exp_numres_almcl.py --exp numres         # single sub-experiment
  python run_exp_numres_almcl.py --plot-only          # reload CSVs and replot
  python run_exp_numres_almcl.py --overlap-only       # compute missing overlaps only
  python run_exp_numres_almcl.py --aggregate-only     # rebuild CSVs + replot
  python run_exp_numres_almcl.py --dry-run            # print commands only

  # gPINN: per-num_res weight among {1e-5, 1e-2} (β=30, seed=0 calibration), then full phase plot
  python run_exp_numres_almcl.py --exp gpinn --gpinn-pick-w   # calibration only → gpinn_w_choice.json
  python run_exp_numres_almcl.py --exp gpinn                # auto-picks if JSON missing; else uses JSON
  python run_exp_numres_almcl.py --exp gpinn --gpinn-skip-pick  # require existing JSON
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
# Global constants (shared across experiments)
# ══════════════════════════════════════════════════════════════════════════════
ROOT        = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(ROOT, '.venv', 'bin', 'python3')

PDE         = 'convection'
BETAS       = [10, 30, 50, 100]
SEEDS       = [0, 1, 2]
NUM_LAYERS  = 4
TOTAL_EPOCHS = 500
N_SNAPS      = 101

K_VALUES    = [20, 40, 60, 80, 100]

PAIRS_ALL = [('total', 'pde'), ('total', 'bc'), ('total', 'ic'),
             ('pde',   'bc'),  ('pde',  'ic'),  ('bc',   'ic')]
PAIRS_BC  = [('pde', 'bc'), ('pde', 'ic'), ('bc', 'ic')]

OVERLAP_OUT_BASE = os.path.join(ROOT, 'output', 'overlap_item_{k}')

IMPORT_LOCK      = threading.Lock()
IMPORT_HOLD_SECS = 14

# gPINN: compare these weights per num_res (β=30, seed=0) before the full β×num_res grid
GPINN_W_CANDIDATES   = (1e-5, 1e-2)
GPINN_PICK_BETA      = 30.0
GPINN_PICK_SEED      = 0
GPINN_PICK_EPOCHS    = 500   # same budget as main experiment for a fair pick
GPINN_PICK_N_SNAPS   = 21    # enough checkpoints; cheaper than 101

# ── Per-experiment config ──────────────────────────────────────────────────────
# y_values : what's swept on the y-axis of the phase plot
# y_label  : axis label string
# y_key    : 'num_res' or 'width' (used for path construction)
EXP_CONFIGS = {
    'numres': {
        'y_values': [100, 1000, 5000, 10000],
        'y_label':  'num_res',
        'y_key':    'num_res',
        'fixed_width': 64,
        'method':   'lbfgs',
        'out_base': os.path.join(ROOT, 'output', 'exp_numres'),
        'title_extra': 'LBFGS  width=64',
    },
    'alm': {
        'y_values': [16, 64, 256],
        'y_label':  'width',
        'y_key':    'width',
        'fixed_num_res': 10000,
        'method':   'alm',
        'out_base': os.path.join(ROOT, 'output', 'exp_alm'),
        'title_extra': 'ALM (L-BFGS pre-train + ALM iter=50)',
    },
    'alm_numres': {
        # beta × num_res phase plot using ALM (same sweep as 'numres' but with ALM)
        'y_values': [100, 1000, 5000, 10000],
        'y_label':  'num_res',
        'y_key':    'num_res',
        'fixed_width': 64,
        'method':   'alm',
        'out_base': os.path.join(ROOT, 'output', 'exp_alm_numres'),
        'title_extra': 'ALM  width=64  (L-BFGS 500ep + ALM iter=50 max_iter=500)',
        'log_wang': False,
    },
    'cl': {
        'y_values': [16, 64, 256],
        'y_label':  'width',
        'y_key':    'width',
        'fixed_num_res': 10000,
        'method':   'cl',
        'out_base': os.path.join(ROOT, 'output', 'exp_cl'),
        'title_extra': 'CL (warm-up + L-BFGS fine-tune)',
    },
    'gpinn': {
        # Same sweep as numres but uses gPINN; w ∈ {1e-5,1e-2} chosen per num_res (see gpinn_w_choice.json)
        'y_values': [100, 1000, 5000, 10000],
        'y_label':  'num_res',
        'y_key':    'num_res',
        'fixed_width':  64,
        'method':       'gpinn',
        'total_epochs': 500,      # L-BFGS; same epoch budget as 'numres'
        'out_base': os.path.join(ROOT, 'output', 'exp_gpinn'),
        'title_extra': 'gPINN  w∈{1e-5,1e-2} per num_res  width=64',
        'log_wang': False,        # skip Wang trace for speed
        'gpinn_w_map': None,     # int(num_res) -> float w; set by pick or load_json
    },
    'soap': {
        # Same sweep as numres but uses SOAP optimizer (Adam-style; needs more steps)
        'y_values': [100, 1000, 5000, 10000],
        'y_label':  'num_res',
        'y_key':    'num_res',
        'fixed_width':  64,
        'method':       'soap',
        'total_epochs': 5000,     # SOAP needs ~10× more steps than L-BFGS
        'out_base': os.path.join(ROOT, 'output', 'exp_soap'),
        'title_extra': 'SOAP optimizer  width=64',
        'log_wang': False,
        'seeds': [0, 1, 2, 3, 4, 5],  # 6 seeds total; 0-2 already done
    },
}

ALL_EXPS = ['numres', 'alm', 'alm_numres', 'cl', 'gpinn', 'soap']


# ══════════════════════════════════════════════════════════════════════════════
# gPINN: per-num_res weight (1e-5 vs 1e-2) from a short calibration run
# ══════════════════════════════════════════════════════════════════════════════
def gpinn_w_choice_json_path():
    return os.path.join(EXP_CONFIGS['gpinn']['out_base'], 'gpinn_w_choice.json')


def load_gpinn_w_map():
    p = gpinn_w_choice_json_path()
    if not os.path.exists(p):
        return None
    with open(p) as f:
        raw = json.load(f)
    return {int(k): float(v) for k, v in raw.items()}


def save_gpinn_w_map(wmap):
    os.makedirs(os.path.dirname(gpinn_w_choice_json_path()), exist_ok=True)
    out = {str(k): float(v) for k, v in sorted(wmap.items())}
    with open(gpinn_w_choice_json_path(), 'w') as f:
        json.dump(out, f, indent=2)
    print(f'[gPINN] Saved weight map → {gpinn_w_choice_json_path()}', flush=True)
    for nr in sorted(wmap.keys()):
        print(f'         num_res={nr:5d}  →  w={wmap[nr]:.0e}', flush=True)


def _gpinn_suffix_token(w):
    """Folder suffix matching run_paper_analysis: _gpinn_wg1e-05."""
    return f'_gpinn_wg{float(w):.0e}'


def _gpinn_w_for_y(exp, y_val):
    if exp != 'gpinn':
        return None
    m = EXP_CONFIGS['gpinn'].get('gpinn_w_map') or {}
    nr = int(y_val)
    if nr not in m:
        raise KeyError(
            f'gpinn_w_map missing num_res={nr}. Run --gpinn-pick-w or add {gpinn_w_choice_json_path()}')
    return float(m[nr])


def pick_gpinn_w_per_num_res(dry_run=False, force=False):
    """
    For each num_res in gpinn y_values, train β=GPINN_PICK_BETA, seed=GPINN_PICK_SEED
    with w ∈ GPINN_W_CANDIDATES; pick w with lowest test_l2_rel_error.
    """
    cfg   = EXP_CONFIGS['gpinn']
    yvals = cfg['y_values']
    p     = gpinn_w_choice_json_path()
    if not force and os.path.exists(p):
        m = load_gpinn_w_map()
        if m is not None and all(int(nr) in m for nr in yvals):
            print(f'[gPINN] Using existing {p}', flush=True)
            EXP_CONFIGS['gpinn']['gpinn_w_map'] = m
            return m

    print(f'[gPINN] Calibrating w ∈ {GPINN_W_CANDIDATES} per num_res '
          f'(β={GPINN_PICK_BETA}, seed={GPINN_PICK_SEED}, '
          f'{GPINN_PICK_EPOCHS} ep)…', flush=True)
    if dry_run:
        ph = {int(nr): float(GPINN_W_CANDIDATES[0]) for nr in yvals}
        EXP_CONFIGS['gpinn']['gpinn_w_map'] = ph
        print(f'[gPINN] dry-run: placeholder map {ph}', flush=True)
        return ph

    width = cfg['fixed_width']
    best  = {}

    def _one_job(nr, w):
        tok = f'{float(w):.0e}'.replace('-', 'm').replace('+', '')
        sub = os.path.join(cfg['out_base'], '_w_calibration',
                           f'nr{int(nr)}_{tok}')
        cmd = [
            VENV_PYTHON, os.path.join(ROOT, 'run_paper_analysis.py'),
            '--pde', PDE,
            '--param', str(GPINN_PICK_BETA),
            '--seed', str(GPINN_PICK_SEED),
            '--init', 'original',
            '--total-epochs', str(GPINN_PICK_EPOCHS),
            '--n-snaps', str(GPINN_PICK_N_SNAPS),
            '--num-res', str(int(nr)),
            '--hidden-dim', str(width),
            '--num-layers', str(NUM_LAYERS),
            '--out-base', sub,
            '--method', 'gpinn',
            '--w-gpinn', str(w),
            '--skip-density4',
            '--light-snapshots',
            '--keep-last-only',
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f'  [ERR] calib nr={nr} w={w}: rc={proc.returncode}\n{proc.stdout[-800:]}', flush=True)
            return nr, w, float('inf')
        od = os.path.join(
            sub,
            f'convection_beta_{float(GPINN_PICK_BETA)}_nf{int(nr)}'
            f'_w{width}_d{NUM_LAYERS}_seed{GPINN_PICK_SEED}_original{_gpinn_suffix_token(w)}')
        mf = os.path.join(od, 'run_metrics.npz')
        if not os.path.exists(mf):
            return nr, w, float('inf')
        z = np.load(mf)
        l2 = float(z['test_l2_rel_error'])
        return nr, w, l2

    jobs = [(nr, w) for nr in yvals for w in GPINN_W_CANDIDATES]
    results = []  # (nr, w, l2)
    with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        futs = [pool.submit(_one_job, nr, w) for nr, w in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())

    for nr in yvals:
        cand = [(w, l2) for (n, w, l2) in results if n == nr and np.isfinite(l2)]
        if not cand:
            raise RuntimeError(f'gPINN calibration failed for num_res={nr}')
        w_best = min(cand, key=lambda t: t[1])[0]
        best[int(nr)] = float(w_best)

    save_gpinn_w_map(best)
    EXP_CONFIGS['gpinn']['gpinn_w_map'] = best
    return best


# ══════════════════════════════════════════════════════════════════════════════
# Path helpers
# ══════════════════════════════════════════════════════════════════════════════
def _snap_epochs_list(total_epochs=None):
    te = total_epochs if total_epochs is not None else TOTAL_EPOCHS
    return [int(round(te * i / (N_SNAPS - 1))) for i in range(N_SNAPS)]


def run_dir(exp, beta, y_val, seed):
    """Return the run directory for one (exp, beta, y_val, seed) combination."""
    cfg     = EXP_CONFIGS[exp]
    out_base = cfg['out_base']
    method  = cfg['method']

    if method == 'gpinn':
        gw = _gpinn_w_for_y(exp, y_val)
        method_sfx = _gpinn_suffix_token(gw)
    else:
        method_sfx = f'_{method}' if method != 'lbfgs' else ''

    if cfg['y_key'] == 'num_res':
        # y_val = num_res, fixed width
        width = cfg['fixed_width']
        arch  = f'_w{width}_d{NUM_LAYERS}'
        return os.path.join(
            out_base,
            f'convection_beta_{float(beta)}_nf{int(y_val)}{arch}_seed{seed}_original{method_sfx}')
    else:
        # y_val = width, fixed num_res
        nr    = cfg['fixed_num_res']
        arch  = f'_w{int(y_val)}_d{NUM_LAYERS}'
        return os.path.join(
            out_base,
            f'convection_beta_{float(beta)}_nf{int(nr)}{arch}_seed{seed}_original{method_sfx}')


def stem(exp, beta, y_val, seed):
    """Stem string used by compute_overlap_item.py for CSV naming."""
    cfg    = EXP_CONFIGS[exp]
    method = cfg['method']

    if method == 'gpinn':
        gw = _gpinn_w_for_y(exp, y_val)
        method_sfx = _gpinn_suffix_token(gw)
    else:
        method_sfx = f'_{method}' if method != 'lbfgs' else ''

    if cfg['y_key'] == 'num_res':
        width = cfg['fixed_width']
        arch  = f'_w{width}_d{NUM_LAYERS}'
        return f'convection_beta{float(beta):.0f}_nf{int(y_val)}{arch}_seed{seed}_original{method_sfx}'
    else:
        nr   = cfg['fixed_num_res']
        arch = f'_w{int(y_val)}_d{NUM_LAYERS}'
        return f'convection_beta{float(beta):.0f}_nf{int(nr)}{arch}_seed{seed}_original{method_sfx}'


def overlap_csv_path(exp, beta, y_val, seed, k):
    out_dir = OVERLAP_OUT_BASE.format(k=k)
    return os.path.join(out_dir,
                        f'{stem(exp, beta, y_val, seed)}_overlap_item_k{k}.csv')


# ══════════════════════════════════════════════════════════════════════════════
# Completion checks
# ══════════════════════════════════════════════════════════════════════════════
def train_done(exp, beta, y_val, seed):
    cfg     = EXP_CONFIGS[exp]
    od      = run_dir(exp, beta, y_val, seed)
    last_ep = _snap_epochs_list(cfg.get('total_epochs'))[-1]
    return (os.path.exists(os.path.join(od, f'snap_e{last_ep:04d}.npz')) and
            os.path.exists(os.path.join(od, 'run_metrics.npz')))


def overlap_done(exp, beta, y_val, seed):
    return all(os.path.exists(overlap_csv_path(exp, beta, y_val, seed, k))
               for k in K_VALUES)


# ══════════════════════════════════════════════════════════════════════════════
# Subprocess runners
# ══════════════════════════════════════════════════════════════════════════════
def run_one_train(exp, beta, y_val, seed, dry_run=False):
    cfg          = EXP_CONFIGS[exp]
    method       = cfg['method']
    total_epochs = cfg.get('total_epochs', TOTAL_EPOCHS)
    log_wang     = cfg.get('log_wang', True)
    tag          = f'[train {exp} β={beta} y={y_val} s={seed}]'

    if cfg['y_key'] == 'num_res':
        nr    = int(y_val)
        width = cfg['fixed_width']
    else:
        nr    = cfg['fixed_num_res']
        width = int(y_val)

    cmd = [
        VENV_PYTHON, os.path.join(ROOT, 'run_paper_analysis.py'),
        '--pde', PDE,
        '--param', str(float(beta)),
        '--seed', str(seed),
        '--init', 'original',
        '--total-epochs', str(total_epochs),
        '--n-snaps', str(N_SNAPS),
        '--num-res', str(nr),
        '--hidden-dim', str(width),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', cfg['out_base'],
        '--method', method,
        '--skip-density4',
        '--light-snapshots',
        '--keep-last-only',
    ]
    if log_wang:
        cmd.append('--log-wang-alignment')

    if method == 'gpinn':
        cmd.extend(['--w-gpinn', str(_gpinn_w_for_y(exp, y_val))])

    if dry_run:
        print(f'{tag} DRY-RUN: {" ".join(cmd)}', flush=True)
        return True
    print(f'{tag} START', flush=True)
    with IMPORT_LOCK:
        proc = subprocess.Popen(
            cmd, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(IMPORT_HOLD_SECS)
    stdout, _ = proc.communicate()
    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{stdout[-3000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


def run_one_overlap(exp, beta, y_val, seed, dry_run=False):
    cfg    = EXP_CONFIGS[exp]
    method = cfg['method']
    tag    = f'[overlap {exp} β={beta} y={y_val} s={seed}]'

    if cfg['y_key'] == 'num_res':
        nr    = int(y_val)
        width = cfg['fixed_width']
    else:
        nr    = cfg['fixed_num_res']
        width = int(y_val)

    cmd = [
        VENV_PYTHON, os.path.join(ROOT, 'compute_overlap_item.py'),
        '--pde', PDE,
        '--param', str(float(beta)),
        '--seed', str(seed),
        '--init', 'original',
        '--num-res', str(nr),
        '--hidden-dim', str(width),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', cfg['out_base'],
        '--method', method,
        '--last-epoch-only',
        '--k', *[str(k) for k in K_VALUES],
    ]
    if method == 'gpinn':
        cmd.extend(['--w-gpinn', str(_gpinn_w_for_y(exp, y_val))])

    if dry_run:
        print(f'{tag} DRY-RUN: {" ".join(cmd)}', flush=True)
        return True
    print(f'{tag} START', flush=True)
    proc = subprocess.run(
        cmd, cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{proc.stdout[-3000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Metric extraction
# ══════════════════════════════════════════════════════════════════════════════
def _load_overlap_csv(csv_path):
    if not os.path.exists(csv_path):
        return None
    try:
        with open(csv_path, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        last = rows[-1]
        result = {}
        for (c1, c2) in PAIRS_ALL:
            key = f'pair_{c1}_{c2}'
            val = last.get(key)
            result[key] = float(val) if val not in (None, '') else np.nan
        return result
    except Exception as e:
        print(f'  [WARN] {csv_path}: {e}', flush=True)
        return None


def _load_wang_trace(od):
    nan4 = {k: np.nan for k in
            ['wang_intra_last', 'wang_intra_mean', 'wang_inter_last', 'wang_inter_mean']}
    p = os.path.join(od, 'wang_alignment_trace.npz')
    if not os.path.exists(p):
        return nan4
    try:
        z = np.load(p, allow_pickle=True)
        A_intra = np.asarray(z['A_intra'], dtype=np.float64)
        A_inter = np.asarray(z['A_inter'], dtype=np.float64)

        def _last(arr):
            fin = arr[np.isfinite(arr)]
            return float(fin[-1]) if len(fin) else np.nan

        def _mean(arr):
            fin = arr[np.isfinite(arr)]
            return float(np.mean(fin)) if len(fin) else np.nan

        return {
            'wang_intra_last': _last(A_intra),
            'wang_intra_mean': _mean(A_intra),
            'wang_inter_last': _last(A_inter),
            'wang_inter_mean': _mean(A_inter),
        }
    except Exception as e:
        print(f'  [WARN] wang trace {p}: {e}', flush=True)
        return nan4


def metrics_for_seed(exp, beta, y_val, seed):
    od = run_dir(exp, beta, y_val, seed)
    mf = os.path.join(od, 'run_metrics.npz')
    if not os.path.exists(mf):
        return None

    m = np.load(mf, allow_pickle=True)
    result = {
        'train_loss': float(m['train_loss_total']),
        'test_l2re':  float(m['test_l2_rel_error']),
    }
    for k in K_VALUES:
        ov = _load_overlap_csv(overlap_csv_path(exp, beta, y_val, seed, k))
        if ov is None:
            return None
        all_vals = [ov[f'pair_{c1}_{c2}'] for (c1, c2) in PAIRS_ALL]
        bc_vals  = [ov[f'pair_{c1}_{c2}'] for (c1, c2) in PAIRS_BC]
        result[f'avg_ov_all_k{k}'] = float(np.nanmean(all_vals))
        result[f'avg_ov_bc_k{k}']  = float(np.nanmean(bc_vals))
    result.update(_load_wang_trace(od))
    return result


def rebuild_results_table(exp):
    cfg     = EXP_CONFIGS[exp]
    y_vals  = cfg['y_values']
    exp_seeds = cfg.get('seeds', SEEDS)
    rows    = []
    for beta in BETAS:
        for y_val in y_vals:
            seed_metrics = []
            for seed in exp_seeds:
                m = metrics_for_seed(exp, beta, y_val, seed)
                if m is not None:
                    seed_metrics.append(m)
            if not seed_metrics:
                continue
            agg = {'beta': beta, 'y_val': y_val, 'n_seeds': len(seed_metrics)}
            keys = list(seed_metrics[0].keys())
            for k in keys:
                vals = [sm[k] for sm in seed_metrics
                        if isinstance(sm.get(k), (int, float)) and np.isfinite(float(sm[k]))]
                agg[k] = float(np.mean(vals)) if vals else np.nan
            rows.append(agg)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# CSV I/O
# ══════════════════════════════════════════════════════════════════════════════
def results_csv_path(exp):
    return os.path.join(EXP_CONFIGS[exp]['out_base'], 'phase_results.csv')


def write_results_csv(rows, exp):
    if not rows:
        print(f'[CSV:{exp}] No rows to write.', flush=True)
        return
    path = results_csv_path(exp)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'[CSV:{exp}] Written → {path}', flush=True)


def load_results_csv(exp):
    path = results_csv_path(exp)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            d = {}
            for k, v in row.items():
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = v
            rows.append(d)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Phase plot
# ══════════════════════════════════════════════════════════════════════════════
def _matrix(rows, metric, y_vals):
    """Build Z[i_y, i_beta] matrix for heatmap."""
    Z = np.full((len(y_vals), len(BETAS)), np.nan)
    for row in rows:
        beta  = int(float(row['beta']))
        y_val = int(float(row['y_val']))
        try:
            bi = BETAS.index(beta)
            yi = y_vals.index(y_val)
        except ValueError:
            continue
        v = row.get(metric, np.nan)
        try:
            fv = float(v)
            Z[yi, bi] = fv if np.isfinite(fv) else np.nan
        except (TypeError, ValueError):
            pass
    return Z


def plot_phase_figure(rows, exp, out_path):
    cfg      = EXP_CONFIGS[exp]
    y_vals   = cfg['y_values']
    y_label  = cfg['y_label']
    log_wang = cfg.get('log_wang', True)

    base_panels = [
        ('train_loss',  'Train loss (final)'),
        ('test_l2re',   'Test L2 rel. error (final)'),
    ]
    if log_wang:
        base_panels += [
            ('wang_intra_last',  'Wang A_intra  (last epoch)'),
            ('wang_intra_mean',  'Wang A_intra  (traj. mean)'),
            ('wang_inter_last',  'Wang A_inter  (last epoch)'),
            ('wang_inter_mean',  'Wang A_inter  (traj. mean)'),
        ]
    ov_panels = []
    for k in K_VALUES:
        ov_panels.append((f'avg_ov_all_k{k}', f'Overlap all-6  k={k}'))
        ov_panels.append((f'avg_ov_bc_k{k}',  f'Overlap pde-bc-ic  k={k}'))

    panels = base_panels + ov_panels
    ncols  = 4
    nrows  = int(np.ceil(len(panels) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.2, nrows * 3.6))
    axes = np.array(axes).flatten()

    for idx, (metric, title) in enumerate(panels):
        ax  = axes[idx]
        Z   = _matrix(rows, metric, y_vals)   # (n_y, n_betas)
        Zm  = ma.masked_invalid(Z)

        vmin = float(np.nanmin(Z)) if not np.all(np.isnan(Z)) else 0.0
        vmax = float(np.nanmax(Z)) if not np.all(np.isnan(Z)) else 1.0
        if vmin == vmax:
            vmax = vmin + 1e-6

        is_wang  = metric.startswith('wang')
        is_error = ('loss' in metric or 'l2' in metric)
        cmap = 'RdBu_r' if is_wang else ('viridis_r' if is_error else 'viridis')

        im = ax.imshow(Zm, aspect='auto', origin='lower',
                       cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(BETAS)))
        ax.set_xticklabels([str(b) for b in BETAS])
        ax.set_yticks(range(len(y_vals)))
        ax.set_yticklabels([str(v) for v in y_vals])
        ax.set_xlabel('β', fontsize=9)
        ax.set_ylabel(y_label, fontsize=9)
        ax.set_title(title, fontsize=8.5)
        plt.colorbar(im, ax=ax, pad=0.02)

        mid = (vmin + vmax) / 2
        for yi in range(len(y_vals)):
            for bi in range(len(BETAS)):
                val = Z[yi, bi]
                if np.isfinite(val):
                    ax.text(bi, yi, f'{val:.3f}', ha='center', va='center',
                            fontsize=6.5,
                            color='white' if (val > mid and not is_wang) else 'black')

    for idx in range(len(panels), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        f'Convection — {cfg["title_extra"]}\n'
        f'β∈{BETAS}  {y_label}∈{y_vals}  seeds={cfg.get("seeds", SEEDS)}  '
        f'overlap: last-epoch only',
        fontsize=10, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT:{exp}] Saved → {out_path}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Per-experiment pipeline
# ══════════════════════════════════════════════════════════════════════════════
def _ensure_gpinn_w_map(dry_run, skip_pick, force_repick):
    """Load or calibrate per-num_res gPINN weights {1e-5, 1e-2}."""
    yvals = EXP_CONFIGS['gpinn']['y_values']
    if EXP_CONFIGS['gpinn'].get('gpinn_w_map'):
        return
    if dry_run:
        m = load_gpinn_w_map()
        if m is not None and all(int(nr) in m for nr in yvals):
            EXP_CONFIGS['gpinn']['gpinn_w_map'] = m
        else:
            EXP_CONFIGS['gpinn']['gpinn_w_map'] = {
                int(nr): float(GPINN_W_CANDIDATES[0]) for nr in yvals}
        return
    m = load_gpinn_w_map()
    if m is not None and all(int(nr) in m for nr in yvals) and not force_repick:
        EXP_CONFIGS['gpinn']['gpinn_w_map'] = m
        return
    if skip_pick:
        raise SystemExit(
            f'[gPINN] Missing or incomplete {gpinn_w_choice_json_path()} — '
            f'run: python run_exp_numres_almcl.py --exp gpinn --gpinn-pick-w')
    pick_gpinn_w_per_num_res(dry_run=False, force=force_repick)


def run_exp_pipeline(exp, overlap_only=False, dry_run=False,
                     gpinn_skip_pick=False, gpinn_force_repick=False):
    cfg    = EXP_CONFIGS[exp]
    y_vals = cfg['y_values']
    os.makedirs(cfg['out_base'], exist_ok=True)

    if exp == 'gpinn':
        _ensure_gpinn_w_map(dry_run, gpinn_skip_pick, gpinn_force_repick)
        wm = EXP_CONFIGS['gpinn'].get('gpinn_w_map') or {}
        if wm and not dry_run:
            bits = ', '.join(f'{k}:{v:.0e}' for k, v in sorted(wm.items()))
            cfg['title_extra'] = f'gPINN  w by num_res [{bits}]  width=64'

    print(f'\n{"="*60}', flush=True)
    print(f'  EXP: {exp.upper()}  β={BETAS}  '
          f'{cfg["y_label"]}={y_vals}  method={cfg["method"]}', flush=True)
    if exp == 'gpinn' and cfg.get('gpinn_w_map'):
        print(f'  gPINN w map: {cfg["gpinn_w_map"]}', flush=True)
    print(f'{"="*60}', flush=True)

    # ── Step 1: Train ──────────────────────────────────────────────────────────
    exp_seeds = cfg.get('seeds', SEEDS)
    if not overlap_only:
        train_jobs = [
            (beta, y_val, seed)
            for beta  in BETAS
            for y_val in y_vals
            for seed  in exp_seeds
            if not train_done(exp, beta, y_val, seed)
        ]
        if train_jobs:
            print(f'\n[TRAIN:{exp}] {len(train_jobs)} run(s) to train', flush=True)

            def _train_cell(beta, y_val, _seeds=exp_seeds):
                for seed in _seeds:
                    if not train_done(exp, beta, y_val, seed):
                        run_one_train(exp, beta, y_val, seed, dry_run=dry_run)

            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {
                    pool.submit(_train_cell, beta, y_val): (beta, y_val)
                    for beta  in BETAS
                    for y_val in y_vals
                }
                for fut in as_completed(futs):
                    b, y = futs[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f'  [ERR] β={b} y={y}: {e}', flush=True)
        else:
            print(f'[TRAIN:{exp}] All runs already done.', flush=True)

    # ── Step 2: Overlap ────────────────────────────────────────────────────────
    ov_jobs = [
        (beta, y_val, seed)
        for beta  in BETAS
        for y_val in y_vals
        for seed  in exp_seeds
        if train_done(exp, beta, y_val, seed) and not overlap_done(exp, beta, y_val, seed)
    ]
    if ov_jobs:
        print(f'\n[OVERLAP:{exp}] {len(ov_jobs)} run(s) to process', flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(run_one_overlap, exp, b, y, s, dry_run): (b, y, s)
                for (b, y, s) in ov_jobs
            }
            for fut in as_completed(futs):
                b, y, s = futs[fut]
                try:
                    fut.result()
                except Exception as e:
                    print(f'  [ERR] β={b} y={y} s={s}: {e}', flush=True)
    else:
        print(f'[OVERLAP:{exp}] All CSVs already present.', flush=True)

    # ── Step 3: Aggregate + Plot ───────────────────────────────────────────────
    if not dry_run:
        print(f'\n[AGGREGATE:{exp}] rebuilding results table…', flush=True)
        rows = rebuild_results_table(exp)
        write_results_csv(rows, exp)
        print(f'  {len(rows)} cells with complete data.', flush=True)
        for ext in ('pdf', 'png'):
            plot_phase_figure(rows, exp,
                              os.path.join(cfg['out_base'], f'phase_plot.{ext}'))


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='num_res / ALM / CL phase experiments for convection PDE',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--exp', choices=ALL_EXPS + ['all'], default='all',
                        help='Which sub-experiment to run (default: all, sequential)')
    parser.add_argument('--plot-only',      action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--overlap-only',   action='store_true')
    parser.add_argument('--dry-run',        action='store_true')
    parser.add_argument('--gpinn-pick-w', action='store_true',
                        help='Only calibrate gPINN w per num_res (writes gpinn_w_choice.json), then exit')
    parser.add_argument('--gpinn-skip-pick', action='store_true',
                        help='Require existing gpinn_w_choice.json (no auto calibration)')
    parser.add_argument('--gpinn-force-repick', action='store_true',
                        help='Ignore existing JSON and re-run w calibration')
    args = parser.parse_args()

    if args.gpinn_pick_w:
        pick_gpinn_w_per_num_res(dry_run=args.dry_run, force=args.gpinn_force_repick)
        print('\n[ALL DONE]  (gPINN w calibration)', flush=True)
        return

    exps_to_run = ALL_EXPS if args.exp == 'all' else [args.exp]

    def _attach_gpinn_map_for_rebuild(exp):
        if exp != 'gpinn':
            return
        m = load_gpinn_w_map()
        yv = EXP_CONFIGS['gpinn']['y_values']
        if not m or not all(int(nr) in m for nr in yv):
            raise SystemExit(
                f'[gPINN] Need {gpinn_w_choice_json_path()} for this operation '
                f'(run: python run_exp_numres_almcl.py --gpinn-pick-w)')
        EXP_CONFIGS['gpinn']['gpinn_w_map'] = m

    for exp in exps_to_run:
        cfg = EXP_CONFIGS[exp]

        if args.plot_only:
            if exp == 'gpinn':
                _attach_gpinn_map_for_rebuild(exp)
                wm = cfg.get('gpinn_w_map') or {}
                if wm:
                    bits = ', '.join(f'{k}:{v:.0e}' for k, v in sorted(wm.items()))
                    cfg['title_extra'] = f'gPINN  w by num_res [{bits}]  width=64'
            rows = load_results_csv(exp)
            if not rows:
                print(f'[ERR:{exp}] No CSV at {results_csv_path(exp)}', flush=True)
                continue
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, exp,
                                  os.path.join(cfg['out_base'], f'phase_plot.{ext}'))

        elif args.aggregate_only:
            if exp == 'gpinn':
                _attach_gpinn_map_for_rebuild(exp)
            rows = rebuild_results_table(exp)
            write_results_csv(rows, exp)
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, exp,
                                  os.path.join(cfg['out_base'], f'phase_plot.{ext}'))

        elif args.overlap_only:
            run_exp_pipeline(exp, overlap_only=True, dry_run=args.dry_run,
                             gpinn_skip_pick=args.gpinn_skip_pick,
                             gpinn_force_repick=args.gpinn_force_repick)
            if exp == 'gpinn':
                _attach_gpinn_map_for_rebuild(exp)
            rows = rebuild_results_table(exp)
            write_results_csv(rows, exp)
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, exp,
                                  os.path.join(cfg['out_base'], f'phase_plot.{ext}'))

        else:
            run_exp_pipeline(exp, overlap_only=False, dry_run=args.dry_run,
                             gpinn_skip_pick=args.gpinn_skip_pick,
                             gpinn_force_repick=args.gpinn_force_repick)

    print('\n[ALL DONE]', flush=True)


if __name__ == '__main__':
    main()
