#!/usr/bin/env python3
"""
Single entry-point for the full PINN Hessian analysis pipeline:
  1. Train model + compute Hessian snapshots (run_paper_analysis.py)
  2. Plot Hessian spectral density – 4 components (plot_quick_density.py)
  3. Compute eigenvalue threshold distribution CSV (compute_eigenvalue_distribution.py)
  4. Per-component f_top vs epoch – Figure 1 style (compute_ftop_per_comp.py)
  5. Temporal subspace overlap – Figure 2 style (compute_overlap_time.py)
     --overlap-per-comp also runs pde/bc/ic overlap (slow: re-runs Lanczos)
  6. Cross-component overlap + per-component f_top (compute_overlap_item.py)
     Three panels: pairwise subspace overlap / own f_top / total-grad f_top

Supports single runs and batches over multiple param values.

Examples
--------
# Full pipeline for one run
python run_pipeline.py --pde convection --param 30 --init-seed 0 --init original

# Batch over multiple betas
python run_pipeline.py --pde convection --params 5 10 30 50 150 --init-seed 0 --init original

# Skip training, run all analysis steps (including per-component overlap)
python run_pipeline.py --pde convection --param 30 --init-seed 0 --init original \\
    --skip-train --overlap-per-comp

# Only training + f_top, skip the rest
python run_pipeline.py --pde convection --param 30 --init-seed 0 --init original \\
    --skip-density --skip-dist --skip-overlap
"""
import argparse, os, sys, json, subprocess

sys.path.insert(0, '.')


# ── helpers ──────────────────────────────────────────────────────────────────

def run_dir(pde, param, init_seed, init):
    pkey = 'beta' if pde == 'convection' else 'rho'
    return f'output/paper_analysis/{pde}_{pkey}_{float(param)}_seed{init_seed}_{init}'


def stem(pde, param, init_seed, init):
    pkey = 'beta' if pde == 'convection' else 'rho'
    return f'{pde}_{pkey}{float(param)}_seed{init_seed}_{init}'


def is_trained(pde, param, init_seed, init):
    rd = run_dir(pde, param, init_seed, init)
    return (os.path.isdir(rd) and
            os.path.exists(os.path.join(rd, 'density4_init.npz')) and
            os.path.exists(os.path.join(rd, 'density4_final.npz')))


def is_density_done(pde, param, init_seed, init):
    out = os.path.join('output/hessian_spectrum',
                       f'hessian_spectrum_{stem(pde, param, init_seed, init)}.pdf')
    return os.path.exists(out)


def is_dist_done(pde, param, init_seed, init):
    out = os.path.join('output/hessian_distribution',
                       f'{stem(pde, param, init_seed, init)}.csv')
    return os.path.exists(out)


def is_ftop_done(pde, param, init_seed, init):
    """Check if per-component f_top plots exist for both k=10 and k=50."""
    s = stem(pde, param, init_seed, init)
    return (os.path.exists(os.path.join('output/ftop_k_10', f'{s}_ftop_k10.pdf')) and
            os.path.exists(os.path.join('output/ftop_k_50', f'{s}_ftop_k50.pdf')))


def is_ftop_update_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    return all(
        os.path.exists(os.path.join('output/ftop_update', f'{s}_ftop_update_k{k}.pdf'))
        for k in [10, 50])


def is_update_sim_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    return os.path.exists(
        os.path.join('output/update_similarity', f'{s}_update_sim.pdf'))


def is_hessian_dist_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    return os.path.exists(
        os.path.join('output/hessian_distribution', f'{s}_hessian_dist.pdf'))


def is_grad_proj_done(pde, param, init_seed, init, total_only=False):
    s    = stem(pde, param, init_seed, init)
    mode = 'total' if total_only else 'all'
    return os.path.exists(
        os.path.join('output/grad_projection',
                     f'{s}_best_rank_{mode}.pdf'))


def is_update_ftop_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    return all(
        os.path.exists(os.path.join(f'output/update_ftop_k{k}',
                                    f'{s}_update_ftop_k{k}.pdf'))
        for k in [10, 50])


def is_update_overlap_item_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    return all(
        os.path.exists(os.path.join(f'output/update_overlap_item_{k}',
                                    f'{s}_update_overlap_item_k{k}.pdf'))
        for k in [10, 50])


def is_update_grad_proj_done(pde, param, init_seed, init, total_only=False):
    s    = stem(pde, param, init_seed, init)
    mode = 'total' if total_only else 'all'
    return os.path.exists(
        os.path.join('output/update_grad_projection',
                     f'{s}_update_best_rank_{mode}.pdf'))


def is_overlap_item_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    for k in [10, 50, 100]:
        d = f'output/overlap_item_{k}'
        if not os.path.exists(os.path.join(d, f'{s}_overlap_item_k{k}.pdf')):
            return False
    return True


def is_overlap_done(pde, param, init_seed, init, per_comp=False):
    """Check if overlap plots exist (total only, or total+components)."""
    s = stem(pde, param, init_seed, init)
    for k in [10, 50, 100]:
        d = f'output/overlap_time_k{k}'
        if not os.path.exists(os.path.join(d, f'{s}_overlap_k{k}_total.pdf')):
            return False
        if per_comp:
            for comp in ['pde', 'bc', 'ic']:
                if not os.path.exists(os.path.join(d, f'{s}_overlap_k{k}_{comp}.pdf')):
                    return False
    return True


def python():
    """Return the current Python executable."""
    return sys.executable


def sep(msg):
    print(f'\n{"─"*60}', flush=True)
    print(f'  {msg}', flush=True)
    print('─'*60, flush=True)


# ── steps ────────────────────────────────────────────────────────────────────

def step_train(pde, param, init_seed, init, force, log_update_sim=False,
               log_updates=False):
    if not force and is_trained(pde, param, init_seed, init):
        print(f'  [train] already done – skipping', flush=True)
        return
    cmd = [python(), 'run_paper_analysis.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    if log_update_sim:
        cmd.append('--log-update-sim')
    if log_updates:
        cmd.append('--log-updates')
    print(f'  [train] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        sys.exit(f'Training failed for {pde} param={param}')


def step_density(pde, param, init_seed, init, force):
    if not force and is_density_done(pde, param, init_seed, init):
        print(f'  [density] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [density] training not found, skipping', flush=True)
        return
    cmd = [python(), 'plot_quick_density.py',
           '--pde', pde, '--param', str(param),
           '--init-seed', str(init_seed), '--init', init]
    print(f'  [density] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [density] WARNING: failed for {pde} param={param}', flush=True)


def step_dist(pde, param, init_seed, init, force):
    if not force and is_dist_done(pde, param, init_seed, init):
        print(f'  [dist] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [dist] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_eigenvalue_distribution.py',
           '--pde', pde, '--param', str(param),
           '--init-seed', str(init_seed), '--init', init]
    print(f'  [dist] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [dist] WARNING: failed for {pde} param={param}', flush=True)


def step_ftop(pde, param, init_seed, init, force):
    """Per-component f_top vs epoch (Figure 1 style)."""
    if not force and is_ftop_done(pde, param, init_seed, init):
        print(f'  [ftop] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [ftop] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_ftop_per_comp.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    print(f'  [ftop] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [ftop] WARNING: failed for {pde} param={param}', flush=True)


def is_update_sim_per_step_done(pde, param, init_seed, init):
    s = stem(pde, param, init_seed, init)
    return os.path.exists(
        os.path.join('output/update_similarity', f'{s}_update_sim_per_step.pdf'))


def step_ftop_update(pde, param, init_seed, init, force, n_lanczos=150):
    """f_top comparison: gradient direction vs actual parameter update direction.

    Uses exact Q(t) per step: loads the saved update_step_XXXXXX.pt checkpoint
    for each sampled step and runs Lanczos to compute the Hessian subspace.
    """
    if not force and is_ftop_update_done(pde, param, init_seed, init):
        print(f'  [ftop_update] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [ftop_update] training not found, skipping', flush=True)
        return
    rd  = run_dir(pde, param, init_seed, init)
    vecs = os.path.join(rd, 'update_vectors.npz')
    if not os.path.exists(vecs):
        print(f'  [ftop_update] update_vectors.npz missing – re-train with --log-updates',
              flush=True)
        return
    # Check that per-step model checkpoints exist (new: update_step_*.pt)
    import glob
    step_pts = glob.glob(os.path.join(rd, 'update_step_*.pt'))
    if not step_pts:
        print(f'  [ftop_update] update_step_*.pt not found – re-train with --log-updates '
              f'(updated version saves per-step checkpoints for exact Lanczos)',
              flush=True)
        return
    cmd = [python(), 'compute_ftop_update.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init,
           '--n-lanczos', str(n_lanczos)]
    print(f'  [ftop_update] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [ftop_update] WARNING: failed for {pde} param={param}', flush=True)


def step_update_sim(pde, param, init_seed, init, force, per_step=False):
    """Cosine similarity between gradient and actual parameter update direction."""
    suffix      = 'per_step' if per_step else 'ckpt'
    done_check  = (is_update_sim_per_step_done if per_step else is_update_sim_done)
    if not force and done_check(pde, param, init_seed, init):
        print(f'  [update_sim] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [update_sim] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_update_similarity.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    if per_step:
        cmd.append('--per-step')
    print(f'  [update_sim] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [update_sim] WARNING: failed for {pde} param={param}', flush=True)


def step_hessian_dist(pde, param, init_seed, init, force, n_eigs=100):
    """Hessian eigenvalue spectrum + distribution at end of training."""
    if not force and is_hessian_dist_done(pde, param, init_seed, init):
        print(f'  [hessian_dist] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [hessian_dist] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_hessian_distribution.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init,
           '--n-eigs', str(n_eigs)]
    print(f'  [hessian_dist] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [hessian_dist] WARNING: failed for {pde} param={param}', flush=True)


def step_grad_proj(pde, param, init_seed, init, force, total_only=False):
    """Per-rank gradient projection heatmap (c_i² vs epoch × rank)."""
    if not force and is_grad_proj_done(pde, param, init_seed, init, total_only):
        print(f'  [grad_proj] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [grad_proj] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_grad_projection.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    if total_only:
        cmd.append('--total-only')
    print(f'  [grad_proj] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [grad_proj] WARNING: failed for {pde} param={param}', flush=True)


def step_overlap_item(pde, param, init_seed, init, force):
    """Cross-component overlap + f_top (own subspace) + f_top (total gradient)."""
    if not force and is_overlap_item_done(pde, param, init_seed, init):
        print(f'  [overlap_item] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [overlap_item] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_overlap_item.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    print(f'  [overlap_item] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [overlap_item] WARNING: failed for {pde} param={param}', flush=True)


def _needs_updates(pde, param, init_seed, init, step_label):
    """Check that update_vectors.npz exists; print hint if missing."""
    vecs = os.path.join(run_dir(pde, param, init_seed, init), 'update_vectors.npz')
    if not os.path.exists(vecs):
        print(f'  [{step_label}] update_vectors.npz missing – '
              're-train with --log-updates', flush=True)
        return False
    return True


def step_update_ftop(pde, param, init_seed, init, force):
    """Δθ projected onto each component's Hessian top-k subspace (Step 10)."""
    if not force and is_update_ftop_done(pde, param, init_seed, init):
        print('  [update_ftop] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print('  [update_ftop] training not found, skipping', flush=True)
        return
    if not _needs_updates(pde, param, init_seed, init, 'update_ftop'):
        return
    cmd = [python(), 'compute_ftop_update_comp.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    print(f'  [update_ftop] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [update_ftop] WARNING: failed for {pde} param={param}', flush=True)


def step_update_overlap_item(pde, param, init_seed, init, force):
    """Cross-component overlap + f_top(Δθ) in component subspaces (Step 11)."""
    if not force and is_update_overlap_item_done(pde, param, init_seed, init):
        print('  [update_overlap_item] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print('  [update_overlap_item] training not found, skipping', flush=True)
        return
    if not _needs_updates(pde, param, init_seed, init, 'update_overlap_item'):
        return
    cmd = [python(), 'compute_overlap_item_update.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    print(f'  [update_overlap_item] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print('  [update_overlap_item] WARNING: failed for '
              f'{pde} param={param}', flush=True)


def step_update_grad_proj(pde, param, init_seed, init, force, total_only=False):
    """Best-aligned rank for Δθ vs component Hessian subspaces (Step 12)."""
    if not force and is_update_grad_proj_done(pde, param, init_seed, init, total_only):
        print('  [update_grad_proj] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print('  [update_grad_proj] training not found, skipping', flush=True)
        return
    if not _needs_updates(pde, param, init_seed, init, 'update_grad_proj'):
        return
    cmd = [python(), 'compute_grad_projection_update.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    if total_only:
        cmd.append('--total-only')
    print(f'  [update_grad_proj] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print('  [update_grad_proj] WARNING: failed for '
              f'{pde} param={param}', flush=True)


def step_overlap(pde, param, init_seed, init, force, per_comp=False):
    """Temporal subspace overlap (Figure 2 style)."""
    if not force and is_overlap_done(pde, param, init_seed, init, per_comp):
        print(f'  [overlap] already done – skipping', flush=True)
        return
    if not is_trained(pde, param, init_seed, init):
        print(f'  [overlap] training not found, skipping', flush=True)
        return
    cmd = [python(), 'compute_overlap_time.py',
           '--pde', pde, '--param', str(param),
           '--seed', str(init_seed), '--init', init]
    if per_comp:
        cmd.append('--per-comp')
    print(f'  [overlap] {" ".join(cmd)}', flush=True)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        print(f'  [overlap] WARNING: failed for {pde} param={param}', flush=True)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Full PINN Hessian analysis pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    parser.add_argument('--pde',       default='convection',
                        choices=['convection', 'reaction'])
    # Single param or multiple
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--param',  type=float,           help='Single PDE parameter value')
    group.add_argument('--params', type=float, nargs='+',help='Multiple PDE parameter values')

    parser.add_argument('--init-seed', type=int, default=0,
                        help='Model init seed (initial_seed in train_utils)')
    parser.add_argument('--init', default='original',
                        choices=['xavier', 'kaiming', 'original'])

    parser.add_argument('--skip-train',        action='store_true', help='Skip training step')
    parser.add_argument('--skip-density',      action='store_true', help='Skip density plot step')
    parser.add_argument('--skip-dist',         action='store_true', help='Skip eigenvalue distribution step')
    parser.add_argument('--skip-ftop',          action='store_true', help='Skip per-component f_top step')
    parser.add_argument('--skip-overlap',       action='store_true', help='Skip temporal subspace overlap step')
    parser.add_argument('--overlap-per-comp',   action='store_true',
                        help='Also compute pde/bc/ic overlap (slow: re-runs Lanczos)')
    parser.add_argument('--skip-overlap-item',  action='store_true',
                        help='Skip cross-component overlap + f_top (own subspace) step')
    parser.add_argument('--skip-update-sim',      action='store_true',
                        help='Skip gradient–update cosine similarity step')
    parser.add_argument('--update-sim-per-step',  action='store_true',
                        help='Use per-step log for update_sim (needs --log-update-sim at train time)')
    parser.add_argument('--log-updates',          action='store_true',
                        help='Record per-step gradient+update vectors during training '
                             '(enables ftop_update step). Saves update_step_XXXXXX.pt '
                             'checkpoints at every sampled step so exact Lanczos Q(t) '
                             'can be computed at analysis time. '
                             'Schedule: every step for 0-199, every 20th for 200-499, '
                             'every 100th for 500+')
    parser.add_argument('--skip-ftop-update',     action='store_true',
                        help='Skip gradient-vs-update f_top comparison step')
    parser.add_argument('--ftop-update-n-lanczos', type=int, default=150,
                        help='Lanczos iterations per sampled step in ftop_update (default 150)')
    parser.add_argument('--skip-hessian-dist',  action='store_true',
                        help='Skip Hessian eigenvalue spectrum + distribution step')
    parser.add_argument('--hessian-n-eigs',     type=int, default=100,
                        help='Lanczos iterations for hessian_dist (default 100)')
    parser.add_argument('--skip-grad-proj',       action='store_true',
                        help='Skip per-rank gradient projection heatmap step')
    parser.add_argument('--grad-proj-total-only', action='store_true',
                        help='Grad projection: fast mode, total component only')
    # ── Steps 10/11/12: update-direction (Δθ) versions of steps 4/6/8 ──────
    parser.add_argument('--skip-update-ftop',         action='store_true',
                        help='Skip step 10: f_top(Δθ, Q_comp) vs epoch (needs --log-updates)')
    parser.add_argument('--skip-update-overlap-item',  action='store_true',
                        help='Skip step 11: overlap + f_top(Δθ) (needs --log-updates)')
    parser.add_argument('--skip-update-grad-proj',     action='store_true',
                        help='Skip step 12: best-rank(Δθ) (needs --log-updates)')
    parser.add_argument('--update-grad-proj-total-only', action='store_true',
                        help='Step 12 fast mode: total Hessian only')
    parser.add_argument('--force',              action='store_true', help='Re-run even if outputs exist')

    args = parser.parse_args()

    params = args.params if args.params else [args.param]

    for param in params:
        sep(f'{args.pde}  param={param}  init_seed={args.init_seed}  init={args.init}')

        if not args.skip_train:
            step_train(args.pde, param, args.init_seed, args.init, args.force,
                       log_update_sim=args.update_sim_per_step,
                       log_updates=args.log_updates)

        if not args.skip_density:
            step_density(args.pde, param, args.init_seed, args.init, args.force)

        if not args.skip_dist:
            step_dist(args.pde, param, args.init_seed, args.init, args.force)

        if not args.skip_ftop:
            step_ftop(args.pde, param, args.init_seed, args.init, args.force)

        if not args.skip_overlap:
            step_overlap(args.pde, param, args.init_seed, args.init,
                         args.force, per_comp=args.overlap_per_comp)

        if not args.skip_overlap_item:
            step_overlap_item(args.pde, param, args.init_seed, args.init, args.force)
        if not args.skip_ftop_update:
            step_ftop_update(args.pde, param, args.init_seed, args.init, args.force,
                             n_lanczos=args.ftop_update_n_lanczos)
        if not args.skip_update_sim:
            step_update_sim(args.pde, param, args.init_seed, args.init, args.force,
                            per_step=args.update_sim_per_step)
        if not args.skip_hessian_dist:
            step_hessian_dist(args.pde, param, args.init_seed, args.init,
                              args.force, n_eigs=args.hessian_n_eigs)
        if not args.skip_grad_proj:
            step_grad_proj(args.pde, param, args.init_seed, args.init, args.force,
                           total_only=args.grad_proj_total_only)

        # ── Steps 10/11/12: update-direction versions (need --log-updates) ──
        if not args.skip_update_ftop:
            step_update_ftop(args.pde, param, args.init_seed, args.init,
                             args.force)

        if not args.skip_update_overlap_item:
            step_update_overlap_item(args.pde, param, args.init_seed, args.init,
                                     args.force)

        if not args.skip_update_grad_proj:
            step_update_grad_proj(args.pde, param, args.init_seed, args.init,
                                  args.force,
                                  total_only=args.update_grad_proj_total_only)

    print('\n✓ All done.', flush=True)


if __name__ == '__main__':
    main()
