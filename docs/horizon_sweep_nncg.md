# Horizon physics sweep: LBFGS pretrain → NNCG

## Stage 1 — LBFGS (done)

```bash
bash scripts/run_horizon_lbfgs1000_correct_grid.sh
# out: sweep_horizon_physics_lbfgs1000_5seeds/
```

## Export LBFGS metrics (one JSON)

```bash
python scripts/export_lbfgs_phase_metrics.py \
  --sweep-dir sweep_horizon_physics_lbfgs1000_5seeds
```

Writes `lbfgs_phase_metrics.json` with:

- `matrices.train_loss_mse` — teacher-forcing train MSE (nanmean over seeds)
- `matrices.test_rollout_global_l2` — rollout global relative L2
- `cells[]` — per (b, T_train) metadata + pretrain checkpoint paths

## Stage 2 — NNCG 200 epochs from LBFGS checkpoints

```bash
bash scripts/run_horizon_nncg200_from_lbfgs.sh
# out: sweep_horizon_physics_nncg200_from_lbfgs/
```

Or:

```bash
python run_horizon_nncg_from_lbfgs.py \
  --lbfgs-metrics sweep_horizon_physics_lbfgs1000_5seeds/lbfgs_phase_metrics.json \
  --pretrain-dir sweep_horizon_physics_lbfgs1000_5seeds \
  --out-dir sweep_horizon_physics_nncg200_from_lbfgs \
  --epochs 200 \
  --skip-existing
```

Same setup as LBFGS: `physics_mode=pinn`, `lamb=1.0`, `fixed_dt=0.05`, grid 8×8×5 seeds.

Outputs: `checkpoints/`, `sweep_results.json`, heatmaps (`train_loss_heatmap.png`, `test_error_heatmap.png`, …).

`--skip-existing` skips NNCG training if the output checkpoint already exists (still re-evaluates metrics).

## Tuned NNCG (after pilot)

Code changes in `src/opts/nys_newton_cg.py`:

- Non-descent Newton direction → **gradient fallback** (no silent skip)
- Default **relaxed Armijo**: `armijo_alpha=0.01`, `max_iters=40`

Pilot (`scripts/tune_horizon_nncg_pilot.py`) on 4 cells × 30 epochs: all configs now **update weights**; test global L2 barely changed vs LBFGS on short runs.

Recommended full re-run (500 ep, fixed step):

```bash
bash scripts/run_horizon_nncg200_tuned.sh
# → sweep_horizon_physics_nncg500_fixedlr05/
# lr=0.5, mu=0.05, --nncg-line-search none, 500 epochs
```
