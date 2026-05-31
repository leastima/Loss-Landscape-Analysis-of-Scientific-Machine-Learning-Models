# Neural ODE: curriculum on 1/b + LBFGS

## Efficient sweep (recommended)

**Train once per `(T_train, seed)`** — CL from `1/b=1` to **15**, saving a checkpoint after **every** stage.

**Plot** — For heatmap columns `1/b ∈ {1,2,4,…,15}`, load the saved stage model (no re-training).

```bash
bash scripts/run_horizon_cl_lbfgs_sweep.sh
# train-max jobs: 8 horizons × 5 seeds = 40  (not 320)
# stage ckpts: checkpoints/stages/hor{T}_maxinvb15_seed{S}/invb_{tag}.pt
```

Split modes:

```bash
# 1) Train only
python run_horizon_cl_lbfgs.py --mode train-max --max-train-inv-b 15 --skip-existing ...

# 2) Phase plots from saved stages
python run_horizon_cl_lbfgs.py --mode eval --inv-b 1 2 4 6 8 10 12 15 ...
```

## CL schedule

- Start `1/b = 1`, step `+0.25` until target (e.g. 15 → 57 LBFGS stages × 500 iter).
- Weights warm-start across stages; **data and `damp_b` change each stage**.

## Data / physics collocation

Default (`--fixed-collocation none`): each stage rebuilds the trajectory; L1 and L3 collocation states move with `b`.

### `--fixed-collocation physics` (recommended experiment)

- Build reference states once from `--collocation-ref-inv-b` (default: first CL stage, `1/b=1`).
- **Physics L3**: same `(θ, ω)` collocation; only **`damp_b = 1/(1/b_stage)`** changes.
- **Data L1**: still uses teacher trajectory for **current** stage `b` (inputs/targets move).

```bash
FIXED_COLL=physics bash scripts/run_horizon_cl_lbfgs_sweep.sh
```

### `--fixed-collocation all`

- Fix reference trajectory for both L1 and L3; **only `damp_b`** changes across CL stages.

```bash
FIXED_COLL=all bash scripts/run_horizon_cl_lbfgs_sweep.sh
```

## Legacy `--mode full`

Independent CL per column (320 jobs) — slow, kept for comparison.

## vs direct LBFGS

Compare with `sweep_horizon_physics_lbfgs1000_5seeds/`.
