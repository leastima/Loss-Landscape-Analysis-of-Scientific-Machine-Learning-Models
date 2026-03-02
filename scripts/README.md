# Scripts Layout

This directory collects non-entrypoint utilities that used to live in the repository root.

- `analysis/`: one-off parsing, extraction, plotting, and comparison scripts.
- `checks/`: validation and debugging scripts for inspecting generated metrics or merged outputs.

The main experiment entrypoints remain at the repository root:

- `run_experiment.py`
- `visualize_landscape.py`
- `visualize_phaseplot.py`

Generated outputs from these utilities should go under `artifacts/` rather than back into the root.
