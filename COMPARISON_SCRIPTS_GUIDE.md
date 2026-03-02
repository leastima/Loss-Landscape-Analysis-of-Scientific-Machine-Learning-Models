# Comparison Scripts Guide

## Data Location

All comparison data is stored in: `data/data/xiaokun/`

### Data Files:
- `viz_lbfgs_train_loss.json` - L-BFGS training loss (baseline)
- `viz_lbfgs_test_error.json` - L-BFGS test error (baseline)
- `viz_nncg_train_loss.json` - NNCG training loss (final results)
- `viz_nncg_test_error.json` - NNCG test error (final results)
- `optimizer_comparison_data.json` - Multi-optimizer comparison data (NNCG, RoPINN, MultiAdam)

## Comparison Scripts

### 1. NNCG vs L-BFGS Comparison
**Script**: [data/data/nncg_vs_lbfgs_comparison.py](data/data/nncg_vs_lbfgs_comparison.py)

**Purpose**: Compare NNCG final results against L-BFGS end baseline

**Features**:
- Generates improvement heatmaps (red = better, blue = worse)
- Shows hatching pattern for NNCG failure/fallback cells (~33% of experiments)
- Adaptive regime boundaries using contour detection
- Outputs saved to: `./2d_plots/convection/nncg_vs_lbfgs_improvements/`

**Run**: 
```bash
cd data/data
python nncg_vs_lbfgs_comparison.py
```

### 2. All Optimizers Comparison
**Script**: [data/data/optimizers_comparizon.py](data/data/optimizers_comparizon.py)

**Purpose**: Compare multiple optimizers (NNCG, RoPINN, MultiAdam) against L-BFGS end baseline

**Features**:
- Per-optimizer regime label positioning
- Adaptive regime boundaries customized for each optimizer
- Outputs saved to: `./2d_plots/convection/improvements/`

**Run**:
```bash
cd data/data
python optimizers_comparizon.py
```

## Adaptive Boundary System

### Core Utility
**Script**: [scripts/analysis/plot_boundary_utils.py](scripts/analysis/plot_boundary_utils.py)

**Key Functions**:
- `build_boundary_overlays()` - Extract boundaries using contour detection
- `generate_smooth_polygon()` - Create smooth boundary polygons from data
- `merge_overlays()` - Combine regime labels with boundaries
- `truncated_cmap()` - Create softened colormaps

### How It Works

Instead of hardcoding regime boundary lines, the system now:

1. **Smooths the data** using Gaussian filter (`sigma=0.7`)
2. **Detects contours** at specific thresholds:
   - Training loss threshold: `0.004` (Regime II/III boundary)
   - Test error threshold: `0.25` (Regime I/II boundary)
3. **Draws adaptive boundaries**:
   - **Solid white line**: Training loss contour (separates Regime II from III)
   - **Dashed white line**: Test error contour (separates Regime I from II)
4. **Masks boundaries** to avoid overlap:
   - Test error boundary masked out where training loss is high (Regime III)
   - Training loss boundary masked out where test error is low (Regime I)

### Configuration

Both scripts now use these parameters (can be tuned per optimizer):

```python
FUSED_BOUNDARY_PARAMS = {
    "train_thresh": 0.004,      # Training loss threshold
    "test_thresh": 0.25,        # Test error threshold
    "train_buffer": 0.002,      # Buffer zone for masking
    "test_buffer": 0.2,         # Buffer zone for masking
    "smooth_sigma": 0.7,        # Gaussian smoothing strength
}
```

### Regime Labels

Labels are positioned using fractional coordinates (0-1 range):

```python
REGIME_POSITION_FRAC = {
    1: (0.2, 0.8),  # Regime I position (x_frac, y_frac)
    2: (0.8, 0.8),  # Regime II position
    3: (0.7, 0.3),  # Regime III position
}
```

## Visual Features

### Color Schemes
- **Improvement plots**: Truncated coolwarm (0.12-0.87)
  - Red = improvement (optimizer better than baseline)
  - Blue = worse (optimizer worse than baseline)

### Special Indicators
- **Hatching pattern (`///`)**: Indicates NNCG failure/fallback to L-BFGS
  - Appears when NNCG data equals L-BFGS data (convergence failure)
  - ~33% of experiments show this pattern

### Regime Boundaries
- **Solid white line**: Training loss boundary (Regime II/III)
- **Dashed white line**: Test error boundary (Regime I/II)
- Boundaries are computed adaptively from the actual data

## Quick Reference

### Before (Hardcoded Boundaries)
```python
REGIME_CURVES_FRAC = [
    [(0.67, 1.0), (0.67, 0.5)],  # Hardcoded line
    [(0.67, 0.5), (1.0, 0.5)],   # Another hardcoded line
    ...
]
```

### After (Adaptive Boundaries)
```python
# Smooth data and detect contours at thresholds
train_smooth = gaussian_filter(train_data, sigma=0.7)
ax.contour(x_idx, y_idx, train_smooth, 
           levels=[0.004], colors="white", linestyles="solid")
```

## Troubleshooting

### If boundaries look wrong:
1. Adjust thresholds in `FUSED_BOUNDARY_PARAMS`
2. Modify `smooth_sigma` for more/less smoothing
3. Change buffer zones for masking overlap regions

### If labels are misplaced:
1. Update positions in `REGIME_POSITION_FRAC` (per optimizer if needed)
2. Values are fractions: 0.0 = bottom/left, 1.0 = top/right

### If plots fail:
1. Check data is in correct directory: `data/data/xiaokun/`
2. Ensure `scripts/analysis/plot_boundary_utils.py` is available
3. Verify Python path includes parent directory

## Related Files

- [scripts/analysis/Optimizer_Comparison_plots.py](scripts/analysis/Optimizer_Comparison_plots.py) - Similar adaptive boundary implementation for standalone plots
- [FINAL_STATUS.md](FINAL_STATUS.md) - Project completion status
- [QUICK_REFERENCE.md](QUICK_REFERENCE.md) - Quick reference guide
