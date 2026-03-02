#!/usr/bin/env python3
"""
Robust parser for PINN experiment results from .out files.
Extracts metrics at key switch points and final results with fallback handling.
"""

import re
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse


def parse_header_info(content: str) -> Dict:
    """Extract experiment configuration from header."""
    info = {}
    
    # Extract seed
    seed_match = re.search(r'Seed set to: (\d+)', content)
    info['seed'] = int(seed_match.group(1)) if seed_match else None
    
    # Extract PDE type
    pde_match = re.search(r'Selected PDE type: (\w+)', content)
    info['pde'] = pde_match.group(1) if pde_match else None
    
    # Extract beta from PDE params
    beta_match = re.search(r'"beta"\s*:\s*(\d+(?:\.\d+)?)', content)
    info['beta'] = float(beta_match.group(1)) if beta_match else None
    
    # Extract optimizer
    opt_match = re.search(r'Optimizer to use: (\w+)', content)
    info['optimizer'] = opt_match.group(1) if opt_match else None
    
    # Extract num_res (n_collocs)
    numres_match = re.search(r'Number of random residual points to sample: (\d+)', content)
    info['num_res'] = int(numres_match.group(1)) if numres_match else None
    
    # Extract epochs
    epochs_match = re.search(r'Number of epochs: (\d+)', content)
    info['total_epochs'] = int(epochs_match.group(1)) if epochs_match else None
    
    return info


def parse_epoch_line(line: str) -> Optional[Dict]:
    """Parse a single epoch log line with Train_L2 and Test_L2."""
    # Pattern: epoch 2000, loss: 2.33341e-01, Hessian trace: 2.92427e+03, Hessian top eigenvalue: 1.22343e+03, Train_L2: 0.7234, Test_L2: 0.7289 [SWITCH]
    pattern = r'epoch\s+(\d+),\s+loss:\s+([\d.e+-]+),\s+Hessian trace:\s+([\d.e+-]+),\s+Hessian top eigenvalue:\s+([\d.e+-]+),\s+Train_L2:\s+([\d.]+),\s+Test_L2:\s+([\d.]+)'
    
    match = re.search(pattern, line)
    if match:
        return {
            'epoch': int(match.group(1)),
            'loss': float(match.group(2)),
            'hessian_trace': float(match.group(3)),
            'hessian_top_eigenvalue': float(match.group(4)),
            'train_l2': float(match.group(5)),
            'test_l2': float(match.group(6)),
            'is_switch': '[SWITCH]' in line
        }
    return None


def parse_final_metrics(content: str) -> Optional[Dict]:
    """Extract final training metrics at the end."""
    # Pattern: Training loss: 2.06964e-07, loss_res: 1.27283e-07, loss_bc: 5.80450e-08, loss_ic: 2.16365e-08
    loss_pattern = r'Training loss:\s+([\d.e+-]+),\s+loss_res:\s+([\d.e+-]+),\s+loss_bc:\s+([\d.e+-]+),\s+loss_ic:\s+([\d.e+-]+)'
    loss_match = re.search(loss_pattern, content)
    
    # Pattern: train/l1re: 9.19482e-04, train/l2re: 2.16953e-03, test/l1re: 1.42185e-03, test/l2re: 2.81086e-03
    error_pattern = r'train/l1re:\s+([\d.e+-]+),\s+train/l2re:\s+([\d.e+-]+),\s+test/l1re:\s+([\d.e+-]+),\s+test/l2re:\s+([\d.e+-]+)'
    error_match = re.search(error_pattern, content)
    
    if loss_match and error_match:
        return {
            'total_loss': float(loss_match.group(1)),
            'loss_res': float(loss_match.group(2)),
            'loss_bc': float(loss_match.group(3)),
            'loss_ic': float(loss_match.group(4)),
            'train_l1re': float(error_match.group(1)),
            'train_l2re': float(error_match.group(2)),
            'test_l1re': float(error_match.group(3)),
            'test_l2re': float(error_match.group(4))
        }
    return None


def detect_switch_points(content: str, optimizer: str) -> Dict[str, int]:
    """Detect the actual switch epochs from log messages."""
    switch_points = {}
    
    if optimizer in ['adam_lbfgs', 'adam_lbfgs_nncg', 'adam_lbfgs_gd']:
        # Look for "Switching to LBFGS optimizer at epoch X"
        lbfgs_match = re.search(r'Switching to LBFGS optimizer at epoch (\d+)', content)
        if lbfgs_match:
            switch_points['adam_to_lbfgs'] = int(lbfgs_match.group(1))
    
    if optimizer == 'adam_lbfgs_nncg':
        # Look for "Switching to NysNewtonCG optimizer at epoch X"
        nncg_match = re.search(r'Switching to NysNewtonCG optimizer at epoch (\d+)', content)
        if nncg_match:
            switch_points['lbfgs_to_nncg'] = int(nncg_match.group(1))
    
    return switch_points


def parse_log_file(filepath: Path) -> Dict:
    """Parse a single log file and extract all relevant metrics."""
    try:
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception as e:
        return {
            'status': 'error',
            'error': f'Failed to read file: {str(e)}',
            'filepath': str(filepath)
        }
    
    # Extract header info
    info = parse_header_info(content)
    info['filepath'] = str(filepath)
    
    # Detect switch points
    switch_points = detect_switch_points(content, info.get('optimizer', ''))
    info['switch_points'] = switch_points
    
    # Parse all epoch lines with metrics
    lines = content.split('\n')
    epoch_metrics = []
    
    for line in lines:
        if 'epoch' in line and 'Train_L2' in line:
            metrics = parse_epoch_line(line)
            if metrics:
                epoch_metrics.append(metrics)
    
    # Extract key metrics at switch points
    info['metrics'] = {}
    
    # Get metrics right before Adam->LBFGS switch (if exists)
    if 'adam_to_lbfgs' in switch_points:
        switch_epoch = switch_points['adam_to_lbfgs']
        # Find the closest logged epoch at or before switch
        pre_lbfgs = None
        for m in epoch_metrics:
            if m['epoch'] <= switch_epoch:
                pre_lbfgs = m
            elif m['epoch'] == switch_epoch + 1 and m.get('is_switch'):
                # This is the [SWITCH] line right after switching
                info['metrics']['adam_end'] = {
                    'epoch': m['epoch'],
                    'loss': m['loss'],
                    'train_l2': m['train_l2'],
                    'test_l2': m['test_l2'],
                    'hessian_trace': m['hessian_trace'],
                    'hessian_top_eigenvalue': m['hessian_top_eigenvalue']
                }
                break
        
        # Fallback: use last epoch before switch if no [SWITCH] line found
        if 'adam_end' not in info['metrics'] and pre_lbfgs:
            info['metrics']['adam_end'] = {
                'epoch': pre_lbfgs['epoch'],
                'loss': pre_lbfgs['loss'],
                'train_l2': pre_lbfgs['train_l2'],
                'test_l2': pre_lbfgs['test_l2'],
                'hessian_trace': pre_lbfgs['hessian_trace'],
                'hessian_top_eigenvalue': pre_lbfgs['hessian_top_eigenvalue']
            }
    
    # Get metrics right before LBFGS->NNCG switch (if exists)
    if 'lbfgs_to_nncg' in switch_points:
        switch_epoch = switch_points['lbfgs_to_nncg']
        pre_nncg = None
        for m in epoch_metrics:
            if m['epoch'] <= switch_epoch:
                pre_nncg = m
            elif m['epoch'] == switch_epoch + 1 and m.get('is_switch'):
                # This is the [SWITCH] line right after switching to NNCG
                info['metrics']['lbfgs_end'] = {
                    'epoch': m['epoch'],
                    'loss': m['loss'],
                    'train_l2': m['train_l2'],
                    'test_l2': m['test_l2'],
                    'hessian_trace': m['hessian_trace'],
                    'hessian_top_eigenvalue': m['hessian_top_eigenvalue']
                }
                break
        
        # Fallback
        if 'lbfgs_end' not in info['metrics'] and pre_nncg:
            info['metrics']['lbfgs_end'] = {
                'epoch': pre_nncg['epoch'],
                'loss': pre_nncg['loss'],
                'train_l2': pre_nncg['train_l2'],
                'test_l2': pre_nncg['test_l2'],
                'hessian_trace': pre_nncg['hessian_trace'],
                'hessian_top_eigenvalue': pre_nncg['hessian_top_eigenvalue']
            }
    
    # Check for NNCG failures (check this before final metrics)
    nncg_warnings = content.count('Warning: PCG did not converge')
    nncg_crashed = 'torch._C._LinAlgError' in content or 'linalg.eigh: The algorithm failed to converge' in content
    
    if nncg_warnings > 0:
        info['nncg_warnings'] = nncg_warnings
        info['nncg_failed_steps'] = nncg_warnings
    
    if nncg_crashed:
        info['nncg_crashed'] = True
        info['nncg_crash_reason'] = 'LinAlgError: ill-conditioned matrix or repeated eigenvalues'
    
    # Get final metrics (most robust: from final summary)
    final = parse_final_metrics(content)
    
    # Special handling for NNCG failures
    if info.get('optimizer') == 'adam_lbfgs_nncg' and nncg_crashed:
        # Use lbfgs_end as the final result when NNCG crashes
        if 'lbfgs_end' in info['metrics']:
            # CRITICAL: Use lbfgs_end structure for consistency
            # This ensures BOTH train_loss and test_l2 come from the same epoch
            # when NNCG fails, preventing dishonest selective reporting
            info['metrics']['final'] = info['metrics']['lbfgs_end'].copy()
            info['metrics']['final']['fallback'] = 'lbfgs_end_due_to_nncg_crash'
            info['status'] = 'nncg_failed'
            print(f"  NNCG crashed - using LBFGS end metrics as final result")
        else:
            info['status'] = 'incomplete'
            info['error'] = 'NNCG crashed and no LBFGS end metrics available'
    elif final:
        # Successful completion - use complete final summary
        # Structure: total_loss, train_l2re, test_l2re (all from same final evaluation)
        info['metrics']['final'] = final
        info['status'] = 'success'
    else:
        # Fallback: use last logged epoch line with metrics
        # This ensures loss, train_l2, test_l2 all come from same epoch
        if epoch_metrics:
            last_epoch = epoch_metrics[-1]
            info['metrics']['final'] = {
                'epoch': last_epoch['epoch'],
                'loss': last_epoch['loss'],
                'train_l2': last_epoch['train_l2'],
                'test_l2': last_epoch['test_l2'],
                'hessian_trace': last_epoch['hessian_trace'],
                'hessian_top_eigenvalue': last_epoch['hessian_top_eigenvalue'],
                'fallback': 'last_epoch_line'
            }
            info['status'] = 'partial'
        else:
            info['status'] = 'incomplete'
            info['error'] = 'No metrics found'
    
    return info


def parse_results_directory(results_dir: Path, output_file: Path = None, 
                           filter_optimizer: str = None, filter_seed: int = None) -> List[Dict]:
    """Parse all .out files in results directory with optional filtering.
    
    Args:
        results_dir: Directory containing .out files
        output_file: Path to save JSON output
        filter_optimizer: Only parse files with this optimizer (e.g., 'adam_lbfgs_nncg')
        filter_seed: Only parse files with this seed (e.g., 123)
    """
    if not results_dir.exists():
        print(f"Error: Directory {results_dir} does not exist")
        return []
    
    # Find all .out files
    out_files = list(results_dir.rglob("*.out"))
    
    if not out_files:
        print(f"Warning: No .out files found in {results_dir}")
        return []
    
    print(f"Found {len(out_files)} .out files")
    
    # Pre-filter files if filters are specified
    if filter_optimizer or filter_seed:
        filtered_files = []
        for f in out_files:
            # Quick check in filename (faster than parsing entire file)
            skip = False
            if filter_optimizer and filter_optimizer not in f.name:
                # Still need to check file content for robustness
                try:
                    with open(f, 'r', encoding='utf-8', errors='ignore') as file:
                        header = file.read(2000)  # Read first 2KB
                        if f'Optimizer to use: {filter_optimizer}' not in header:
                            skip = True
                        if filter_seed and f'Seed set to: {filter_seed}' not in header:
                            skip = True
                except:
                    skip = True
            elif filter_seed:
                try:
                    with open(f, 'r', encoding='utf-8', errors='ignore') as file:
                        header = file.read(1000)  # Read first 1KB
                        if f'Seed set to: {filter_seed}' not in header:
                            skip = True
                except:
                    skip = True
            
            if not skip:
                filtered_files.append(f)
        
        out_files = filtered_files
        print(f"After filtering: {len(out_files)} files match criteria")
        if filter_optimizer:
            print(f"  Filter: optimizer={filter_optimizer}")
        if filter_seed:
            print(f"  Filter: seed={filter_seed}")
    
    results = []
    for out_file in sorted(out_files):
        print(f"Parsing: {out_file.name}")
        result = parse_log_file(out_file)
        results.append(result)
        
        # Print summary
        status = result.get('status', 'unknown')
        print(f"  Status: {status}")
        if status == 'success' or status == 'partial':
            metrics = result.get('metrics', {})
            if 'adam_end' in metrics:
                print(f"    Adam end (epoch {metrics['adam_end']['epoch']}): "
                      f"Loss={metrics['adam_end']['loss']:.2e}, "
                      f"Test_L2={metrics['adam_end']['test_l2']:.4f}")
            if 'lbfgs_end' in metrics:
                print(f"    LBFGS end (epoch {metrics['lbfgs_end']['epoch']}): "
                      f"Loss={metrics['lbfgs_end']['loss']:.2e}, "
                      f"Test_L2={metrics['lbfgs_end']['test_l2']:.4f}")
            if 'final' in metrics:
                final = metrics['final']
                if 'test_l2re' in final:
                    print(f"    Final: Loss={final['total_loss']:.2e}, "
                          f"Test_L2={final['test_l2re']:.4f}")
                elif 'test_l2' in final:
                    print(f"    Final (epoch {final.get('epoch', 'N/A')}): "
                          f"Loss={final['loss']:.2e}, "
                          f"Test_L2={final['test_l2']:.4f}")
        elif status == 'error':
            print(f"    Error: {result.get('error', 'Unknown error')}")
    
    # Save to JSON
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    return results


def generate_summary(results: List[Dict]) -> Dict:
    """Generate a summary of parsed results grouped by configuration."""
    summary = {
        'total_experiments': len(results),
        'successful': sum(1 for r in results if r.get('status') == 'success'),
        'partial': sum(1 for r in results if r.get('status') == 'partial'),
        'nncg_failed': sum(1 for r in results if r.get('status') == 'nncg_failed'),
        'failed': sum(1 for r in results if r.get('status') in ['error', 'incomplete']),
        'by_config': {}
    }
    
    # Group by optimizer, beta, num_res
    for result in results:
        if result.get('status') in ['error', 'incomplete']:
            continue
        # Note: 'nncg_failed' is treated as usable since it has lbfgs_end metrics
        
        opt = result.get('optimizer', 'unknown')
        beta = result.get('beta', 'unknown')
        num_res = result.get('num_res', 'unknown')
        seed = result.get('seed', 'unknown')
        
        key = f"{opt}_beta{beta}_n{num_res}"
        
        if key not in summary['by_config']:
            summary['by_config'][key] = {
                'optimizer': opt,
                'beta': beta,
                'num_res': num_res,
                'seeds': [],
                'results': []
            }
        
        summary['by_config'][key]['seeds'].append(seed)
        summary['by_config'][key]['results'].append({
            'seed': seed,
            'metrics': result.get('metrics', {})
        })
    
    return summary


def generate_visualization_format(results: List[Dict], metric: str = 'test_l2') -> Dict:
    """Generate data in visualization-friendly format.
    
    Args:
        results: List of parsed experiment results
        metric: Metric to extract ('test_l2', 'train_l2', 'loss', etc.)
    
    Returns:
        Dictionary with structured data for heatmap/line plot visualization
    """
    from collections import defaultdict
    
    # Filter out failed experiments
    valid_results = [r for r in results if r.get('status') in ['success', 'partial', 'nncg_failed']]
    
    if not valid_results:
        return {
            'title': 'No valid results',
            'x_axis': [],
            'y_axis': [],
            'data_matrix': [],
            'units': {},
            'notes': 'No valid experiments found'
        }
    
    # Determine the type of experiment from first result
    first = valid_results[0]
    pde_type = first.get('pde', 'Unknown PDE')
    optimizer = first.get('optimizer', 'unknown')
    
    # Collect unique beta and num_res values
    betas = sorted(set(r.get('beta') for r in valid_results if r.get('beta') is not None))
    num_res_values = sorted(set(r.get('num_res') for r in valid_results if r.get('num_res') is not None))
    
    # Create data matrix: rows = num_res (descending), cols = beta (ascending)
    # This allows for heatmap where Y-axis shows resolution and X-axis shows beta
    num_res_values_desc = sorted(num_res_values, reverse=True)
    
    # Initialize matrix with None
    data_matrix = [[None for _ in betas] for _ in num_res_values_desc]
    
    # Fill matrix with averaged metrics across seeds
    config_metrics = defaultdict(list)  # (beta, num_res) -> [metrics]
    
    for result in valid_results:
        beta = result.get('beta')
        num_res = result.get('num_res')
        
        if beta is None or num_res is None:
            continue
        
        # Extract the requested metric from final results
        metrics = result.get('metrics', {})
        final = metrics.get('final', {})
        
        # Try different metric names
        value = None
        if metric == 'test_l2':
            value = final.get('test_l2re') or final.get('test_l2')
        elif metric == 'train_l2':
            value = final.get('train_l2re') or final.get('train_l2')
        elif metric == 'loss':
            value = final.get('total_loss') or final.get('loss')
        elif metric in final:
            value = final.get(metric)
        
        if value is not None:
            config_metrics[(beta, num_res)].append(value)
    
    # Average across seeds and fill matrix
    for (beta, num_res), values in config_metrics.items():
        if not values:
            continue
        
        try:
            beta_idx = betas.index(beta)
            num_res_idx = num_res_values_desc.index(num_res)
            data_matrix[num_res_idx][beta_idx] = sum(values) / len(values)
        except (ValueError, IndexError):
            continue
    
    # Determine metric name for display
    metric_display = {
        'test_l2': 'Test L2 Error',
        'train_l2': 'Train L2 Error',
        'loss': 'Total Loss'
    }.get(metric, metric)
    
    return {
        'title': f'{pde_type.upper()} - {optimizer.upper()}',
        'x_axis': [float(b) for b in betas],  # Beta values
        'y_axis': [int(n) for n in num_res_values_desc],  # Number of collocation points (descending)
        'data_matrix': data_matrix,
        'units': {
            'x': 'Beta (PDE Parameter)',
            'y': 'Number of Collocation Points',
            'data': metric_display
        },
        'optimizer': optimizer,
        'pde_type': pde_type,
        'metric': metric,
        'notes': f'Averaged across seeds. None values indicate missing/failed experiments.'
    }


def main():
    parser = argparse.ArgumentParser(
        description='Parse PINN experiment results from .out files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Parse all files
  python parse_results.py results_nncg/convection/results/
  
  # Parse only adam_lbfgs_nncg experiments
  python parse_results.py results_nncg/convection/results/ --optimizer adam_lbfgs_nncg
  
  # Parse only seed 123
  python parse_results.py results_nncg/convection/results/ --seed 123
  
  # Parse adam_lbfgs_nncg with seed 123 and generate visualization format
  python parse_results.py results_nncg/convection/results/ --optimizer adam_lbfgs_nncg --seed 123 --viz-format
        """)
    parser.add_argument('results_dir', type=str, help='Directory containing .out files')
    parser.add_argument('--output', '-o', type=str, help='Output JSON file (default: parsed_results.json)')
    parser.add_argument('--summary', '-s', type=str, help='Summary JSON file (default: results_summary.json)')
    parser.add_argument('--optimizer', type=str, choices=['lbfgs', 'adam_lbfgs', 'adam_lbfgs_nncg'],
                       help='Filter by optimizer type')
    parser.add_argument('--seed', type=int, help='Filter by seed number')
    parser.add_argument('--viz-format', action='store_true', 
                       help='Generate visualization-friendly format (heatmap data)')
    parser.add_argument('--metric', type=str, default='test_l2',
                       choices=['test_l2', 'train_l2', 'loss'],
                       help='Metric to extract for visualization (default: test_l2)')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_file = Path(args.output) if args.output else results_dir / 'parsed_results.json'
    summary_file = Path(args.summary) if args.summary else results_dir / 'results_summary.json'
    
    # Parse all results with optional filters
    results = parse_results_directory(results_dir, output_file, 
                                     filter_optimizer=args.optimizer,
                                     filter_seed=args.seed)
    
    # Generate summary
    if results:
        summary = generate_summary(results)
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nSummary saved to: {summary_file}")
        
        print(f"\n{'='*60}")
        print(f"Summary: {summary['successful']} successful, "
              f"{summary['partial']} partial, "
              f"{summary['nncg_failed']} NNCG failed (using LBFGS end), "
              f"{summary['failed']} failed out of {summary['total_experiments']} experiments")
        print(f"{'='*60}")
        
        # Generate visualization format if requested
        if args.viz_format:
            viz_data = generate_visualization_format(results, metric=args.metric)
            viz_file = results_dir / f'viz_data_{args.metric}.json'
            with open(viz_file, 'w') as f:
                json.dump(viz_data, f, indent=2)
            print(f"\nVisualization data saved to: {viz_file}")
            print(f"  Title: {viz_data['title']}")
            print(f"  X-axis ({viz_data['units']['x']}): {viz_data['x_axis']}")
            print(f"  Y-axis ({viz_data['units']['y']}): {viz_data['y_axis']}")
            print(f"  Data metric: {viz_data['units']['data']}")


if __name__ == '__main__':
    main()
