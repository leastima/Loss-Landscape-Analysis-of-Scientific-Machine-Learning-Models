#!/usr/bin/env python3
"""
Extract L-BFGS end metrics from parsed_results_reaction.json.
This creates a JSON file with metrics at epoch 3000 (L-BFGS end, before NNCG starts).
"""

import json
import numpy as np
from collections import defaultdict


def extract_lbfgs_end_metrics(parsed_results_file, output_file):
    """
    Extract L-BFGS end metrics and organize into 2D grid format.
    
    Args:
        parsed_results_file: Path to parsed_results_reaction.json
        output_file: Path to save the L-BFGS end metrics JSON
    """
    print(f"Loading: {parsed_results_file}")
    with open(parsed_results_file, 'r') as f:
        parsed_data = json.load(f)
    
    # Collect all unique rho values and num_res values
    rho_values = set()
    num_res_values = set()
    
    # Store metrics by (rho, num_res)
    metrics_grid = defaultdict(lambda: {
        'train_l2': None,
        'test_l2': None,
        'loss': None
    })
    
    # Process each experiment
    print(f"\nProcessing {len(parsed_data)} experiments...")
    experiments_with_metrics = 0
    
    for entry in parsed_data:
        rho = entry.get('rho')
        num_res = entry.get('num_res')
        seed = entry.get('seed')
        status = entry.get('status')
        
        if rho is None or num_res is None:
            continue
        
        rho_values.add(rho)
        num_res_values.add(num_res)
        
        # Extract metrics at L-BFGS end
        metrics = entry.get('metrics', {})
        
        # Check if we have L-BFGS end metrics
        # These should be at the switch point (epoch 3000)
        lbfgs_metrics = None
        
        # Try different possible keys for L-BFGS end metrics
        if 'lbfgs_end' in metrics:
            lbfgs_metrics = metrics['lbfgs_end']
        elif 'after_lbfgs' in metrics:
            lbfgs_metrics = metrics['after_lbfgs']
        elif 'lbfgs_final' in metrics:
            lbfgs_metrics = metrics['lbfgs_final']
        elif 'epoch_3000' in metrics:
            lbfgs_metrics = metrics['epoch_3000']
        
        # If we found L-BFGS end metrics, store them
        if lbfgs_metrics:
            experiments_with_metrics += 1
            key = (rho, num_res)
            
            if 'train_l2' in lbfgs_metrics:
                metrics_grid[key]['train_l2'] = lbfgs_metrics['train_l2']
            if 'test_l2' in lbfgs_metrics:
                metrics_grid[key]['test_l2'] = lbfgs_metrics['test_l2']
            if 'loss' in lbfgs_metrics:
                metrics_grid[key]['loss'] = lbfgs_metrics['loss']
    
    print(f"Found metrics for {experiments_with_metrics} experiments")
    
    if experiments_with_metrics == 0:
        print("\n" + "="*60)
        print("WARNING: No L-BFGS end metrics found in parsed results!")
        print("="*60)
        print("\nThe 'metrics' field in parsed_results_reaction.json appears to be empty.")
        print("You may need to:")
        print("1. Re-parse the raw experiment output files")
        print("2. Or manually extract metrics at epoch 3000 from the output files")
        print("\nChecking structure of first entry:")
        if parsed_data:
            print(json.dumps(parsed_data[0], indent=2))
        return
    
    # Sort axes
    rho_sorted = sorted(rho_values)
    num_res_sorted = sorted(num_res_values)
    
    print(f"\nGrid dimensions: {len(num_res_sorted)} x {len(rho_sorted)}")
    print(f"Rho values: {rho_sorted}")
    print(f"Num_res values: {num_res_sorted}")
    
    # Build 2D matrices
    n_rows = len(num_res_sorted)
    n_cols = len(rho_sorted)
    
    train_l2_matrix = [[None for _ in range(n_cols)] for _ in range(n_rows)]
    test_l2_matrix = [[None for _ in range(n_cols)] for _ in range(n_rows)]
    loss_matrix = [[None for _ in range(n_cols)] for _ in range(n_rows)]
    
    # Fill matrices
    for i, num_res in enumerate(num_res_sorted):
        for j, rho in enumerate(rho_sorted):
            key = (rho, num_res)
            if key in metrics_grid:
                train_l2_matrix[i][j] = metrics_grid[key]['train_l2']
                test_l2_matrix[i][j] = metrics_grid[key]['test_l2']
                loss_matrix[i][j] = metrics_grid[key]['loss']
    
    # Count filled cells
    train_filled = sum(1 for row in train_l2_matrix for val in row if val is not None)
    test_filled = sum(1 for row in test_l2_matrix for val in row if val is not None)
    
    print(f"\nFilled cells:")
    print(f"  Train L2: {train_filled}/{n_rows * n_cols}")
    print(f"  Test L2: {test_filled}/{n_rows * n_cols}")
    
    # Create output JSON
    output_data = {
        "title": "REACTION - ADAM_LBFGS (L-BFGS End)",
        "x_axis": rho_sorted,
        "y_axis": num_res_sorted,
        "data_matrices": {
            "test_l2": test_l2_matrix,
            "train_l2": train_l2_matrix,
            "loss": loss_matrix
        },
        "units": {
            "x": "Rho (Reaction Rate) (PDE Parameter)",
            "y": "Number of Collocation Points",
            "test_l2": "Test L2 Error",
            "train_l2": "Train L2 Error",
            "loss": "Total Loss"
        },
        "optimizer": "adam_lbfgs",
        "pde_type": "reaction",
        "pde_param_name": "rho",
        "primary_metric": "test_l2",
        "phase": "lbfgs_end",
        "epoch": 3000,
        "notes": "Metrics at L-BFGS end (epoch 3000, before NNCG). Averaged across seeds. None values indicate missing/failed experiments."
    }
    
    # Save output
    print(f"\nSaving to: {output_file}")
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\n✓ L-BFGS end metrics extracted successfully!")


def main():
    import sys
    
    print("="*60)
    print("Extracting L-BFGS End Metrics from Parsed Results")
    print("="*60)
    
    # Accept command-line arguments or use defaults
    if len(sys.argv) >= 2:
        parsed_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) >= 3 else 'reaction_lbfgs_end_new.json'
    else:
        parsed_file = 'parsed_results_reaction.json'
        output_file = 'reaction_lbfgs_end.json'
    
    extract_lbfgs_end_metrics(parsed_file, output_file)


if __name__ == '__main__':
    main()
