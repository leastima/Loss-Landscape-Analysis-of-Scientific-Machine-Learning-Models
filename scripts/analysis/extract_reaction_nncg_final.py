#!/usr/bin/env python3
"""
Extract NNCG final metrics from parsed_results_reaction.json.
This creates a JSON file with metrics at the final epoch (NNCG end).
"""

import json
import numpy as np
from collections import defaultdict


def extract_nncg_final_metrics(parsed_results_file, output_file):
    """
    Extract NNCG final metrics and organize into 2D grid format.
    
    Args:
        parsed_results_file: Path to parsed_results_reaction.json
        output_file: Path to save the NNCG final metrics JSON
    """
    print(f"Loading: {parsed_results_file}")
    with open(parsed_results_file, 'r') as f:
        parsed_data = json.load(f)
    
    # Collect all unique rho values and num_res values
    rho_values = set()
    num_res_values = set()
    
    # Store metrics by (rho, num_res) - we'll average across seeds
    metrics_grid = defaultdict(lambda: {
        'train_l2': [],
        'test_l2': [],
        'loss': []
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
        
        # Extract final metrics
        metrics = entry.get('metrics', {})
        
        if 'final' in metrics:
            final_metrics = metrics['final']
            
            # Skip experiments where NNCG failed (fallback to L-BFGS)
            if final_metrics.get('fallback'):
                continue
            
            # Check if NNCG succeeded (has relative errors)
            # Successful NNCG: has total_loss, train_l2re, test_l2re
            # We want relative errors for comparison with L-BFGS
            
            train_l2 = final_metrics.get('train_l2re')
            test_l2 = final_metrics.get('test_l2re')
            loss = final_metrics.get('total_loss')
            
            if train_l2 is not None and test_l2 is not None and loss is not None:
                metrics_grid[(rho, num_res)]['train_l2'].append(train_l2)
                metrics_grid[(rho, num_res)]['test_l2'].append(test_l2)
                metrics_grid[(rho, num_res)]['loss'].append(loss)
                experiments_with_metrics += 1
    
    print(f"Found metrics for {experiments_with_metrics} experiments")
    
    # Sort the axes
    rho_list = sorted(rho_values)
    num_res_list = sorted(num_res_values)
    
    print(f"\nGrid dimensions: {len(rho_list)} x {len(num_res_list)}")
    print(f"Rho values: {rho_list}")
    print(f"Num_res values: {num_res_list}")
    
    # Create 2D matrices for each metric (averaging across seeds)
    train_l2_matrix = []
    test_l2_matrix = []
    loss_matrix = []
    
    for num_res in num_res_list:
        train_l2_row = []
        test_l2_row = []
        loss_row = []
        
        for rho in rho_list:
            key = (rho, num_res)
            
            if key in metrics_grid and len(metrics_grid[key]['train_l2']) > 0:
                # Average across seeds
                train_l2_row.append(np.mean(metrics_grid[key]['train_l2']))
                test_l2_row.append(np.mean(metrics_grid[key]['test_l2']))
                loss_row.append(np.mean(metrics_grid[key]['loss']))
            else:
                train_l2_row.append(None)
                test_l2_row.append(None)
                loss_row.append(None)
        
        train_l2_matrix.append(train_l2_row)
        test_l2_matrix.append(test_l2_row)
        loss_matrix.append(loss_row)
    
    # Count filled cells
    train_l2_filled = sum(1 for row in train_l2_matrix for val in row if val is not None)
    test_l2_filled = sum(1 for row in test_l2_matrix for val in row if val is not None)
    total_cells = len(rho_list) * len(num_res_list)
    
    print(f"\nFilled cells:")
    print(f"  Train L2: {train_l2_filled}/{total_cells}")
    print(f"  Test L2: {test_l2_filled}/{total_cells}")
    
    # Create output JSON in the same format as the original reaction data
    output_data = {
        'x_axis': rho_list,
        'y_axis': num_res_list,
        'data_matrices': {
            'train_l2': train_l2_matrix,
            'test_l2': test_l2_matrix,
            'loss': loss_matrix
        }
    }
    
    print(f"\nSaving to: {output_file}")
    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print("\n✓ NNCG final metrics extracted successfully!")


def main():
    import sys
    
    print("="*60)
    print("Extracting NNCG Final Metrics from Parsed Results")
    print("="*60)
    
    # Accept command-line arguments or use defaults
    if len(sys.argv) >= 2:
        parsed_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) >= 3 else 'reaction_nncg_final_new.json'
    else:
        parsed_file = 'parsed_results_reaction.json'
        output_file = 'reaction_nncg_final.json'
    
    extract_nncg_final_metrics(parsed_file, output_file)


if __name__ == '__main__':
    main()
