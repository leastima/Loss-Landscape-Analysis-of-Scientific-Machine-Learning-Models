#!/usr/bin/env python3
"""
Demo script showing the additive merge workflow.
Creates example parsed results and demonstrates merging.
"""

import json
from pathlib import Path


def create_demo_result(pde='convection', optimizer='adam_lbfgs_nncg', 
                       beta=10.0, num_res=2000, seed=123):
    """Create a demo parsed result."""
    return {
        'seed': seed,
        'pde': pde,
        'beta': beta,
        'optimizer': optimizer,
        'num_res': num_res,
        'total_epochs': 10000,
        'switch_points': {
            'adam_to_lbfgs': 2000,
            'lbfgs_to_nncg': 5000
        },
        'metrics': {
            'adam_end': {
                'epoch': 2000,
                'loss': 0.05,
                'train_l2': 0.15,
                'test_l2': 0.16,
                'hessian_trace': 500.0,
                'hessian_top_eigenvalue': 250.0
            },
            'lbfgs_end': {
                'epoch': 5000,
                'loss': 0.001,
                'train_l2': 0.03,
                'test_l2': 0.032,
                'hessian_trace': 100.0,
                'hessian_top_eigenvalue': 50.0
            },
            'final': {
                'total_loss': 0.0001,
                'loss_res': 0.00008,
                'loss_bc': 0.00001,
                'loss_ic': 0.00001,
                'train_l1re': 0.001,
                'train_l2re': 0.002,
                'test_l1re': 0.0012,
                'test_l2re': 0.0021
            }
        },
        'status': 'success',
        'filepath': f'/fake/path/results_{seed}.out'
    }


def create_demo_files():
    """Create demo parsed result files."""
    
    # Local results: seed 123
    local_results = [
        create_demo_result(seed=123, beta=10.0, num_res=2000),
        create_demo_result(seed=123, beta=10.0, num_res=4000),
        create_demo_result(seed=123, beta=20.0, num_res=2000),
    ]
    
    with open('demo_local_seed123.json', 'w') as f:
        json.dump(local_results, f, indent=2)
    print("✓ Created demo_local_seed123.json (3 experiments, seed 123)")
    
    # Server A results: seeds 456, 789
    serverA_results = [
        create_demo_result(seed=456, beta=10.0, num_res=2000),
        create_demo_result(seed=456, beta=10.0, num_res=4000),
        create_demo_result(seed=456, beta=20.0, num_res=2000),
        create_demo_result(seed=789, beta=10.0, num_res=2000),
        create_demo_result(seed=789, beta=10.0, num_res=4000),
        create_demo_result(seed=789, beta=20.0, num_res=2000),
    ]
    
    with open('demo_serverA_seeds.json', 'w') as f:
        json.dump(serverA_results, f, indent=2)
    print("✓ Created demo_serverA_seeds.json (6 experiments, seeds 456, 789)")
    
    # Server B results: seeds 111, 222
    serverB_results = [
        create_demo_result(seed=111, beta=10.0, num_res=2000),
        create_demo_result(seed=111, beta=10.0, num_res=4000),
        create_demo_result(seed=222, beta=10.0, num_res=2000),
        create_demo_result(seed=222, beta=20.0, num_res=2000),
    ]
    
    with open('demo_serverB_seeds.json', 'w') as f:
        json.dump(serverB_results, f, indent=2)
    print("✓ Created demo_serverB_seeds.json (4 experiments, seeds 111, 222)")
    
    # Updated result for seed 123 (to demonstrate override)
    updated_local = [create_demo_result(seed=123, beta=10.0, num_res=2000)]
    updated_local[0]['metrics']['final']['test_l2re'] = 0.0018  # Improved result
    
    with open('demo_updated_seed123.json', 'w') as f:
        json.dump(updated_local, f, indent=2)
    print("✓ Created demo_updated_seed123.json (1 experiment, updated seed 123)")


def demo_workflow():
    """Demonstrate the complete merge workflow."""
    import subprocess
    
    print("\n" + "="*80)
    print("DEMO: Additive Multi-Source Workflow")
    print("="*80 + "\n")
    
    print("Scenario: You have experiments from 3 sources:")
    print("  - Local: seed 123 (3 configs)")
    print("  - Server A: seeds 456, 789 (6 configs)")
    print("  - Server B: seeds 111, 222 (4 configs)")
    print()
    
    # Step 1: Create demo files
    print("Step 1: Creating demo parsed result files...")
    create_demo_files()
    
    # Step 2: First merge (local + serverA)
    print("\n" + "-"*80)
    print("Step 2: Merge local and Server A results")
    print("-"*80)
    cmd = [
        'python', 'merge_results.py',
        'demo_local_seed123.json',
        'demo_serverA_seeds.json',
        '-o', 'demo_merged_v1.json',
        '--summary', 'demo_summary_v1.json'
    ]
    print(f"Command: {' '.join(cmd)}\n")
    subprocess.run(cmd)
    
    # Step 3: Add Server B
    print("\n" + "-"*80)
    print("Step 3: Add Server B results to merged data")
    print("-"*80)
    cmd = [
        'python', 'merge_results.py',
        'demo_merged_v1.json',
        'demo_serverB_seeds.json',
        '-o', 'demo_merged_v2.json',
        '--summary', 'demo_summary_v2.json'
    ]
    print(f"Command: {' '.join(cmd)}\n")
    subprocess.run(cmd)
    
    # Step 4: Update with improved result
    print("\n" + "-"*80)
    print("Step 4: Update with improved seed 123 (demonstrates override)")
    print("-"*80)
    cmd = [
        'python', 'merge_results.py',
        'demo_merged_v2.json',
        'demo_updated_seed123.json',
        '-o', 'demo_merged_final.json',
        '--summary', 'demo_summary_final.json'
    ]
    print(f"Command: {' '.join(cmd)}\n")
    subprocess.run(cmd)
    
    # Step 5: Generate visualization data
    print("\n" + "-"*80)
    print("Step 5: Generate visualization data (auto-averages across seeds)")
    print("-"*80)
    cmd = [
        'python', 'generate_viz_data.py',
        'demo_merged_final.json',
        '-o', 'demo_viz_data.json'
    ]
    print(f"Command: {' '.join(cmd)}\n")
    subprocess.run(cmd)
    
    # Step 6: Analyze results
    print("\n" + "-"*80)
    print("Step 6: Analyze merged results")
    print("-"*80)
    cmd = [
        'python', 'analyze_results.py',
        'demo_merged_final.json',
        '--table'
    ]
    print(f"Command: {' '.join(cmd)}\n")
    subprocess.run(cmd)
    
    # Summary
    print("\n" + "="*80)
    print("DEMO COMPLETE")
    print("="*80)
    print("\nGenerated files:")
    print("  - demo_merged_final.json        ← Use this for analysis/visualization")
    print("  - demo_summary_final.json       ← Merge statistics")
    print("  - demo_viz_data.json           ← Visualization data (averaged)")
    print("\nCleanup:")
    print("  rm demo_*.json")
    print("\nNext steps:")
    print("  1. Use your real parsed results instead of demo files")
    print("  2. Transfer parsed JSONs from servers (scp server:~/parsed.json ./)")
    print("  3. Merge all sources: python merge_results.py file1.json file2.json -o merged.json")
    print("  4. Generate visualizations: python generate_viz_data.py merged.json")
    print()


if __name__ == '__main__':
    demo_workflow()
