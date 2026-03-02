#!/usr/bin/env python3
"""
Check consistency between different metric extractions.
Verifies that train_loss and test_l2 are using the same set of experiments.
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict


def check_consistency(parsed_json: Path, phase: str = 'final'):
    """Check if train_loss and test_l2 have the same data coverage."""
    
    with open(parsed_json, 'r') as f:
        results = json.load(f)
    
    # Filter valid results
    valid_results = [r for r in results if r.get('status') in ['success', 'partial', 'nncg_failed']]
    
    print(f"\n{'='*70}")
    print(f"Checking data consistency for phase: {phase}")
    print(f"{'='*70}\n")
    
    # Track which configs have which metrics
    has_train_loss = set()
    has_test_l2 = set()
    has_both = set()
    
    missing_train_loss = []
    missing_test_l2 = []
    
    for result in valid_results:
        beta = result.get('beta')
        num_res = result.get('num_res')
        seed = result.get('seed')
        status = result.get('status')
        
        if beta is None or num_res is None:
            continue
        
        config_key = (beta, num_res, seed)
        metrics = result.get('metrics', {})
        phase_data = metrics.get(phase, {})
        
        # Check for train_loss
        train_loss = phase_data.get('loss') or phase_data.get('total_loss')
        test_l2 = phase_data.get('test_l2re') or phase_data.get('test_l2')
        
        if train_loss is not None:
            has_train_loss.add(config_key)
        else:
            missing_train_loss.append({
                'beta': beta,
                'num_res': num_res,
                'seed': seed,
                'status': status,
                'phase_data_keys': list(phase_data.keys())
            })
        
        if test_l2 is not None:
            has_test_l2.add(config_key)
        else:
            missing_test_l2.append({
                'beta': beta,
                'num_res': num_res,
                'seed': seed,
                'status': status,
                'phase_data_keys': list(phase_data.keys())
            })
        
        if train_loss is not None and test_l2 is not None:
            has_both.add(config_key)
    
    # Report findings
    print(f"Total valid experiments: {len(valid_results)}")
    print(f"Experiments with train_loss: {len(has_train_loss)}")
    print(f"Experiments with test_l2: {len(has_test_l2)}")
    print(f"Experiments with BOTH: {len(has_both)}")
    
    only_train_loss = has_train_loss - has_test_l2
    only_test_l2 = has_test_l2 - has_train_loss
    
    if only_train_loss:
        print(f"\n⚠️  WARNING: {len(only_train_loss)} experiments have train_loss but NOT test_l2:")
        for config in sorted(only_train_loss)[:5]:  # Show first 5
            beta, num_res, seed = config
            print(f"   beta={beta}, num_res={num_res}, seed={seed}")
        if len(only_train_loss) > 5:
            print(f"   ... and {len(only_train_loss) - 5} more")
    
    if only_test_l2:
        print(f"\n⚠️  WARNING: {len(only_test_l2)} experiments have test_l2 but NOT train_loss:")
        for config in sorted(only_test_l2)[:5]:  # Show first 5
            beta, num_res, seed = config
            print(f"   beta={beta}, num_res={num_res}, seed={seed}")
        if len(only_test_l2) > 5:
            print(f"   ... and {len(only_test_l2) - 5} more")
    
    if not only_train_loss and not only_test_l2:
        print(f"\n✅ GOOD: All experiments have BOTH train_loss and test_l2")
        print(f"   Data is consistent - no selective reporting")
    else:
        print(f"\n❌ PROBLEM: Data coverage is INCONSISTENT")
        print(f"   This leads to different heatmap regions for train_loss vs test_l2")
        print(f"   This is dishonest selective reporting!")
    
    # Show detailed info for missing metrics
    if missing_train_loss:
        print(f"\n{'='*70}")
        print(f"Detailed info for experiments missing train_loss:")
        print(f"{'='*70}")
        for item in missing_train_loss[:3]:
            print(f"\nbeta={item['beta']}, num_res={item['num_res']}, seed={item['seed']}")
            print(f"  Status: {item['status']}")
            print(f"  Available keys in phase_data: {item['phase_data_keys']}")
    
    if missing_test_l2:
        print(f"\n{'='*70}")
        print(f"Detailed info for experiments missing test_l2:")
        print(f"{'='*70}")
        for item in missing_test_l2[:3]:
            print(f"\nbeta={item['beta']}, num_res={item['num_res']}, seed={item['seed']}")
            print(f"  Status: {item['status']}")
            print(f"  Available keys in phase_data: {item['phase_data_keys']}")
    
    # Group by (beta, num_res) to see which configs are affected
    if only_train_loss or only_test_l2:
        print(f"\n{'='*70}")
        print(f"Affected (beta, num_res) configurations:")
        print(f"{'='*70}")
        
        affected_configs = defaultdict(lambda: {'only_train': 0, 'only_test': 0})
        
        for beta, num_res, seed in only_train_loss:
            affected_configs[(beta, num_res)]['only_train'] += 1
        
        for beta, num_res, seed in only_test_l2:
            affected_configs[(beta, num_res)]['only_test'] += 1
        
        for config, counts in sorted(affected_configs.items()):
            beta, num_res = config
            print(f"beta={beta:3.0f}, num_res={num_res:5d}: "
                  f"{counts['only_train']} seeds missing test_l2, "
                  f"{counts['only_test']} seeds missing train_loss")
    
    return len(has_both), len(only_train_loss), len(only_test_l2)


def main():
    parser = argparse.ArgumentParser(
        description='Check consistency between train_loss and test_l2 data coverage')
    parser.add_argument('parsed_json', type=str, help='Parsed results JSON file')
    parser.add_argument('--phase', type=str, default='final',
                       choices=['final', 'lbfgs_end', 'adam_end'],
                       help='Which phase to check (default: final)')
    
    args = parser.parse_args()
    
    parsed_json = Path(args.parsed_json)
    if not parsed_json.exists():
        print(f"Error: {parsed_json} does not exist")
        return
    
    both, only_train, only_test = check_consistency(parsed_json, args.phase)
    
    print(f"\n{'='*70}")
    print(f"SUMMARY:")
    print(f"  Consistent experiments (have both): {both}")
    print(f"  Inconsistent (only train_loss): {only_train}")
    print(f"  Inconsistent (only test_l2): {only_test}")
    
    if only_train or only_test:
        print(f"\n⚠️  RECOMMENDATION: Re-parse with stricter validation")
        print(f"     or exclude inconsistent experiments from analysis")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
