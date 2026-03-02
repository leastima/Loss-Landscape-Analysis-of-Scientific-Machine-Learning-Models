#!/usr/bin/env python3
"""
Merge parsed results from multiple JSON files.
Handles incremental addition of new experiment results from different sources.
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Set


def load_json(file_path: Path) -> List[Dict]:
    """Load parsed results from a JSON file."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        # Handle both raw list and wrapped format
        if isinstance(data, dict) and 'results' in data:
            return data['results']
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"Warning: Failed to load {file_path}: {e}")
        return []


def create_experiment_key(result: Dict) -> str:
    """Create a unique key for an experiment based on configuration and seed."""
    pde = result.get('pde', 'unknown')
    optimizer = result.get('optimizer', 'unknown')
    beta = result.get('beta', 'unknown')
    num_res = result.get('num_res', 'unknown')
    seed = result.get('seed', 'unknown')
    
    return f"{pde}_{optimizer}_beta{beta}_n{num_res}_seed{seed}"


def merge_results(json_files: List[Path], output_file: Path, 
                 prefer_newer: bool = True) -> Dict:
    """Merge results from multiple JSON files.
    
    Args:
        json_files: List of JSON files to merge
        output_file: Output file path
        prefer_newer: If True, newer files override older ones for duplicate experiments
    
    Returns:
        Dictionary with merged results and statistics
    """
    all_results = {}
    file_stats = {}
    
    # Process files in order (later files can override earlier ones if prefer_newer=True)
    for json_file in json_files:
        if not json_file.exists():
            print(f"Warning: File {json_file} not found, skipping")
            continue
        
        print(f"\nProcessing: {json_file}")
        results = load_json(json_file)
        
        if not results:
            print(f"  No valid results found")
            continue
        
        file_stats[str(json_file)] = {
            'total': len(results),
            'added': 0,
            'updated': 0,
            'skipped': 0
        }
        
        for result in results:
            key = create_experiment_key(result)
            
            if key in all_results:
                if prefer_newer:
                    # Update with newer result
                    all_results[key] = result
                    file_stats[str(json_file)]['updated'] += 1
                    print(f"  Updated: {key}")
                else:
                    # Keep existing result
                    file_stats[str(json_file)]['skipped'] += 1
                    print(f"  Skipped (duplicate): {key}")
            else:
                # New experiment
                all_results[key] = result
                file_stats[str(json_file)]['added'] += 1
                print(f"  Added: {key}")
    
    # Convert back to list
    merged_results = list(all_results.values())
    
    # Save merged results
    with open(output_file, 'w') as f:
        json.dump(merged_results, f, indent=2)
    
    # Generate summary
    summary = {
        'total_experiments': len(merged_results),
        'sources': len([f for f in json_files if f.exists()]),
        'file_stats': file_stats,
        'status_counts': {},
        'by_config': {}
    }
    
    # Count by status
    for result in merged_results:
        status = result.get('status', 'unknown')
        summary['status_counts'][status] = summary['status_counts'].get(status, 0) + 1
    
    # Group by configuration (without seed)
    for result in merged_results:
        pde = result.get('pde', 'unknown')
        optimizer = result.get('optimizer', 'unknown')
        beta = result.get('beta', 'unknown')
        num_res = result.get('num_res', 'unknown')
        seed = result.get('seed', 'unknown')
        
        config_key = f"{pde}_{optimizer}_beta{beta}_n{num_res}"
        
        if config_key not in summary['by_config']:
            summary['by_config'][config_key] = {
                'pde': pde,
                'optimizer': optimizer,
                'beta': beta,
                'num_res': num_res,
                'seeds': [],
                'status_counts': {}
            }
        
        summary['by_config'][config_key]['seeds'].append(seed)
        status = result.get('status', 'unknown')
        summary['by_config'][config_key]['status_counts'][status] = \
            summary['by_config'][config_key]['status_counts'].get(status, 0) + 1
    
    return summary


def print_summary(summary: Dict):
    """Print merge summary."""
    print(f"\n{'='*80}")
    print("MERGE SUMMARY")
    print(f"{'='*80}")
    
    print(f"\nTotal experiments: {summary['total_experiments']}")
    print(f"Sources merged: {summary['sources']}")
    
    print(f"\nStatus counts:")
    for status, count in sorted(summary['status_counts'].items()):
        print(f"  {status}: {count}")
    
    print(f"\nPer-file statistics:")
    for file_path, stats in summary['file_stats'].items():
        print(f"\n  {Path(file_path).name}:")
        print(f"    Total: {stats['total']}")
        print(f"    Added: {stats['added']}")
        print(f"    Updated: {stats['updated']}")
        print(f"    Skipped: {stats['skipped']}")
    
    print(f"\nConfigurations with seed counts:")
    for config_key, config_data in sorted(summary['by_config'].items()):
        seeds = config_data['seeds']
        status_counts = config_data['status_counts']
        print(f"\n  {config_key}:")
        print(f"    Seeds: {sorted(seeds)} (total: {len(seeds)})")
        print(f"    Status: {status_counts}")


def main():
    parser = argparse.ArgumentParser(
        description='Merge parsed results from multiple JSON files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Merge results from two servers
  python merge_results.py local_parsed.json serverA_parsed.json serverB_parsed.json -o merged_results.json
  
  # Merge with preference for keeping old results (don't override)
  python merge_results.py old_results.json new_results.json -o merged.json --keep-old
  
  # Add new seeds to existing results
  python merge_results.py existing_results.json new_seed_results.json -o updated_results.json
  
  # Merge all JSON files in a directory
  python merge_results.py results_dir/*.json -o merged_results.json
        """)
    
    parser.add_argument('input_files', nargs='+', type=str,
                       help='Input JSON files to merge (parsed results)')
    parser.add_argument('--output', '-o', type=str, required=True,
                       help='Output JSON file for merged results')
    parser.add_argument('--keep-old', action='store_true',
                       help='Keep older results when duplicates found (default: use newer)')
    parser.add_argument('--summary', '-s', type=str,
                       help='Save summary to JSON file')
    
    args = parser.parse_args()
    
    # Convert input files to Path objects
    input_files = [Path(f) for f in args.input_files]
    output_file = Path(args.output)
    
    print(f"Merging {len(input_files)} files...")
    
    # Merge results
    summary = merge_results(
        input_files, 
        output_file, 
        prefer_newer=not args.keep_old
    )
    
    # Print summary
    print_summary(summary)
    
    print(f"\n{'='*80}")
    print(f"Merged results saved to: {output_file}")
    
    # Save summary if requested
    if args.summary:
        summary_file = Path(args.summary)
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Summary saved to: {summary_file}")


if __name__ == '__main__':
    main()
