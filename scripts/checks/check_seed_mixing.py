import json

with open('merged_results.json', 'r') as f:
    results = json.load(f)

# Check the problematic cell: Beta=7, Colloc=100
configs_to_check = [
    (7.0, 100),
    (8.0, 150),
]

for beta, num_res in configs_to_check:
    print(f"\n{'='*60}")
    print(f"Config: Beta={beta}, Colloc={num_res}")
    print('='*60)
    
    # Find all experiments for this config
    matching = [r for r in results if r.get('beta') == beta and r.get('num_res') == num_res 
                and r.get('optimizer') == 'adam_lbfgs_nncg']
    
    print(f"Total experiments: {len(matching)}")
    
    for exp in matching:
        seed = exp.get('seed')
        status = exp.get('status')
        lbfgs_test = exp.get('metrics', {}).get('lbfgs_end', {}).get('test_l2re')
        final_test = exp.get('metrics', {}).get('final', {}).get('test_l2re')
        fallback = exp.get('metrics', {}).get('final', {}).get('fallback')
        
        print(f"\n  Seed {seed}: status={status}, fallback={fallback}")
        print(f"    LBFGS test_l2re: {lbfgs_test}")
        print(f"    Final test_l2re: {final_test}")
        if lbfgs_test and final_test:
            improvement = ((lbfgs_test - final_test) / lbfgs_test) * 100
            print(f"    Improvement: {improvement:.2f}%")
