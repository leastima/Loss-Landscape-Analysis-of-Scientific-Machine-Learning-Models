import json

with open('merged_results.json', 'r') as f:
    results = json.load(f)

# Check one experiment in detail
exp = [r for r in results if r.get('beta') == 7.0 and r.get('num_res') == 100 
       and r.get('optimizer') == 'adam_lbfgs_nncg' and r.get('seed') == 234][0]

print("Full metrics structure for Beta=7, Colloc=100, Seed=234:")
print(json.dumps(exp.get('metrics'), indent=2))
