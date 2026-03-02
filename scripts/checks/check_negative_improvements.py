import json
import numpy as np

with open('data/data/xiaokun/viz_lbfgs_test_error.json', 'r') as f:
    lbfgs_data = json.load(f)

with open('data/data/xiaokun/viz_nncg_test_error.json', 'r') as f:
    nncg_data = json.load(f)

x_axis = lbfgs_data['x_axis']
y_axis = lbfgs_data['y_axis']
lbfgs_matrix = np.array(lbfgs_data['data_matrix'])
nncg_matrix = np.array(nncg_data['data_matrix'])

# Calculate improvement
improvement = ((lbfgs_matrix - nncg_matrix) / lbfgs_matrix) * 100

print('Test Error - Cells where NNCG is worse than LBFGS (negative improvement):')
count = 0
for i in range(improvement.shape[0]):
    for j in range(improvement.shape[1]):
        if np.isfinite(improvement[i, j]) and improvement[i, j] < 0:
            count += 1
            if count <= 10:
                print(f'  Beta={x_axis[j]}, Colloc={y_axis[i]}: improvement={improvement[i, j]:.2f}%')
                print(f'    LBFGS={lbfgs_matrix[i, j]:.6f}, NNCG={nncg_matrix[i, j]:.6f}')
                print(f'    Ratio: {nncg_matrix[i, j]/lbfgs_matrix[i, j]:.3f}x')

print(f'\nTotal: {count} cells with negative improvement')
