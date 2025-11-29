import torch
import torch.nn as nn
import os
import logging

class PINN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layer):
        super().__init__()
        layers = []
        for i in range(num_layer - 1):
            if i == 0:
                layers.append(nn.Linear(in_features=in_dim, out_features=hidden_dim))
                layers.append(nn.Tanh())
            else:
                layers.append(nn.Linear(in_features=hidden_dim, out_features=hidden_dim))
                layers.append(nn.Tanh())
        layers.append(nn.Linear(in_features=hidden_dim, out_features=out_dim))
        self.linear = nn.Sequential(*layers)

    def forward(self, x, t=None):  # Adapted to handle x as (x,t) cat or single input
        if t is not None:
            src = torch.cat((x, t), dim=-1)
        else:
            src = x
        return self.linear(src)

def check_model_for_nan(model_path):
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4)
    try:
        state = torch.load(model_path, map_location='cpu')
        has_nan_weights = any(torch.isnan(v).any() for v in state.values() if torch.is_tensor(v))
        
        # Load with strict=False to handle mismatches
        missing_keys, unexpected_keys = model.load_state_dict(state, strict=False)
        if missing_keys or unexpected_keys:
            logging.warning(f"Mismatch in {os.path.basename(model_path)}: Missing {len(missing_keys)}, Unexpected {len(unexpected_keys)}")
        
        # Test forward pass
        dummy_input = torch.rand(10, 2)
        output = model(dummy_input)
        has_nan_output = torch.isnan(output).any()
        return f"Model {os.path.basename(model_path)}: NaN in weights={has_nan_weights}, NaN in output={has_nan_output}"
    except Exception as e:
        return f"Error for {os.path.basename(model_path)}: {str(e)}"

# Setup logging
logging.basicConfig(filename='nan_diagnosis_log.txt', level=logging.INFO, format='%(message)s')

model_folder = '/scratch/kenzhong/nncg_runs/models'
model_paths = [os.path.join(model_folder, f) for f in os.listdir(model_folder) if f.endswith('.pt') and 'convection' in f]

print(f"Found {len(model_paths)} model files")
for path in model_paths:
    result = check_model_for_nan(path)
    print(result)
    logging.info(result)

print("Results saved to nan_diagnosis_log.txt")