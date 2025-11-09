import torch
import torch.nn as nn

from src.curves import *

'''
Implementation of PINNs. 

Source: https://github.com/AdityaLab/pinnsformer/blob/main/model/pinn.py
'''
class PINN(nn.Module):
  def __init__(self, in_dim, hidden_dim, out_dim, num_layer):
    super(PINN, self).__init__()

    layers = []
    for i in range(num_layer-1):
      if i == 0:
        layers.append(nn.Linear(in_features=in_dim, out_features=hidden_dim))
        layers.append(nn.Tanh())
      else:
        layers.append(nn.Linear(in_features=hidden_dim, out_features=hidden_dim))
        layers.append(nn.Tanh())

    layers.append(nn.Linear(in_features=hidden_dim, out_features=out_dim))

    self.linear = nn.Sequential(*layers)

  def forward(self, x, t):
    src = torch.cat((x,t), dim=-1)
    return self.linear(src)

'''
原ResnetCurve
因MLP仅有Linear层带有需要训练的参数，这里仅对linear层进行替换，激活函数层不做处理
'''
class PINNCurve(nn.Module):
  def __init__(self, in_dim, hidden_dim, out_dim, num_layer, fix_points):
    super(PINNCurve, self).__init__()

    layers = []
    for i in range(num_layer - 1):
      if i == 0:
        layers.append(Linear(in_dim, hidden_dim, fix_points=fix_points))
        layers.append(nn.Tanh())
      else:
        layers.append(Linear(hidden_dim, hidden_dim, fix_points=fix_points))
        layers.append(nn.Tanh())

    layers.append(Linear(hidden_dim, out_dim, fix_points=fix_points))
    self.linear = nn.Sequential(*layers)

  def forward(self, x, t):
    src = torch.cat((x, t), dim=-1)
    return self.linear(src)