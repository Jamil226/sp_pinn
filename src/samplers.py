import torch
import numpy as np

def sample_time_uniform(t_min, t_max, n):
    return torch.linspace(t_min, t_max, n).unsqueeze(1)

def sample_time_random(t_min, t_max, n):
    return torch.from_numpy(np.random.uniform(t_min, t_max, n)).float().unsqueeze(1)
