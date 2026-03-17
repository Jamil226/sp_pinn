
import torch
import numpy as np


def relative_l2_error(u_pred, u_true):
    if isinstance(u_pred, np.ndarray):
        u_pred = torch.tensor(u_pred)
    if isinstance(u_true, np.ndarray):
        u_true = torch.tensor(u_true)
    return torch.norm(u_pred - u_true) / torch.norm(u_true)

def mae(u_pred, u_true):
    return torch.mean(torch.abs(u_pred - u_true))

def max_abs_error(u_pred, u_true):
    return torch.max(torch.abs(u_pred - u_true))

def mean_positive_residual(s_theta):
    return torch.mean(torch.relu(s_theta))

def violation_rate(s_theta):
    return (s_theta > 0).float().mean()
