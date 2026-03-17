
# Baseline variants for PINN/SP-PINN
from losses import sp_pinn_loss
from residuals import residual_ode
import torch

def pinn_loss(model, t_r, t0, u0, rhs_fn, lambda_r, lambda_b):
    u_r, du_r, r = residual_ode(model, t_r, rhs_fn)
    loss_r = (r.pow(2).sum(dim=1)).mean()
    u0_pred = model(t0)
    loss_b = ((u0_pred - u0) ** 2).mean()
    total = lambda_r * loss_r + lambda_b * loss_b
    return total, {'loss_r': loss_r, 'loss_b': loss_b}

# Add more baselines as needed (e.g., gradient clipping, weighted loss, etc.)
