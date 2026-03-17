
import torch
from lyapunov import lyapunov_quadratic
from residuals import residual_ode

def sp_pinn_loss(model, t_r, t_s, t0, u0, rhs_fn, alpha, lambda_r, lambda_b, lambda_s):
    u_r, du_r, r = residual_ode(model, t_r, rhs_fn)
    loss_r = (r.pow(2).sum(dim=1)).mean()

    u0_pred = model(t0)
    loss_b = ((u0_pred - u0) ** 2).mean()

    u_s, du_s, _ = residual_ode(model, t_s, rhs_fn)
    V, grad_V = lyapunov_quadratic(u_s)
    dV_dt = (grad_V * du_s).sum(dim=1, keepdim=True)
    s_theta = dV_dt + alpha * V
    loss_s = torch.relu(s_theta).pow(2).mean()

    total = lambda_r * loss_r + lambda_b * loss_b + lambda_s * loss_s
    metrics = {
        "loss_r": loss_r,
        "loss_b": loss_b,
        "loss_s": loss_s,
        "viol_rate": (s_theta > 0).float().mean(),
        "mean_pos_s": torch.relu(s_theta).mean(),
    }
    return total, metrics
