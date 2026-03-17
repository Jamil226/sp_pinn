import torch

def lyapunov_quadratic(u, P=None, u_eq=None):
    if u_eq is None:
        u_eq = torch.zeros_like(u)
    z = u - u_eq
    if P is None:
        V = 0.5 * (z ** 2).sum(dim=1, keepdim=True)
        grad_V = z
    else:
        V = 0.5 * torch.sum((z @ P) * z, dim=1, keepdim=True)
        grad_V = z @ P
    return V, grad_V
