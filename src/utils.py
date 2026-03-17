import torch

def time_derivative(model, t):
    t = t.clone().detach().requires_grad_(True)
    u = model(t)
    grads = []
    for i in range(u.shape[1]):
        du_i = torch.autograd.grad(
            u[:, i].sum(), t, create_graph=True, retain_graph=True
        )[0]
        grads.append(du_i)
    du_dt = torch.cat(grads, dim=1)
    return u, du_dt, t

def load_config(path):
    import yaml
    with open(path, 'r') as f:
        return yaml.safe_load(f)
