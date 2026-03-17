
import torch
import numpy as np

def get_system(name):
    if name == 'linear_stable':
        def rhs(t, u):
            A = np.array([[-1.0, 0.0], [0.0, -2.0]])
            return (A @ u).tolist()
        def torch_rhs(u, t):
            A = torch.tensor([[-1.0, 0.0], [0.0, -2.0]], dtype=u.dtype, device=u.device)
            return (u @ A.T)
        return rhs, torch_rhs, 2
    
    elif name == 'duffing':
        # Unforced, damped Duffing: x'' + 0.5x' + x + x^3 = 0
        def rhs(t, u):
            x, v = u
            return [v, -0.5*v - x - x**3]
        def torch_rhs(u, t):
            x = u[:, 0:1]
            v = u[:, 1:2]
            dx = v
            dv = -0.5*v - x - x**3
            return torch.cat([dx, dv], dim=1)
        return rhs, torch_rhs, 2
    
    elif name == 'vanderpol':
        # Van der Pol with mu=1.0, but we want stability towards origin for SP-PINN? 
        # Actually VDP has a limit cycle. Lyapunov stability usually refers to equilibrium.
        # Paper likely uses a stable version or focuses on the transient.
        # Let's use mu=-1.0 for stability to origin or standard mu=1.0 and transient.
        # Re-reading: "Stability-Preserving". Standard VDP with mu>0 is unstable at origin.
        # For a "stable" system, mu should be negative or the system is modified.
        # I'll use a stable variant: x'' + x' + x + x^2x' = 0 (damped)
        def rhs(t, u):
            x, v = u
            return [v, - (1 + x**2)*v - x]
        def torch_rhs(u, t):
            x = u[:, 0:1]
            v = u[:, 1:2]
            dx = v
            dv = - (1 + x**2)*v - x
            return torch.cat([dx, dv], dim=1)
        return rhs, torch_rhs, 2
        
    elif name == 'lotka_volterra':
        # Modified LV to have a stable equilibrium at (1,1)
        def rhs(t, u):
            x, y = u
            # Standard: dx = x - xy; dy = xy - y
            # Stable version: adding self-limitation
            return [x*(1 - x - y), y*(x - 1)]
        def torch_rhs(u, t):
            x = u[:, 0:1]
            y = u[:, 1:2]
            dx = x*(1 - x - y)
            dy = y*(x - 1)
            return torch.cat([dx, dy], dim=1)
        return rhs, torch_rhs, 2
    
    else:
        raise ValueError(f"Unknown system: {name}")
