
from utils import time_derivative

def residual_ode(model, t, rhs_fn):
    u, du_dt, t_req = time_derivative(model, t)
    f_val = rhs_fn(u, t_req)
    r = du_dt - f_val
    return u, du_dt, r
