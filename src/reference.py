import numpy as np
from scipy.integrate import solve_ivp

def solve_reference(rhs_fn, t_span, u0, t_eval):
    sol = solve_ivp(rhs_fn, t_span, u0, t_eval=t_eval, method='RK45')
    return sol.t, sol.y.T
