
import os
import sys
import pandas as pd
import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
from train import train_sp_pinn
from systems import get_system
from evaluate import relative_l2_error, violation_rate
from reference import solve_reference
from utils import load_config
from residuals import residual_ode
from lyapunov import lyapunov_quadratic

def main():
    system = 'linear_stable'
    alpha_values = [0.1, 0.25, 0.5, 1, 2]
    seeds = [0, 1, 2]
    
    config = load_config(os.path.join(os.path.dirname(__file__), f'../configs/{system}.yaml'))
    rhs_fn, torch_rhs, dim = get_system(system)
    t_min, t_max = config['interval']
    u0 = np.array(config['u0'])
    t_eval = np.linspace(t_min, t_max, 500)
    t_ref, u_ref = solve_reference(rhs_fn, (t_min, t_max), u0, t_eval)
    
    results = []
    for val in alpha_values:
        print(f"\n===== Ablation alpha = {val} =====")
        val_v_rates = []
        val_rel_l2s = []
        for seed in seeds:
            model_cfg = {
                'in_dim': 1, 'out_dim': dim, 'hidden_dim': 64, 'depth': 4,
                'lr': 1e-3, 'epochs': 1500, 'n_r': 128, 'n_s': 128,
                'alpha': val, 'lambda_r': 1.0, 'lambda_b': 1.0, 'lambda_s': 1.0,
                'log_interval': 500, 'use_lbfgs': True
            }

            model, history, _ = train_sp_pinn(torch_rhs, (t_min, t_max), u0, model_cfg, seed=seed)
            t_test = torch.tensor(t_eval, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                u_pred = model(t_test).cpu().numpy()
            
            u_s, du_s, _ = residual_ode(model, t_test, torch_rhs)
            with torch.no_grad():
                V, grad_V = lyapunov_quadratic(u_s)
                dV_dt = (grad_V * du_s).sum(dim=1, keepdim=True)
                s_theta = dV_dt + val * V
                v_rate = violation_rate(s_theta).item()
                val_v_rates.append(v_rate)
                val_rel_l2s.append(relative_l2_error(u_pred, u_ref).item())
        
        results.append({
            'alpha': val,
            'ViolRate Mean': np.mean(val_v_rates),
            'Rel-L2 Mean': np.mean(val_rel_l2s)
        })

    df = pd.DataFrame(results)
    csv_path = os.path.join(os.path.dirname(__file__), '../results/csv/table6_ablation_alpha.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Done. Saved to {csv_path}")

if __name__ == "__main__":
    main()
