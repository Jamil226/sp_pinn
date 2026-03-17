
import os
import sys
import pandas as pd
import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
from train import train_sp_pinn
from systems import get_system
from evaluate import relative_l2_error
from reference import solve_reference
from utils import load_config

def main():
    system = 'linear_stable'
    lambda_s_values = [0, 0.01, 0.1, 1, 10]
    seeds = [0, 1, 2] # Use fewer seeds for ablation to save time
    
    config = load_config(os.path.join(os.path.dirname(__file__), f'../configs/{system}.yaml'))
    rhs_fn, torch_rhs, dim = get_system(system)
    t_min, t_max = config['interval']
    u0 = np.array(config['u0'])
    t_eval = np.linspace(t_min, t_max, 500)
    t_ref, u_ref = solve_reference(rhs_fn, (t_min, t_max), u0, t_eval)
    
    results = []
    for val in lambda_s_values:
        print(f"\n===== Ablation lambda_s = {val} =====")
        val_rel_l2s = []
        for seed in seeds:
            model_cfg = {
                'in_dim': 1, 'out_dim': dim, 'hidden_dim': 64, 'depth': 4,
                'lr': 1e-3, 'epochs': 1500, 'n_r': 128, 'n_s': 128,
                'alpha': 0.5, 'lambda_r': 1.0, 'lambda_b': 1.0, 'lambda_s': val,
                'log_interval': 500, 'use_lbfgs': True
            }
            model, history, _ = train_sp_pinn(torch_rhs, (t_min, t_max), u0, model_cfg, seed=seed)
            t_test = torch.tensor(t_eval, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                u_pred = model(t_test).cpu().numpy()
                rel_l2 = relative_l2_error(u_pred, u_ref).item()
                val_rel_l2s.append(rel_l2)
        
        results.append({
            'lambda_s': val,
            'Rel-L2 Mean': np.mean(val_rel_l2s),
            'Rel-L2 Std': np.std(val_rel_l2s)
        })

    df = pd.DataFrame(results)
    csv_path = os.path.join(os.path.dirname(__file__), '../results/csv/table5_ablation_lambda_s.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Done. Saved to {csv_path}")

if __name__ == "__main__":
    main()
