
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
    depths = [3, 4, 6]
    widths = [32, 64, 128]
    seed = 0
    
    config = load_config(os.path.join(os.path.dirname(__file__), f'../configs/{system}.yaml'))
    rhs_fn, torch_rhs, dim = get_system(system)
    t_min, t_max = config['interval']
    u0 = np.array(config['u0'])
    t_eval = np.linspace(t_min, t_max, 500)
    t_ref, u_ref = solve_reference(rhs_fn, (t_min, t_max), u0, t_eval)
    
    results = []
    for d in depths:
        for w in widths:
            print(f"\n===== Testing depth={d}, width={w} =====")
            model_cfg = {
                'in_dim': 1, 'out_dim': dim, 'hidden_dim': w, 'depth': d,
                'lr': 1e-3, 'epochs': 1500, 'n_r': 128, 'n_s': 128,
                'alpha': 0.5, 'lambda_r': 1.0, 'lambda_b': 1.0, 'lambda_s': 1.0,
                'log_interval': 500, 'use_lbfgs': True
            }
            model, history, _ = train_sp_pinn(torch_rhs, (t_min, t_max), u0, model_cfg, seed=seed)
            t_test = torch.tensor(t_eval, dtype=torch.float32).unsqueeze(1)
            with torch.no_grad():
                u_pred = model(t_test).cpu().numpy()
                rel_l2 = relative_l2_error(u_pred, u_ref).item()
            
            results.append({
                'depth': d,
                'width': w,
                'Rel-L2': rel_l2
            })

    df = pd.DataFrame(results)
    csv_path = os.path.join(os.path.dirname(__file__), '../results/csv/table_architecture_ablation.csv')
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Done. Saved to {csv_path}")

if __name__ == "__main__":
    main()
