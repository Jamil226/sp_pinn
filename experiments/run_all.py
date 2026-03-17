
import torch
import numpy as np
import os
import sys
import time
import pandas as pd
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
from train import train_sp_pinn
from reference import solve_reference
from evaluate import relative_l2_error, violation_rate, mean_positive_residual
from plotting import (plot_trajectory, plot_loss_curves, plot_phase_portrait, 
                      plot_violrate, plot_absolute_error, plot_lyapunov_function, 
                      plot_stability_residual)
from utils import load_config
from systems import get_system
from lyapunov import lyapunov_quadratic
from residuals import residual_ode

def run_experiment(system_name, method='SP_PINN', seeds=[0]):
    config_path = os.path.join(os.path.dirname(__file__), f'../configs/{system_name}.yaml')
    config = load_config(config_path)
    
    rhs_fn, torch_rhs, dim = get_system(system_name)
    
    t_min, t_max = config['interval']
    u0 = np.array(config['u0'])
    t_eval = np.linspace(t_min, t_max, 500)
    
    # Reference solution
    t_ref, u_ref = solve_reference(rhs_fn, (t_min, t_max), u0, t_eval)
    
    # Common model config
    model_cfg = {
        'in_dim': 1,
        'out_dim': dim,
        'hidden_dim': 64,
        'depth': 4,
        'lr': 1e-3,


        'epochs': 2000,
        'n_r': 128,
        'n_s': 128,
        'alpha': 0.5,
        'lambda_r': 1.0,
        'lambda_b': 1.0,
        'lambda_s': 1.0 if method == 'SP_PINN' else 0.0,
        'log_interval': 500,
        'use_lbfgs': True
    }
    
    results = []
    
    for seed in seeds:
        print(f"\n--- Running {system_name} | {method} | Seed {seed} ---")
        model, history, total_time = train_sp_pinn(
            torch_rhs, (t_min, t_max), u0, model_cfg, 
            device='cpu', system_name=system_name, seed=seed
        )
        

        # Evaluate
        t_test = torch.tensor(t_eval, dtype=torch.float32).unsqueeze(1)
        # Compute trajectory without grads for speed
        with torch.no_grad():
            u_pred = model(t_test).cpu().numpy()
        
        # Compute stability metrics on t_eval (requires grads)
        u_s, du_s, _ = residual_ode(model, t_test, torch_rhs)
        with torch.no_grad():
            V, grad_V = lyapunov_quadratic(u_s)
            dV_dt = (grad_V * du_s).sum(dim=1, keepdim=True)
            s_theta = dV_dt + model_cfg['alpha'] * V
            
            v_rate = violation_rate(s_theta).item()
            mpr = mean_positive_residual(s_theta).item()
            rel_l2 = relative_l2_error(u_pred, u_ref).item()
        
        res = {
            'seed': seed,
            'rel_l2': rel_l2,
            'viol_rate': v_rate,
            'mean_pos_res': mpr,
            'total_time': total_time,
            'epoch_time': np.mean(history['epoch_time']),
            'history': history,
            'u_pred': u_pred,
            'u_ref': u_ref,
            't_eval': t_eval,
            'V': V.cpu().numpy(),
            's_theta': s_theta.cpu().numpy()
        }
        results.append(res)
        
        # Plotting (only for the first seed to save time/space)
        if seed == seeds[0]:
            fig_dir = os.path.join(os.path.dirname(__file__), f'../results/figures/{system_name}_{method}')
            os.makedirs(fig_dir, exist_ok=True)
            
            plot_loss_curves(history, f"{fig_dir}/loss_curves.png")
            plot_violrate(history, f"{fig_dir}/violrate.png")
            plot_trajectory(t_eval, u_pred, u_true=u_ref, title=f'{system_name} {method}', save_path=f"{fig_dir}/trajectory.png")
            plot_phase_portrait(u_pred, u_true=u_ref, title=f'{system_name} {method}', save_path=f"{fig_dir}/phase_portrait.png")
            plot_absolute_error(t_eval, u_pred, u_ref, f"{fig_dir}/absolute_error.png")
            plot_lyapunov_function(t_eval, res['V'], f"{fig_dir}/lyapunov.png")
            plot_stability_residual(t_eval, res['s_theta'], f"{fig_dir}/stability_residual.png")

    return results, model_cfg

def main():
    systems = ['linear_stable', 'duffing', 'vanderpol', 'lotka_volterra']
    methods = ['PINN', 'SP_PINN']
    seeds = [0, 1, 2, 3, 4]
    
    all_summary = []
    
    for sys_name in systems:
        for method in methods:
            results, cfg = run_experiment(sys_name, method, seeds)
            
            rel_l2s = [r['rel_l2'] for r in results]
            v_rates = [r['viol_rate'] for r in results]
            mprs = [r['mean_pos_res'] for r in results]
            times = [r['total_time'] for r in results]
            
            all_summary.append({
                'System': sys_name,
                'Method': method,
                'Rel-L2 Mean': np.mean(rel_l2s),
                'Rel-L2 Std': np.std(rel_l2s),
                'ViolRate Mean': np.mean(v_rates),
                'ViolRate Std': np.std(v_rates),
                'MPR Mean': np.mean(mprs),
                'MPR Std': np.std(mprs),
                'Time Mean': np.mean(times),
                'Epoch Time Mean': np.mean([r['epoch_time'] for r in results]),
                'Config': cfg
            })

    summary_df = pd.DataFrame(all_summary)
    os.makedirs('../results/csv', exist_ok=True)
    summary_df.to_csv('../results/csv/all_summary.csv', index=False)
    
    # Generate Tables
    # Table 1: Systems
    table1 = pd.DataFrame([
        {'System': 'Linear Stable', 'Equat.': 'du/dt = Au', 'Interval': '[0, 10]', 'IC': '[1.0, 0.0]', 'Dim': 2, 'Stiff': 'No'},
        {'System': 'Duffing', 'Equat.': 'x\'\' + 0.5x\' + x + x^3 = 0', 'Interval': '[0, 20]', 'IC': '[1.0, 0.0]', 'Dim': 2, 'Stiff': 'No'},
        {'System': 'Van der Pol', 'Equat.': 'x\'\' + (1+x^2)x\' + x = 0', 'Interval': '[0, 20]', 'IC': '[2.0, 0.0]', 'Dim': 2, 'Stiff': 'Yes'},
        {'System': 'Lotka-Volterra', 'Equat.': 'x\'=x(1-x-y), y\'=y(x-1)', 'Interval': '[0, 20]', 'IC': '[1.5, 1.0]', 'Dim': 2, 'Stiff': 'No'}
    ])
    table1.to_csv('../results/csv/table1_systems.csv', index=False)
    
    # Table 2: Hyperparams
    hparams = all_summary[-1]['Config']
    table2 = pd.DataFrame([{
        'Layers': hparams['depth'], 'Width': hparams['hidden_dim'], 'LR': hparams['lr'],
        'Epochs': hparams['epochs'], 'Alpha': hparams['alpha'], 'Lambda_s': hparams['lambda_s']
    }])
    table2.to_csv('../results/csv/table2_hyperparams.csv', index=False)
    
    # Table 3: Main Results
    table3 = summary_df[['System', 'Method', 'Rel-L2 Mean', 'ViolRate Mean', 'MPR Mean']]
    table3.to_csv('../results/csv/table3_main_results.csv', index=False)
    
    # Table 4: Robustness
    table4 = summary_df[summary_df['Method'] == 'SP_PINN'][['System', 'Rel-L2 Mean', 'Rel-L2 Std', 'ViolRate Mean', 'ViolRate Std']]
    table4.to_csv('../results/csv/table4_robustness.csv', index=False)
    
    # Table 7: Runtime
    table7 = summary_df[['System', 'Method', 'Epoch Time Mean', 'Time Mean']]
    table7.to_csv('../results/csv/table7_runtime.csv', index=False)
    
    print("\nExperiments complete. Results saved to results/csv/ and results/figures/")

if __name__ == "__main__":
    main()
