
import torch
import torch.optim as optim
from models import MLP
from losses import sp_pinn_loss
from reference import solve_reference
from evaluate import relative_l2_error


import torch
import torch.optim as optim
import time
import os
import numpy as np
from models import MLP
from losses import sp_pinn_loss
from evaluate import relative_l2_error

def train_sp_pinn(rhs_fn, t_span, u0, config, device='cpu', system_name='system', seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    t_min, t_max = t_span
    model = MLP(config['in_dim'], config['out_dim'], config['hidden_dim'], config['depth']).to(device)
    
    # Optimizer and Scheduler
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=config.get('lr_step', 1000), gamma=config.get('lr_gamma', 0.5))
    
    t0 = torch.tensor([[t_min]], dtype=torch.float32, device=device)
    u0_torch = torch.tensor(u0, dtype=torch.float32, device=device).unsqueeze(0)
    
    best_loss = float('inf')
    best_model_state = None
    
    history = {
        'loss': [], 'loss_r': [], 'loss_b': [], 'loss_s': [], 'viol_rate': [], 'epoch_time': []
    }
    
    start_time = time.time()
    
    # Adam Phase
    for epoch in range(config['epochs']):
        epoch_start = time.time()
        
        t_r = torch.rand(config['n_r'], 1, device=device) * (t_max - t_min) + t_min
        t_s = torch.rand(config['n_s'], 1, device=device) * (t_max - t_min) + t_min
        
        def closure():
            optimizer.zero_grad()
            loss, metrics = sp_pinn_loss(
                model, t_r, t_s, t0, u0_torch, rhs_fn,
                config['alpha'], config['lambda_r'], config['lambda_b'], config['lambda_s']
            )
            loss.backward()
            return loss, metrics

        loss, metrics = closure()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        epoch_end = time.time()
        epoch_time = epoch_end - epoch_start
        
        # Save history
        history['loss'].append(loss.item())
        history['loss_r'].append(metrics['loss_r'].item())
        history['loss_b'].append(metrics['loss_b'].item())
        history['loss_s'].append(metrics['loss_s'].item())
        history['viol_rate'].append(metrics['viol_rate'].item())
        history['epoch_time'].append(epoch_time)
        
        # Checkpoint best model
        current_val_loss = metrics['loss_r'].item() + metrics['loss_b'].item()
        if current_val_loss < best_loss:
            best_loss = current_val_loss
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch+1) % config.get('log_interval', 100) == 0:
            print(f"[{system_name} Seed {seed}] Epoch {epoch+1}: loss={loss.item():.4e} "
                  f"Lr={metrics['loss_r']:.2e} Lb={metrics['loss_b']:.2e} "
                  f"Ls={metrics['loss_s']:.2e} ViolRate={metrics['viol_rate']:.2e}")

    # L-BFGS Refinement (Optional)
    if config.get('use_lbfgs', False):
        print(f"Starting L-BFGS refinement for {system_name}...")
        lbfgs = optim.LBFGS(model.parameters(), lr=1, max_iter=config.get('lbfgs_iters', 500), 
                            history_size=50, tolerance_grad=1e-7, tolerance_change=1.0 * np.finfo(float).eps,
                            line_search_fn="strong_wolfe")
        
        def lbfgs_closure():
            lbfgs.zero_grad()
            tr_l = torch.linspace(t_min, t_max, config['n_r']).view(-1, 1).to(device)
            ts_l = torch.linspace(t_min, t_max, config['n_s']).view(-1, 1).to(device)
            loss, _ = sp_pinn_loss(
                model, tr_l, ts_l, t0, u0_torch, rhs_fn,
                config['alpha'], config['lambda_r'], config['lambda_b'], config['lambda_s']
            )
            loss.backward()
            return loss

        lbfgs.step(lbfgs_closure)

    total_time = time.time() - start_time
    model.load_state_dict(best_model_state)
    
    return model, history, total_time
