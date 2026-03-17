# SP-PINN Python Implementation

This repository implements the paper **Physics-Informed Neural Networks with Stability-Preserving Loss Functions** (SP-PINN) in Python, following the guidelines in the main project README.

## Structure
- `src/`: Core code (models, losses, Lyapunov, training, evaluation, plotting, etc.)
- `configs/`: YAML configs for each system
- `experiments/`: Scripts for main experiments and ablations
- `results/`: Output CSVs, figures, and tables

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run experiments:
   ```bash
   python experiments/run_all.py
   ```

## Systems Implemented
- Stable linear system
- Duffing oscillator
- Van der Pol oscillator
- Lotka–Volterra system

## Baselines
- PINN
- SP-PINN
- Ablations on $\lambda_s$, $\alpha$, depth/width

## Results
Results (tables, figures) are saved in `results/`.


## Explanation of Tables

**Table 1. System definitions**
   - Describes each dynamical system used in experiments: governing equation, time interval, initial condition, dimension, and whether the system is stiff or non-stiff.

**Table 2. Training hyperparameters**
   - Lists the neural network and training settings for each experiment: model type, number of hidden layers, width, activation function, epochs, learning rate, and loss weights ($\lambda_r$, $\lambda_b$, $\lambda_s$, $\alpha$).

**Table 3. Main quantitative results**
   - Summarizes the final performance of each method/system: total loss, residual loss ($\mathcal{L}_r$), initial/boundary loss ($\mathcal{L}_b$), stability loss ($\mathcal{L}_s$), violation rate, mean positive stability residual, and relative $L_2$ trajectory error.

**Table 4. Robustness across random seeds**
   - Shows the mean and standard deviation of key metrics (relative $L_2$ error, violation rate) across multiple random seeds to assess result stability.

**Table 5. Ablation on $\lambda_s$**
   - Reports how varying the stability loss weight ($\lambda_s$) affects accuracy and stability metrics.

**Table 6. Ablation on $\alpha$**
   - Reports how varying the Lyapunov scaling parameter ($\alpha$) affects accuracy, stability, and convergence.

**Table 7. Runtime / computational overhead**
   - Reports training time, per-epoch time, and peak memory usage for each method/system.


## Explanation of Graphs

**linear_stable_traj.png**
   - Plots the predicted trajectory (e.g., $u_1$ vs. time) against the reference solution for the linear stable system.

**linear_stable_loss_curves.png**
   - Shows the evolution of total loss, residual loss, initial condition loss, and stability loss over training epochs (log scale).

**linear_stable_violrate.png**
   - Plots the stability violation rate (fraction of samples where the Lyapunov condition is violated) over epochs.

**linear_stable_phase.png**
   - Phase portrait: plots $u_1$ vs. $u_2$ for both the predicted and reference trajectories, visualizing the system's state evolution.

> Additional graphs and tables can be generated for other systems and ablation studies by extending the experiment scripts.

## Notes
- Extend `src/` and `experiments/` for more baselines and systems as needed.
- For full details, see the main project README.
