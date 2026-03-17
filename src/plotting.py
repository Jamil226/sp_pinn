
import matplotlib.pyplot as plt
import numpy as np


import matplotlib.pyplot as plt
import numpy as np
import os

def plot_loss_curves(history, save_path):
    epochs = np.arange(1, len(history['loss']) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['loss'], label='Total Loss')
    plt.plot(epochs, history['loss_r'], label='Residual Loss ($L_r$)')
    plt.plot(epochs, history['loss_b'], label='IC Loss ($L_b$)')
    plt.plot(epochs, history['loss_s'], label='Stability Loss ($L_s$)')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_violrate(history, save_path):
    epochs = np.arange(1, len(history['viol_rate']) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['viol_rate'], color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Violation Rate')
    plt.title('Stability Violation Rate')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_trajectory(t, u_pred, u_true=None, title=None, save_path=None):
    plt.figure(figsize=(8, 5))
    for i in range(u_pred.shape[1]):
        plt.plot(t, u_pred[:, i], label=f'Pred $u_{i+1}$', alpha=0.8)
        if u_true is not None:
            plt.plot(t, u_true[:, i], '--', label=f'True $u_{i+1}$', alpha=0.6)
    plt.xlabel('Time')
    plt.ylabel('State')
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()

def plot_phase_portrait(u_pred, u_true=None, title=None, save_path=None):
    plt.figure(figsize=(6, 6))
    plt.plot(u_pred[:, 0], u_pred[:, 1], label='Predicted', color='blue', lw=2)
    if u_true is not None:
        plt.plot(u_true[:, 0], u_true[:, 1], '--', label='Reference', color='red', alpha=0.7)
    plt.xlabel('$u_1$')
    plt.ylabel('$u_2$')
    if title:
        plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()

def plot_absolute_error(t, u_pred, u_true, save_path):
    error = np.abs(u_pred - u_true)
    plt.figure(figsize=(8, 5))
    for i in range(error.shape[1]):
        plt.plot(t, error[:, i], label=f'Error $u_{i+1}$')
    plt.xlabel('Time')
    plt.ylabel('Absolute Error')
    plt.title('Prediction Absolute Error')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_lyapunov_function(t, V, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(t, V, color='green')
    plt.xlabel('Time')
    plt.ylabel('$V(u)$')
    plt.title('Lyapunov Function over Time')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_stability_residual(t, s_theta, save_path):
    plt.figure(figsize=(8, 5))
    plt.plot(t, s_theta, color='orange')
    plt.axhline(0, color='black', linestyle='--', alpha=0.5)
    plt.xlabel('Time')
    plt.ylabel('$s_\\theta = \\dot{V} + \\alpha V$')
    plt.title('Stability Residual over Time')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
