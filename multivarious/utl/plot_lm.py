"""
Utility for plotting results of a Levenberg-Marquardt curve-fitting process
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List


def plot_lm(t: np.ndarray,
             y_data: np.ndarray,
             y_fit: np.ndarray,
             sigma_y: np.ndarray,
             chi_sq: float, 
             aic: float, 
             bic: float, 
             cvg_history: np.ndarray,
             title_prefix: str = "LM_fit") -> None:
    """
    Plot convergence history and fit results for Levenberg-Marquardt.
    
    Creates three figures:
    1. Convergence history (coefficients and chi-squared vs iterations)
    2. Data, fit, and confidence intervals
    3. Histogram of residuals
    
    Parameters
    ----------
    t : ndarray
        Independent variable
    y_data : ndarray
        Measured data
    y_fit : ndarray
        Fitted model
    sigma_y : ndarray
        Standard errors of fit
    chi_sq : float
        Reduced chi-squared least-squares criterion
    aic : float
        Akaike Information Criterion
    bic : float
        Bayes Information Criterion
    cvg_history : ndarray
        Convergence history from LM algorithm
    title_prefix : str
        Prefix for plot titles and filenames
    """

    #plt.rcParams['text.usetex'] = True # Set to True if LaTeX is installed
    
    pdf_plots = True  # Set to True to save PDF files
    plt.ion()         # plot interactive mode: on

    max_iter, n_cols = cvg_history.shape
    n_coeffs = n_cols - 3

    fig = plt.figure(figsize=(10, 8))
    fig.clf()

    # ========================================================================
    # subplot 1: Data, fit, and confidence intervals
    # ========================================================================
    ax1 = plt.subplot(2, 2, 1)

    if t.ndim == 1: 
    
        # Confidence interval patches
        color_95 = [0.95, 0.95, 0.1]
        color_99 = [0.2, 0.95, 0.2]
    
        # 95% confidence interval
        y_upper_95 = y_fit + 1.96 * sigma_y
        y_lower_95 = y_fit - 1.96 * sigma_y
    
        # 99% confidence interval
        y_upper_99 = y_fit + 2.58 * sigma_y
        y_lower_99 = y_fit - 2.58 * sigma_y
    
        # Plot confidence intervals as filled regions
        ax1.fill_between(t, y_lower_99, y_upper_99, 
                        color=color_99, alpha=0.6, label='99% C.I.')
        ax1.fill_between(t, y_lower_95, y_upper_95, 
                        color=color_95, alpha=0.8, label='95% C.I.')
    
        # Plot data and fit
        ax1.plot(t, y_data, 'ob', markersize=4, label='$y_{\sf data}$')
        ax1.plot(t, y_fit, '-k', linewidth=2, label='$y_{\sf fit}$')
        
        ax1.set_xlabel('$t$', fontsize=10)
        ax1.set_ylabel('$y(t)$', fontsize=10)
#       ax1.set_title(f'{title_prefix}: Data and Fit with Confidence Intervals', fontsize=10, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
       
#   plt.tight_layout()

    # ========================================================================
    # subplot 2: Predicted vs Observed
    # ========================================================================
    ax2 = plt.subplot(2, 2, 2)

    # Scatter plot of fit vs data
    ax2.plot(np.array([ np.min(y_data), np.max(y_data) ]), np.array([ np.min(y_fit), np.max(y_fit) ]), '-k', linewidth=0.5 )
    ax2.plot(y_data, y_fit, 'ob', markersize=4)
    
    ax2.set_xlabel('observed $y_{\sf data}$', fontsize=10)
    ax2.set_ylabel('predicted $y_{\sf fit}$', fontsize=10)

#   ax2.set_title(f'{title_prefix}: Predicted vs. Observed', fontsize=10, fontweight='bold')
    
    ax2.grid(True, alpha=0.3, axis='y')

    # Add fit criteria : Chi-squared and AIC and BIC 
    ax2.text(1.20, 0.95, f'$\\chi^2_\\nu$={chi_sq:5.3f}   AIC={aic:5.3f}   BIC={bic:5.3f}',
            transform=ax1.transAxes,
            verticalalignment='top', horizontalalignment='left', fontsize=10)

#   plt.tight_layout()

    # ========================================================================
    # subplot 3: Convergence history
    # ========================================================================
    ax3 = plt.subplot(2, 2, 3)
    
    # Plot coefficient evolution
    for i in range(n_coeffs):
        ax3.plot(cvg_history[:, 0], cvg_history[:, i+1], '-o', linewidth=2, markersize=4, label=f'$a_{i+1}$')
        # Label final values
        ax3.text(cvg_history[-1, 0] * 1.02, cvg_history[-1, i+1], f'{i+1}', fontsize=10)
    
    ax3.set_ylabel('Coefficient Values', fontsize=10)
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3)
#   ax3.set_title(f'{title_prefix}: Convergence History', fontsize=10, fontweight='bold')
    
    # Plot chi-squared and lambda
    ax3.semilogy(cvg_history[:, 0], cvg_history[:, n_coeffs+1], '-o', linewidth=2, markersize=4, label='$\\chi^2_\\nu$')
    ax3.semilogy(cvg_history[:, 0], cvg_history[:, n_coeffs+2], '-s', linewidth=2, markersize=4, label='$\\lambda$')
    
    # Label start and end points
    ax3.text(cvg_history[0, 0],  cvg_history[0, n_coeffs+1],  '$\\chi^2_\\nu$', fontsize=10, ha='right')
    ax3.text(cvg_history[0, 0],  cvg_history[0, n_coeffs+2],  '$\\lambda$',     fontsize=10, ha='right')
    ax3.text(cvg_history[-1, 0], cvg_history[-1, n_coeffs+1], '$\\chi^2_\\nu$', fontsize=10)
    ax3.text(cvg_history[-1, 0], cvg_history[-1, n_coeffs+2], '$\\lambda$',     fontsize=10)
    
    ax3.set_xlabel('function evaluations', fontsize=10)
    ax3.set_ylabel('coefficients $a$, $\\chi^2_\\nu$ and $\\lambda$', fontsize=10)
    ax3.legend(loc='best', fontsize=10)
    ax3.grid(True, alpha=0.3)
    
#   plt.tight_layout()
    
       
    # ========================================================================
    # subplot 4: Histogram of residuals
    # ========================================================================
    ax4 = plt.subplot(2, 2, 4)
    
    residuals = y_data - y_fit
    ax4.hist(residuals, bins=20, color='blue', alpha=0.7, edgecolor='black')
    
    ax4.set_xlabel('residuals, $y_{\sf data} - y_{\sf fit}$', fontsize=10)
    ax4.set_ylabel('count', fontsize=10)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add statistics to plot
    mean_res = np.mean(residuals)
    sdvn_res = np.std(residuals)
#   ax4.axvline(mean_res, color='r', linestyle='--', linewidth=2, label=f'Mean = {mean_res:.3f}')
#   ax4.axvline(mean_res + sdvn_res, color='orange', linestyle=':', linewidth=2)
#   ax4.axvline(mean_res - sdvn_res, color='orange', linestyle=':', linewidth=2, label=f'Std Dev = {sdvn_res:.3f}')
#   ax4.legend(loc='best', fontsize=10)
    
#   plt.tight_layout()

#   ax4.set_title(f'{title_prefix}: Histogram of Residuals', fontsize=10, fontweight='bold')
#   fig.suptitle(f'{title_prefix}') 

    # Display plots
    plt.draw()
    plt.pause(0.10)

    input("Press Enter to close all figures...")
    plt.close('all')

