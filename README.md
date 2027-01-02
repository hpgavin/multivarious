<p align="center">
  <img src="assets/multivarious-logos.gif" alt="multivarious logos" width="320">
</p>

**What tools are needed to address your question?**   
A robust framework assembled from integrated and interoperable tools can enable clean and systematic workflows to effectively solve complex problems.

**Multivarious** is a curated collection of interpretable implementations of mathematical methods for multivariate computing with integrated data visualization. Modules cover optimization, data modeling, random variables, signal processing, linear systems, and differential equations.

These algorithms and codes have evolved over decades to support research and teaching of engineering analysis and design. The code is written to be read.

This repository is continuously improving and expanding. Please note that updates to this README may lead or lag behind the revision or addition of code.

Stay tuned and keep pulling!!! 

## [dsp](https://github.com/hpgavin/multivarious/tree/main/multivarious/dsp) . digitial signal processing

To generate and transform multivariate discrete time sequences 

| module              | description                                                                             |
| ------------------- | --------------------------------------------------------------------------------------- |
| **accel2displ**     | acceleration, velocity and displacement without much bias or drift from acceleration    |
| **autocorr**        | autocorrelation of a time series                                                        |
| **butter_synth_ss** | state space butterworth filter design using the matrix exponential                      |
| **cdiff**           | central differences along the rows of a 2D array                                        |
| **chrip**           | onomatopoeia for bird sounds and <br> sine-sweep signals with derivitives and integrals |
| **csd**             | estimate the cross-power spectra of a pair of signals and its chi^2 confidence interval |
| **eqgm_1d**         | a single axis of simulated earthquake ground motions                                    |
| **ftdsp**           | Fourier transform based digitial signal processing                                      |
| **lers_2d**         | response spectrum for biaxial motion                                                    |
| **psd**             | estimate the auto-power spectral density of a signal and its chi^2 confidence interval  |
| **taper**           | taper the ends of the rows of a 2D array - Planck or Tukey windows                      |

## [fit](https://github.com/hpgavin/multivarious/tree/main/multivarious/fit) . fit mathematical models to data

To fit linear and nonlinear multi-variate mathematical models to multi-dimensional data sets

| module        | description                                                            |
| -------------- | ---------------------------------------------------------------------- |
| **distributions** | unbiased estimates of distribution parameters from a data sample |
| **l1**         | linear least-squares curve fitting with l_1 regularization             |
| **lm**         | Levenberg-Marquardt for nonlinear least squares curve-fitting problems |
| **mimo_srs**   | multi-input multi-output surrogate response surface with l_1 regularization  |
| **polynomial** | power polynomial curve fitting with arbitrary exponents                |
| **prony**      | Prony function curve fitting with l_1 regularization                   |

## [lti](https://github.com/hpgavin/multivarious/tree/main/multivarious/lti) .  linear time invariant systems

To analyze and transform linear time invariant systems defined by 
linear differential equations, _d_**_x_**/_dt_ = **_A x_**(_t_) + **_B u_**(_t_)
or linear difference equations,  **_x_**(_k_+1) = **_A x_**(_k_) + **_B u_**(_k_)
and corresponding system outputs, **_y_** = **_C x_** + **_D u_**

| module            | description                                                                |
| ----------------- | -------------------------------------------------------------------------- |
| **abcd_dim**      | dimensions of an LTI realization                                           |
| **blk_hankel**    | a block Hankel matrix from a matrix-valued time series                     |
| **blk_toeplitz**  | a block Toeplitz matrix from a matrix-valued time series                   |
| **ctrb**          | controllability gramian of (A,B) 
| **con2dis**       | a discrete time LTI system from a continuous time LTI system               |
| **damp**          | natural frequencies and damping ratios of a dynamics matrix                |
| **dis2con**       | a continuous time LTI system from a discrete time LTI system               |
| **dliap**         | wrapper for the ScyPi Sylvester equation (and Lyapunov equation) solver    |
| **dlsym**         | the response of a discrete time LTI system                                 |
| **kalman_decomp** | Kalman canonical form from an LTI state-space realization                  |
| **liap**          | wrapper for the ScyPi Sylvester equation (and Lyapunov equation) solver    |
| **lsym**          | the response of a continuous time LTI system                               |
| **mimo_bode**     | the Bode spectrum of a MIMO LTI system                                     |
| **mimo_tfe**      | the estimate of a frequency response matrix from MIMO data                 |
| **obsv**          | observability gramian of (A,C) 
| **pz_plot**       | a plot of the poles and zeros on the complex plane                         |
| **sys_zero**      | MIMO system, invariant, transmissions, and decoupling zeros from (A,B,C,D) |
| **wiener_filter** | Markov parameters from time series: identification and simulation          |

## [ode](https://github.com/hpgavin/multivarious/tree/main/multivarious/ode) . ordinary differential equations

To solve systems of ordinary differential equations _d_**_x_**/_dt_ = _f_(_t_,**_x_**,**_u_**,_c_) where 
_t_ is time, **_x_** is a state vector, **_u_** is a time series of exogeneous inputs, and _c_ contains a set of system constants. 

| module       | description                                                                                         |
| ------------ | --------------------------------------------------------------------------------------------------- |
| **ode4u**    | ODE solution via a fixed-time step, 4th order method                                                |
| **ode45u**   | ODE solution via the adaptive time step, 4th-5th method by Cash and Karp                            |
| **ode4ucc**  | ODE solution via a fixed-time step, 4th order method, and constraint correction                     |
| **ode45ucc** | ODE solution via the adaptive time step, 4th-5th method by Cash and Karp, and constraint correction |

## [opt](https://github.com/hpgavin/multivarious/tree/main/multivarious/opt) . optimization

To minimize a function of multiple variables subject to a set of inequality constraints:
minimize _f_(**_v_**) such that **_g_**(**_v_**) < **0**, where
**_v_** is a vector of design variables,
_f_(**_v_**) is a scalar-valued objective function, and
**_g_**(**_v_**) is a vector of inequality constraints. 

| module       | description                                                       |
| ------------ | ----------------------------------------------------------------- |
| **fsolve**   | solve a system of nonlinear algebraic equations                   |
| **qp_solve** | solve min_*x* (1/2) *x' H x + f' x*   subject to:  *Ax <= b* via an active set method     | 
| **nms**      | Nelder Mead Simplex              |
| **ors**      | Optimized Random Search          |
| **sqp**      | Sequential Quadratic Programming |

## [rvs](https://github.com/hpgavin/multivarious/tree/main/multivarious/rvs) . random variables

To provide the probability density function, the cumulative distribution function, the inverse cumulative distribution function, and correlated random samples of various probabiity distributions.  
methods: distribution.pdf(), distribution.cdf(), distribution.inv(), distribution.rnd()

| module               | description                                                                                         |
| -------------------- | --------------------------------------------------------------------------------------------------- |
| **beta**             | [beta](http://en.wikipedia.org/wiki/Beta_distribution)                                              |
| **binomial**         | [binomial](http://en.wikipedia.org/wiki/Binomial_distribution)                                              |
| **chi2**             | [chi-squared](http://en.wikipedia.org/wiki/Chi-squared_distribution)                                |
| **exponential**      | [exponential](http://en.wikipedia.org/wiki/Exponential_distribution)                                |
| **extreme_value_I**  | [type I extreme value]( )                                                                           |
| **extreme_value_II** | [type II extreme value]( )                                                                          |
| **gamma**            | [gamma](http://en.wikipedia.org/wiki/Gamma_distribution)                                            |
| **gev**              | [generalized extreme value](http://en.wikipedia.org/wiki/Generalized_extreme_value_distribution)    |
| **laplace**          | [Laplace](http://en.wikipedia.org/wiki/Laplace_distribution)                                        |
| **lognormal**        | [lognormal](http://en.wikipedia.org/wiki/Log-normal_distribution)                                   |
| **normal**           | [Gaussian](http://en.wikipedia.org/wiki/Normal_distribution) (normal)                               |
| **poisson**          | [Poisson](http://en.wikipedia.org/wiki/Poisson_distribution)                                        |
| **quadratic**        | [quadratic](http://en.wikipedia.org/wiki/Beta_distribution) (special case of the beta distribution) |
| **rayleigh**         | [Rayleigh](http://en.wikipedia.org/wiki/Rayleigh_distribution)                                      |
| **students_t**       | [Student's t](https://en.wikipedia.org/wiki/Student%27s_t-distribution)                             |
| **triangular**       | [triangular](http://en.wikipedia.org/wiki/Triangular_distribution)                                  |
| **uniform**          | [uniform](http://en.wikipedia.org/wiki/Uniform_distribution_(continuous))                           |

## [utl](https://github.com/hpgavin/multivarious/tree/main/multivarious/utl) . utility functions

To set hyperparameters and plot results of multivarious computations. 

| module                | description                                                                    |
| --------------------- | ------------------------------------------------------------------------------ |
| **avg_cov_func**      | estimate the value of an uncertain computation to desired precision   |
| **box_constraint**    | find *a>0* and *b>0* s.t. max(*u* +/- *(a,b) r*) < 1 and min(*u* +/- *(a,b) r*) > -1 |
| **correlation_analysis** | correlation analysis for the uncertainty quantification of a design optimization  |
| **format_bank**       | format a numerical string                                             |
| **format_plot**       | set the font size, line width, and marker size                        |
| **log_terminal**      | log_open() opens a log file, ltw() writes to the log file and terminal |
| **opt_hyp**           | adjust optimization hyperparameters for ors, nms, and sqp             |
| **opt_open_history**  | open a .csv file to save each analysis result of f,g = analysis(v,c)  |
| **opt_report**        | provide a summary report for ors, nms, sqp       |
| **plot_ECDF_ci**      | cumulative distribution function from data and its confidence interval |
| **plot_scatter_dist** | multivariate scatter plots with distributions and correlation confidence intervals |
| **plot_ensemble**     | three sets of corresponding ensemble time series  |
| **plot_cvg_hist**     | convergence history from ors, nms and sqp         |
| **plot_l1**           | results from l1                                   |
| **plot_lm**           | converence history and fit statistics from an lm  |
| **plot_opt_surface**  | objective function landscape in any selected 2D slice  |
| **plot_spectra**      | three sets of corresponding ensemble spectra or transfer functions  |
| **StableNamespace**   | a namespace object with a fixed set of mutable attributes |


# installation

If you have not yet installed git, Python or VS Code, follow the instructions in [section 2 of this Python tutorial](https://www.duke.edu/~hpgavin/pythonSkills+Debugging.pdf) 

A. Download or Update: Open any terminal (a VS Code Terminal or any terminal app on your computer) and: (1.) download a fresh copy or (2.) update an existing copy 
  1. download a fresh copy 

   ``` bash
   cd ~/Desktop/Code
   git clone https://github.com/hpgavin/multivarious
   ```
  2. update an existing copy 

   ``` bash
   cd ~/Desktop/Code/multivarious 
   git pull
   ```
   If (2.) fails it may be because you edited a file within multivarious.   In that case, close any window where the prompt is within the multivarious directory tree (and/or close VS Code), and
   ``` bash
   cd ~/Desktop/Code
   rm -rf multivarious
   git clone https://github.com/hpgavin/multivarious
   ```

B.  (1.) install using `pip` in VS Code and/or (2.) set the `PYTHONPATH` or (3.) do something scarry or (4.) use a venv.  A chat on issues with Debian, python, pip, and PYTHONPATH is in multivarious/examples/doc/. 

  1. Use [pip](https://pip.pypa.io/en/stable/topics/local-project-installs/) to install multivarious from within a VS Code Terminal,  (Terminal > New Terminal) 

   ``` bash
   cd ~/Desktop/Code/
   python -m pip install ./multivarious  # macOS
   C:> py -m pip install ./multivarious  # win11
   ```

  This will create directories `build/` and `multivarious.egg-info/.` You may delete the `build/` directory.  Keep the `multivarious.egg-info/` directory.  If `pip install` indicates: `error: externally-managed-environment` then set the `PYTHONPATH` (option (2.) below)

  2. (If you have completed (1.) above and are using Python only within VS Code, then (2.) is optional.)
     Open one of the following links and follow the instructions to set your `PYTHONPATH`.  
   * [Windows-shell.txt](https://people.duke.edu/~hpgavin/Windows-shell.txt)  
   * [macOS-shell.txt](https://people.duke.edu/~hpgavin/macOS-shell.txt)   
   * [linux-shell.txt](https://people.duke.edu/~hpgavin/linux-shell.txt)

  3. If (1.) and (2.) both fail, please know that installing multivarious by doing the following scarry thing won't hurt anything. 

   ``` bash
   cd ~/Desktop/Code/
   python -m pip install --break-system-packages ./multivarious # macOS
   C:> py -m pip install --break-system-packages ./multivarious # win11
   ```

  4. Use a [venv](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/)

C. Verify that VS Code has access to the multivarious library. 
  
   VS Code > Terminal > New Terminal 

   ``` bash
   python
   >>> import multivarious
   ```
   If this message ... `ModuleNotFoundError: No module named 'multivarious'` ... does not appear, you have installed `multivarious` correctly.


<!--
Why Multivarious?

While standard libraries like SciPy provide robust general-purpose tools, they often lack integrated solutions for complex, constrained, or geometric problems. Multivarious fills these gaps with modules designed to work together:

*   Constrained Dynamics: Unlike scipy.integrate.solve_ivp, which ignores state constraints, Multivarious provides solvers for dynamical systems that natively enforce manifold constraints (e.g., keeping states on a sphere or within a specific geometric subspace).
*   Advanced Optimization: While SciPy offers SLSQP, Multivarious includes specialized solvers for Sequential Quadratic Programming (SQP) and other advanced methods, offering better performance and robustness for complex, non-convex problems.
*   Block Matrix Structures: Multivarious provides native support for block Hankel and block Toeplitz matrices, essential for multivariate time series analysis and system identification, which are not directly supported by SciPy’s scalar matrix functions.
*   Flexible Curve Fitting: Beyond standard polynomial fitting, Multivarious supports power polynomial fitting with arbitrary exponents, allowing for more accurate modeling of physical systems where integer powers are insufficient.
*   System Decomposition: Multivarious includes tools for Kalman canonical decomposition, enabling users to analyze the controllability and observability of LTI systems directly, a feature not available in SciPy or the standard control toolbox.
-->


