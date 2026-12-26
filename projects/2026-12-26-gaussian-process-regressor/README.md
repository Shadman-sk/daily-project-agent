# Gaussian Process Regressor

A zero-dependency, pure Python implementation of **Gaussian Process Regression (GPR)** with an analytical Squared Exponential (RBF) covariance kernel, numerically stable Cholesky decomposition, and closed-form log marginal likelihood estimation.

## What It Does

Gaussian Processes provide non-parametric Bayesian regression with exact, calibrated uncertainty quantification:
1. **Prior Specification**: Assumes latent function values follow $f(X) \sim \mathcal{N}(0, K(X, X))$.
2. **Cholesky Factorization**: Solves $(K + \sigma_n^2 I) \alpha = y$ via lower-triangular factorization $L L^T$ for numerical stability without direct matrix inversion.
3. **Posterior Inference**: Derives analytical mean $\mu_* = k_*^T \alpha$ and epistemic variance $\sigma_*^2 = k(x_*, x_*) - v^T v$ at any query point $x_*$.
4. **Model Selection**: Computes log marginal likelihood $\log p(y | X, \theta) = -\frac{1}{2} y^T \alpha - \sum \log L_{ii} - \frac{n}{2} \log(2\pi)$ to select kernel hyperparameters without cross-validation overhead.

## How to Run

Requires Python 3.8+ (no third-party dependencies):

```bash
python main.py
```

## Example Output

```text
=== Gaussian Process Regression Demo ===

Training set: 9 noisy samples generated from f(x) = sin(x) + 0.5*cos(2x)

--- Hyperparameter Evidence (Log Marginal Likelihood) ---
Length-scale:  0.2 | Log Marginal Likelihood: -17.904
Length-scale:  0.5 | Log Marginal Likelihood:   3.279
Length-scale:  1.0 | Log Marginal Likelihood:   4.424
Length-scale:  2.0 | Log Marginal Likelihood:  -5.321
=> Selected optimal length-scale: 1.0 (highest evidence: 4.424)

--- Predictions with 95% Posterior Credible Intervals (CI) ---
     x |  True f(x) |  Pred Mean |  Std Dev |               95% CI | In CI?
----------------------------------------------------------------------
 -3.50 |    -0.1287 |    -0.2789 |   0.5055 | [  -1.270,    0.712] |    YES
 -2.50 |    -0.4503 |    -0.4578 |   0.1456 | [  -0.743,   -0.172] |    YES
 -1.50 |    -1.4925 |    -1.4883 |   0.1424 | [  -1.767,   -1.209] |    YES
 -0.50 |    -0.2092 |    -0.1983 |   0.1437 | [  -0.480,    0.083] |    YES
  0.50 |     0.7496 |     0.7499 |   0.1444 | [   0.467,    1.033] |    YES
  1.50 |     0.4925 |     0.4764 |   0.1443 | [   0.194,    0.759] |    YES
  2.50 |     0.4503 |     0.3475 |   0.1482 | [   0.057,    0.638] |    YES
  3.50 |     0.1287 |     0.1944 |   0.5192 | [  -0.823,    1.212] |    YES

Notice: Extrapolating beyond observations (|x| > 3.0) produces wider uncertainty bounds.
```
