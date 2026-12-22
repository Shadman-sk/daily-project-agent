# Conformal Prediction Intervals

A lightweight, pure Python implementation of **Split Conformal Prediction** for regression, providing distribution-free uncertainty intervals with exact finite-sample coverage guarantees.

## What It Does

Traditional machine learning models output point predictions $\hat{y}(x)$ without quantifying uncertainty, and standard parametric confidence intervals rely on strong assumptions (such as homoscedastic Gaussian errors) that frequently fail in practice.

Conformal prediction guarantees:
$$\mathbb{P}(Y_{n+1} \in \hat{C}_{1-\alpha}(X_{n+1})) \ge 1 - \alpha$$

under the mild assumption of data exchangeability (e.g. i.i.d. samples), without any distributional assumptions on the underlying model or the data generating process.

This implementation supports:
1. **Standard Split Conformal**: Generates fixed-width intervals using the empirical quantile of absolute calibration residuals.
2. **Locally-Adaptive Conformal Prediction**: Trains a secondary kernel dispersion estimator $\hat{\sigma}(x)$ to normalize residuals. The prediction bands expand in noisy/sparse feature regions and shrink in quiet/dense regions while strictly preserving nominal coverage.

## How to Run

No external packages or dependencies required. Uses Python 3.8+ standard library.

```bash
python main.py
```

## Example Output

```text
=== Conformal Prediction Regression Benchmark ===
Calibration size: 200, Test size: 300, Alpha: 0.10

Standard Split Conformal       | Coverage:  90.7% (target: 90%) | Mean Width: 1.157
Locally-Adaptive Conformal     | Coverage:  90.3% (target: 90%) | Mean Width: 1.139

--- Local Width Adaptation: Low Noise vs High Noise ---
Low Noise Region (|x| < 0.3):
   Standard Width: 1.157 | Adaptive Width: 0.380 (ratio: 0.33x)
High Noise Region (|x| > 1.2):
   Standard Width: 1.157 | Adaptive Width: 2.378 (ratio: 2.06x)

--- Sample Predictions with 90% Adaptive Conformal Bounds ---
      x |  y_true |  y_pred |  90% Conformal Interval | Covered?
----------------------------------------------------------
  -1.48 |   -0.57 |   -1.02 | [   -2.45,     0.40] |      YES
  -0.90 |   -0.34 |   -0.31 | [   -1.24,     0.62] |      YES
  -0.29 |   -0.81 |   -0.78 | [   -1.24,    -0.32] |      YES
   0.28 |    0.80 |    0.77 | [    0.40,     1.14] |      YES
   0.90 |    0.06 |    0.33 | [   -0.61,     1.26] |      YES
```
