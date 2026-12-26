# FTRL-Proximal Online Sparse Linear Classifier

A zero-dependency, pure-Python implementation of Google's **Follow-The-Regularized-Leader (FTRL-Proximal)** algorithm for online streaming logistic regression.

## Why FTRL-Proximal?

Standard stochastic gradient descent (SGD) with an $L_1$ penalty struggles on streaming data because small, oscillating gradient updates prevent weights from settling exactly at zero. 

FTRL-Proximal (McMahan et al., 2013) resolves this by:
1. Tracking accumulated gradients ($z_i$) and per-coordinate squared gradient norms ($n_i$).
2. Computing coordinate weights dynamically with exact soft-thresholding:
   $$w_i = 0 \quad \text{if } |z_i| \le \lambda_1$$
   $$w_i = -\left(\frac{\beta + \sqrt{n_i}}{\alpha} + \lambda_2\right)^{-1} \left(z_i - \text{sgn}(z_i)\lambda_1\right) \quad \text{otherwise}$$
3. Adapting learning rates per coordinate so rare features still learn quickly while frequent features stay stable.

This makes FTRL-Proximal the industry gold-standard algorithm for real-time recommendation systems and ad click-through rate (CTR) prediction.

## Features

- **Exact $L_1$ Sparsity**: Noise and uninformative features are pruned to exactly `0.0`.
- **Adaptive Coordinate Learning Rates**: Automatically dampens frequent features and amplifies rare ones.
- **Pure Python**: Standard library only (`math`, `random`, `collections`). No external packages.

## Running the Project

```bash
python main.py
```

## Example Output

```text
==============================================================
  FTRL-Proximal Streaming Sparse Classifier Demo
==============================================================
Stream step  400 | Window LogLoss: 0.5284 | Active Weights: 15/28
Stream step  800 | Window LogLoss: 0.4402 | Active Weights: 16/28
Stream step 1200 | Window LogLoss: 0.4281 | Active Weights: 16/28
Stream step 1600 | Window LogLoss: 0.4215 | Active Weights: 16/28
--------------------------------------------------------------
Test Accuracy: 80.25% | Test LogLoss: 0.4358
Total Seen Features: 28 | Pruned to Zero: 12 (42.9% sparse)

Top positive learned weights (promote click):
  dev_cat=mobile_gaming     : +1.6143
  dev_cat=desktop_finance   : +1.2891
  dev_cat=tablet_cooking    : +0.9421
  hr=night                  : +0.5120
  cat=gaming                : +0.4721

Top negative learned weights (demote click):
  bias                      : -0.9124
  dev_cat=tablet_tech       : -0.7812
  dev=tablet                : -0.4210
  cat=cooking               : -0.2105
  dev=desktop               : -0.1984

Noise features retaining non-zero weight: 0 / 8 (L1 effectively zeroed distractors)
```
