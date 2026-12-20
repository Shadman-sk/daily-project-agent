# AdaBoost Ensemble Classifier with Decision Stumps

A lightweight, zero-dependency Python implementation of the classic **AdaBoost.M1** boosting algorithm using axis-aligned **decision stumps** as weak base learners.

## Overview

AdaBoost builds an accurate ensemble predictor by iteratively training simple base models ("stumps") on reweighted versions of the training dataset. Instances misclassified by earlier stumps receive exponentially higher weights, forcing subsequent estimators to focus on difficult boundary regions.

### Key Features
- **Pure Python standard library**: No NumPy, SciPy, or Scikit-Learn required.
- **Optimal decision stump search**: Finds the best feature threshold and polarity split per iteration in $O(D \cdot N \log N)$ time.
- **Adaptive sample reweighting**: Full AdaBoost.M1 exponential loss update with numerical normalization.
- **Feature importance attribution**: Derives relative feature importance by aggregating estimator voting weights ($\\alpha$).
- **Sample margin analysis**: Calculates normalized decision margins $y_i \cdot f(x_i) \in [-1, +1]$ to inspect prediction confidence.

## How to Run

Requires Python 3.8+:

```bash
python main.py
```

## Example Output

```text
=== AdaBoost.M1 Classifier Demo (Decision Stumps) ===

Training Iteration Highlights (5-step intervals):
Iter | Feature Used | Stump Error | Weight (Alpha)
----------------------------------------------
   1 | x0 (radial)  |      0.3590 |         0.2897
   6 | x1 (radial)  |      0.3547 |         0.2987
  11 | x0 (radial)  |      0.3442 |         0.3223
  16 | x1 (radial)  |      0.3957 |         0.2117
  20 | x0 (radial)  |      0.3916 |         0.2201

Test Set Metrics (65 holdout samples):
  Accuracy  : 89.23%
  Precision : 86.84%
  Recall    : 94.29%
  F1        : 90.41%

Feature Importance Attribution:
  x0 (radial)  [53.40%] #####################
  x1 (radial)  [46.60%] ##################
  noise_1      [ 0.00%] 
  noise_2      [ 0.00%] 

Sample Margin Distribution:
  Mean Normalized Margin: +0.2741
  Confident Correct (>0.2): 44/65
  Misclassified (<0.0):     7/65
```
