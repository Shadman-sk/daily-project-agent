# LinUCB Contextual Bandit Engine

An online contextual bandit implementation in pure Python using disjoint Linear Upper Confidence Bound (LinUCB) with rank-1 Sherman-Morrison covariance updates.

## Overview

In contextual bandit problems, an agent selects one of $K$ discrete actions (arms) after observing a $d$-dimensional feature vector (context). Unlike standard multi-armed bandits, the expected reward is conditioned on the context:

$$\mathbb{E}[r_{t, a} \mid x_t] = x_t^T \theta_a^*$$

LinUCB balances exploration and exploitation using the upper confidence bound:

$$a_t = \arg\max_{a} \left( x_t^T \hat{\theta}_a + \alpha \sqrt{x_t^T A_a^{-1} x_t} \right)$$

Where:
- $A_a = I_d + \sum_{\tau} x_\tau x_\tau^T$
- $b_a = \sum_{\tau} r_\tau x_\tau$
- $\hat{\theta}_a = A_a^{-1} b_a$
- Covariance matrix inverse $A_a^{-1}$ is updated in $O(d^2)$ per step using the **Sherman-Morrison formula**, eliminating expensive matrix inversions.

## Features

- **Zero Dependencies**: Pure Python standard library implementation.
- **Efficient Updates**: Fast $O(d^2)$ inverse matrix maintenance via Sherman-Morrison rank-1 updates.
- **Benchmarked**: Includes a benchmark comparing LinUCB against Greedy ($\\alpha=0$) and Uniform Random baseline policies.
- **Explainable**: Recovers underlying latent preference vectors for each recommendation category.

## How to Run

```bash
python main.py
```

## Example Output

```text
==============================================================
LinUCB Contextual Bandit Benchmark (1200 rounds)
==============================================================
Policy                 | Cumul. Reward  | Avg Reward/Step
--------------------------------------------------------------
LinUCB (alpha=1.0)     | 732.14         | 0.6101
Greedy (alpha=0.0)     | 584.81         | 0.4873
Random Baseline        | 451.98         | 0.3767
==============================================================

Learned vs Ground-Truth Feature Weights (LinUCB):
  [Tech Article]
    True:      [0.25, 0.5, 0.05, -0.1]
    Estimated: [0.247, 0.508, 0.038, -0.091]
  [Finance News]
    True:      [0.2, -0.15, 0.65, -0.15]
    Estimated: [0.189, -0.134, 0.662, -0.132]
  [Sports Highlight]
    True:      [0.3, 0.2, -0.2, 0.45]
    Estimated: [0.288, 0.211, -0.183, 0.439]
```
