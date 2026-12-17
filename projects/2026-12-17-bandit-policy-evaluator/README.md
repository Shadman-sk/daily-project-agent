# Multi-Armed Bandit Policy Evaluator

A lightweight simulation and benchmarking harness for exploration-exploitation algorithms on multi-armed bandit problems. It implements and compares **Epsilon-Greedy**, **Upper Confidence Bound (UCB1)**, and **Bayesian Thompson Sampling** without external dependencies.

## What It Does

1. **Environment Simulation**: Simulates Bernoulli reward distributions representing marketing campaigns, feature flags, or content recommendations.
2. **Policy Implementations**:
   - **Epsilon-Greedy**: Blends random exploration with greedy empirical-mean exploitation.
   - **UCB1**: Uses Hoeffding's inequality to calculate optimistic upper confidence bounds on arm rewards.
   - **Thompson Sampling**: Updates Beta-Bernoulli posteriors and samples arm probabilities to naturally balance exploration and exploitation.
3. **Regret & Allocation Tracking**: Computes cumulative pseudo-regret ($R_T = T \cdot \mu^* - \sum \mu_{a_t}$) and arm allocation percentages.

## Running the Code

No external packages required (pure Python standard library):

```bash
python main.py
```

## Example Output

```text
====================================================================
 MULTI-ARMED BANDIT POLICY EVALUATION
 True Arm Conversion Rates: [0.04, 0.12, 0.35, 0.08, 0.22]
 Optimal Arm: #2 (Rate: 35.0%), Rounds: 2500
====================================================================

Policy                         | Total Reward | Regret     | Opt Arm Pulls 
------------------------------------------------------------------------
Epsilon-Greedy (eps=0.1)       | 803          | 104.99     | 2276 (91.0%)
UCB1 (Hoeffding Bound)         | 772          | 124.96     | 2050 (82.0%)
Thompson Sampling (Beta Prior) | 851          | 47.92      | 2399 (96.0%)

====================================================================
 ARM ALLOCATION BREAKDOWN (% OF TOTAL BUDGET)
====================================================================

Thompson Sampling (Beta Prior):
  Arm 0 (0.04):   0.4% |                           
  Arm 1 (0.12):   0.8% |                           
  Arm 2 (0.35):  96.0% | ################################ * (Best)
  Arm 3 (0.08):   0.5% |                           
  Arm 4 (0.22):   2.4% | #                         
```
