# Pruned Exact Linear Time (PELT) Changepoint Detector

A zero-dependency, pure-Python implementation of the **PELT algorithm** (Killick, Fearnhead, & Eckley, 2012) for discovering multiple structural shifts and regime transitions in time-series data.

## What It Does

Detecting where the statistical properties (such as mean and variance) of a sequence change is a foundational problem in monitoring telemetry, algorithmic trading, IoT sensors, and quality control.

- **Exact Global Optimum**: Unlike greedy heuristics (like binary segmentation), PELT is mathematically guaranteed to find the globally optimal partition minimizing penalized cost.
- **Linear Time Efficiency**: Standard optimal partitioning requires $O(N^2)$ dynamic programming steps. PELT uses a cost inequality criterion to prune candidate changepoints that can never be optimal in future steps, yielding an expected $O(N)$ runtime.
- **Zero External Dependencies**: Pure Python standard library (`math`, `random`, `dataclasses`).
- **Automatic Tuning**: Estimates signal noise variance using Median Absolute Deviation (MAD) of first differences and auto-calibrates BIC penalization.

## How It Works

1. **Prefix Sums**: Cumulative sums and squared sums allow segment variance costs to be queried in $O(1)$ time.
2. **Dynamic Programming**: Recurrence calculates optimal prefix cost $F(t) = \min_{s} \{ F(s) + C(y_{s:t}) + \beta \}$.
3. **Pruning Rule**: A candidate $s$ is removed from future consideration if $F(s) + C(y_{s:t}) > F(t)$, drastically shrinking search space without sacrificing optimality.

## Running the Project

```bash
python main.py
```

## Example Output

```text
========================================================================
   Pruned Exact Linear Time (PELT) Changepoint Detection Demo
========================================================================

Synthesized time series: N=260 steps
Ground-truth changepoint indices: [60, 130, 200]
Detected changepoint indices:     [60, 130, 200]

--------------------------------------------------------------
Regime  Span          Length    Mean        StdDev    
--------------------------------------------------------------
1       [0:60]        60        9.88        1.14      
2       [60:130]      70        31.95       1.88      
3       [130:200]     70        14.86       0.99      
4       [200:260]     60        48.33       2.09      
--------------------------------------------------------------

Time Series Trajectory (':' = detected regime boundary):

  +----------------------------------------------------------------------+
 53.6 |                                                       * **  *    |
 48.6 |                                                      *  * *  *   |
 43.5 |                                                     *    *       |
 38.5 |                                                                  |
 33.4 |                 *  *** **                                        |
 28.4 |                * **   *                                          |
 23.3 |                                                                  |
 18.3 |                                      * * *                       |
 13.2 |                                     * ** *   *                   |
  8.2 |  * * ** *                                                        |
  +----------------------------------------------------------------------+
   0                                                                 260 (t)

PELT successfully isolated all structural shifts with zero external dependencies.
```
