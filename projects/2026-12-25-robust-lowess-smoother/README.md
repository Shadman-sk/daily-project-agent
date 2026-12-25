# Robust LOWESS (Locally Weighted Scatterplot Smoothing)

A self-contained Python implementation of Cleveland's (1979) **LOWESS** (Locally Weighted Scatterplot Smoothing) algorithm, featuring iterative bisquare robustness weighting for outlier-resistant non-parametric trend extraction.

## What It Does

1. **Local Polynomial Fit**: For each data point $x_i$, LOWESS identifies its $k$ nearest neighbors and fits a locally weighted 1st-degree polynomial using a tricube kernel $W(u) = (1 - |u|^3)^3$.
2. **Outlier Downweighting**: In subsequent iterations, residuals $e_i = y_i - \hat{y}_i$ are evaluated. Points with large residuals are iteratively downweighted using a Tukey bisquare kernel based on $6 \times \text{median}(|e|)$.
3. **Non-Parametric Recovery**: Smooths arbitrary nonlinear trends without requiring a rigid global functional form (e.g. polynomial degree or exponential model).

## Running the Demo

Run directly with no dependencies beyond the Python standard library:

```bash
python main.py
```

## Example Output

```text
======================================================================
Robust LOWESS (Locally Weighted Scatterplot Smoothing) Demo
======================================================================
Data points: 35 | Neighborhood span: 0.30 (10 neighbors)
Injected outlier indices: [7, 18, 27]

 i |     x | y_noisy |  y_true | LOWESS(raw) | Robust LOWESS | Outlier
----------------------------------------------------------------------
 0 |  0.00 |   0.500 |   0.500 |       0.551 |         0.540 |
 2 |  0.06 |   0.781 |   0.732 |       0.865 |         0.803 |
 4 |  0.12 |   1.047 |   0.941 |       1.157 |         0.963 |
 6 |  0.18 |   0.785 |   0.985 |       1.285 |         0.982 |
 8 |  0.24 |   0.755 |   0.861 |       1.146 |         0.869 |
10 |  0.29 |   0.509 |   0.627 |       0.686 |         0.613 |
12 |  0.35 |   0.218 |   0.347 |       0.301 |         0.315 |
14 |  0.41 |   0.003 |   0.098 |       0.038 |         0.068 |
16 |  0.47 |  -0.198 |  -0.089 |      -0.342 |        -0.141 |
18 |  0.53 |  -2.750 |  -0.207 |      -0.898 |        -0.267 | <-- SPIKE
20 |  0.59 |  -0.309 |  -0.262 |      -0.540 |        -0.281 |
22 |  0.65 |  -0.421 |  -0.297 |      -0.312 |        -0.291 |
24 |  0.71 |  -0.463 |  -0.372 |      -0.067 |        -0.366 |
26 |  0.76 |  -0.465 |  -0.548 |       0.306 |        -0.485 |
28 |  0.82 |  -0.906 |  -0.854 |      -0.252 |        -0.783 |
30 |  0.88 |  -1.129 |  -1.171 |      -0.970 |        -1.111 |
32 |  0.94 |  -0.876 |  -0.957 |      -0.867 |        -0.925 |
34 |  1.00 |   0.490 |   0.500 |       0.308 |         0.350 |
----------------------------------------------------------------------
Mean Absolute Error vs True Signal:
  - Raw (corrupted) points : 0.3533
  - Standard LOWESS (iter=0): 0.2229
  - Robust LOWESS   (iter=3): 0.0494  <-- Outlier-resistant
======================================================================
```
