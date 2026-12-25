# RANSAC Robust Estimator

A zero-dependency, pure-Python implementation of the **RANdom SAmple Consensus (RANSAC)** algorithm for robust model estimation in the presence of high outlier ratios.

## What It Does

Ordinary Least Squares (OLS) regression minimizes squared errors, making it notoriously vulnerable to even a single extreme outlier or corrupted measurement. RANSAC handles heavy noise contamination by:
1. Repeatedly taking minimal random samples (2 points for a 2D line).
2. Calculating the geometric orthogonal line distance for all candidates.
3. Scoring models based on consensus set size within an error margin (`threshold`).
4. Refitting the final parameters using OLS exclusively on the consensus inliers.

## Features

- **Orthogonal Distance Metrics**: Measures perpendicular geometric distance to avoid horizontal vs vertical axis bias.
- **Refinement Step**: Performs closed-form least-squares regression across the final consensus set to achieve optimal parameter variance.
- **Diagnostic ASCII Plotter**: Visualizes consensus inliers, rejected outliers, and the fitted boundary directly in your terminal.

## How to Run

No external packages are required (uses standard library `math` and `random`).

```bash
python main.py
```

## Example Output

```text
=== RANSAC vs Ordinary Least Squares Demo ===
Dataset: 70 inliers (~70%), 30 outliers (~30%)
Ground Truth Model : y = 2.500 * x + 5.000
Standard OLS Model : y = 1.397 * x + 10.748  (Failed due to leverage)
RANSAC Model       : y = 2.492 * x + 5.056  (Refit on consensus set)
Inlier Detection   : Precision = 98.6%, Recall = 100.0%

+--------------------------------------------------+
|                                                * |
|                                            ---*  |
|                                        ---*  x   |
|                                    ---*   *      |
|                                ---* *            |
|                            ---*  *               |
|                        ---*   *                  |
|                    ---*   *                      |
|                ---*   *                          |
|            ---*   *          x                   |
|        ---*   *                                  |
|    ---*   *                                      |
|---*   *             x                            |
|  *  *                                            |
|x                                                 |
|       x                   x                      |
|                                                  |
|                 x                                |
+--------------------------------------------------+
Legend: [*] Inlier   [x] Outlier   [-] RANSAC Line
```
