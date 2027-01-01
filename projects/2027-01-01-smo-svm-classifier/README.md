# Support Vector Machine with Simplified SMO Optimizer

A zero-dependency Python implementation of a soft-margin Support Vector Machine (SVM) binary classifier trained via John Platt's **Sequential Minimal Optimization (SMO)** algorithm.

## What It Does

- **Dual Quadratic Programming Solver**: Implements the analytical two-multiplier update rule from Platt's SMO, avoiding heavy third-party convex optimization packages.
- **Kernel Support**: Includes an RBF (Gaussian) kernel that projects linearly inseparable patterns (such as concentric circles) into a higher-dimensional feature space.
- **Support Vector Extraction**: Identifies the non-zero dual multipliers $\alpha_i > 0$ defining the maximum-margin hyperplane and margin slack points.
- **ASCII Decision Boundary Visualizer**: Renders the continuous 2D decision boundary directly in terminal output.

## How to Run

No external packages required. Run with standard Python 3:

```bash
python main.py
```

## Example Output

```text
=== Support Vector Machine (Platt's SMO) ===
Training samples: 70 | Test samples: 40
Support vectors identified: 17 / 70
Training accuracy: 100.0%
Test accuracy:     100.0%
Fitted bias (b):   -0.4578

--- Learned Non-Linear Decision Surface (* = boundary, + = class +1, . = class -1) ---
.....................
......*******........
....**+++++++**......
...*+++++++++++*.....
..*+++++++++++++*....
..*+++++++++++++*....
...*+++++++++++*.....
....**+++++++**......
......*******........
.....................
```
