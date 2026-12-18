# Simplex Linear Optimizer

A zero-dependency, canonical Simplex tableau solver for linear programming (LP) maximization problems written in standard Python. It computes the global optimum, primal decision variable allocations, and dual shadow prices (sensitivity analysis) for resource-constrained problems.

## Features

- **Standard Tableau Method**: Implements canonical LP tableau transformation with slack variables.
- **Bland's / Min-Ratio Pivot Rule**: Prevents unbounded steps and cycling during row operations.
- **Shadow Price Extraction**: Automatically extracts dual prices directly from slack columns in the final tableau row, indicating the marginal economic value of bottleneck resources.
- **Pure Standard Library**: Zero external dependencies (no NumPy or SciPy required).

## How It Works

Given canonical LP:
$$\max_{x} \mathbf{c}^T \mathbf{x} \quad \text{subject to} \quad \mathbf{A}\mathbf{x} \le \mathbf{b}, \quad \mathbf{x} \ge \mathbf{0}$$

1. Constructs augmented tableau with slack variables $\mathbf{s} \ge \mathbf{0}$.
2. Iteratively pivots by selecting the most negative entry in the objective row (steepest descent) and minimum positive quotient for the leaving basis.
3. Upon termination, identifies basic variables for the optimal policy and evaluates shadow prices for capacity constraints.

## Usage

```bash
python main.py
```

## Example Output

```text
============================================================
Simplex Linear Optimizer - Manufacturing Allocation Demo
============================================================
Optimization Status : OPTIMAL
Iterations to Converge: 3
Maximum Profit        : $2,200.00

Optimal Production Plan:
  • Gadget 1 (units)    :   40.0
  • Gadget 2 (units)    :   20.0

Sensitivity & Shadow Prices (Marginal value of +1 resource unit):
  • Labor (hrs)         : $ 10.00 / unit
  • Material (kg)       : $  0.00 / unit
  • Machine (hrs)       : $ 20.00 / unit
============================================================
```
