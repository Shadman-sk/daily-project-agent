# Sinkhorn Entropic Optimal Transport Solver

A zero-dependency Python implementation of the **Sinkhorn-Knopp algorithm** for computing entropic-regularized Optimal Transport (OT) and approximations of Wasserstein distances (Earth Mover's Distance).

## What It Does

Optimal transport solves the Monge-Kantorovich problem: finding the most cost-effective way to transport probability mass from a source distribution $p$ to a target distribution $q$, given a ground cost metric $C$.

By adding an entropic regularization term $-\lambda H(P)$, the problem becomes strictly convex and differentiable, solvable in near-linear time via alternating matrix scaling (Sinkhorn's theorem):

$$P = \mathrm{diag}(u) \, K \, \mathrm{diag}(v), \quad \text{where } K_{ij} = \exp(-C_{ij} / \lambda)$$

This project provides:
- An iterative Sinkhorn-Knopp solver with convergence checks.
- Earth Mover's Distance calculation between arbitrary discrete marginals.
- Application demos: 1D probability distribution alignment and supply-chain logistics dispatching.

## How to Run

Run directly with Python 3 (no third-party dependencies required):

```bash
python main.py
```

## Example Output

```text
=== Sinkhorn Entropic Optimal Transport ===

Demo 1: 1D Distribution Shift (Wasserstein-1 / EMD)
Source marginal: [0.45, 0.4, 0.1, 0.05, 0.0, 0.0]
Target marginal: [0.0, 0.05, 0.1, 0.35, 0.4, 0.1]
Converged in 42 iterations.
Estimated Earth Mover's Distance (Transport Cost): 2.7001

Logistics Dispatch Coupling (Fraction of Total Flow):
Source \ Target    New York   Atlanta    Denver   Los Angeles     Total
-----------------------------------------------------------------------
Seattle (25%)        0.0000    0.0000    0.0768    0.1732    0.2500
Chicago (45%)        0.2874    0.1437    0.0163    0.0026    0.4500
Dallas (30%)         0.0626    0.1063    0.0569    0.0742    0.3000
-----------------------------------------------------------------------
Total                0.3500    0.2500    0.1500    0.2500    1.0000
Optimal Entropic Dispatch Cost: 1.1399 unit-miles
Sinkhorn converged in 48 iterations (tol=1e-7).
```
