# Markov Decision Process (MDP) GridWorld Solver

A self-contained Python implementation of **Value Iteration** and **Policy Iteration** for stochastic Markov Decision Processes, evaluated on the classic Russell & Norvig 3x4 GridWorld.

## Features

- **Stochastic Environment**: Agents have a 20% slip probability (10% left, 10% right) of the intended movement direction.
- **Value Iteration**: Solves the Bellman Optimality Equation via iterative sweeps over states until value changes fall below a tolerance threshold.
- **Policy Iteration**: Alternates between Policy Evaluation (finding exact state values under current policy) and Policy Improvement until convergence.
- **ASCII Visualizer**: Renders tabular state values and directional arrows (`↑`, `↓`, `→`, `←`) alongside obstacles (`####`) and terminal states (`+GOAL`, `-TRAP`).
- **Zero Dependencies**: Pure Python standard library.

## Quick Start

```bash
python main.py
```

## Example Output

```text
Markov Decision Process (MDP) Solver: GridWorld Demo

[1] Running Value Iteration (gamma=0.99)...
Converged in 28 iterations.

--- State Values ---
|   0.87 |   0.92 |   0.96 |   1.00 |
|   0.82 |  ####  |   0.69 |  -1.00 |
|   0.78 |   0.75 |   0.72 |   0.49 |

--- Optimal Policy ---
|  →  |  →  |  →  | +GOAL |
|  ↑  |  ####  |  ↑  | -TRAP |
|  ↑  |  ←  |  ←  |  ↓  |

[2] Running Policy Iteration (gamma=0.99)...
Converged in 3 outer policy improvement iterations.

Both algorithms produced identical policies: True
```
