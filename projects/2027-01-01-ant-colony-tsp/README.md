# Ant Colony Optimization (ACO) for Traveling Salesperson Problem

A lightweight, self-contained implementation of the Ant System metaheuristic for solving NP-hard combinatorial routing problems, implemented purely in Python standard library.

## Overview

Ant Colony Optimization (ACO) mimics the foraging behavior of real ants. Artificial ants cooperatively construct solutions to the Traveling Salesperson Problem (TSP) by probabilistically choosing transitions based on two sources of information:

1. **Pheromone trails ($\tau_{ij}^{\alpha}$)**: Collective learned trail intensity left by previous successful tours.
2. **Heuristic visibility ($\eta_{ij}^{\beta} = 1 / d_{ij}^{\beta}$)**: Greedy proximity favoring closer unvisited destinations.

After each cycle, pheromones evaporate uniformly to avoid premature local convergence, and ants reinforce traversed edges proportionally to tour fitness ($Q / L$).

## Features

- Pure Python standard library (`math`, `random`) with zero external dependencies.
- Configurable hyper-parameters (alpha, beta, evaporation rate rho, number of ants, iterations).
- Benchmark verification against known circular geometry ground-truth.

## Running the Project

```bash
python main.py
```

## Example Output

```text
Solving TSP for 16 cities arranged along a circular benchmark...
Theoretical optimal tour length: 624.29

Iteration Progress:
  Iter  1: Best Length = 708.98
  Iter  5: Best Length = 654.12
  Iter 10: Best Length = 624.29
  Iter 20: Best Length = 624.29
  Iter 30: Best Length = 624.29
  Iter 40: Best Length = 624.29

--- Results ---
Discovered Tour Length:  624.29
Optimal Polygon Length:   624.29
Optimality Gap:           +0.00%
Tour Sequence:            11 -> 3 -> 12 -> 7 -> 1 -> 9 -> 14 -> 6 -> ... (total 16 stops)
```
