# Differential Evolution Global Optimizer

A zero-dependency, pure Python implementation of the **Differential Evolution** (`DE/rand/1/bin`) algorithm for derivative-free global continuous optimization.

## Overview

Differential Evolution (Storn & Price, 1997) is a stochastic, population-based metaheuristic designed to locate the global minimum of complex, multimodal, and non-convex mathematical landscapes where gradient descent methods often trap in suboptimal local wells.

### Key Concepts
- **Mutation (`DE/rand/1`)**: Creates a mutant donor vector for each agent by computing the difference vector between two randomly selected population members and scaling it by mutation weight $F$ before adding it to a third distinct member:  
  $$v_i = x_{r1} + F \cdot (x_{r2} - x_{r3})$$
- **Binomial Crossover (`bin`)**: Blends components of the original vector $x_i$ and the mutant donor $v_i$ using crossover probability $CR$, guaranteeing at least one dimension undergoes mutation via random coordinate selection.
- **Greedy Selection**: Replaces the parent parameter vector if and only if the trial candidate improves objective fitness.

## Running the Demo

No external packages are required. Execute using the standard Python 3 interpreter:

```bash
python main.py
```

## Example Output

```text
=== Differential Evolution (DE/rand/1/bin) Optimizer ===

Problem: Rastrigin (5D)
  Target min value : 0.000000 at [0.0, 0.0, 0.0, 0.0, 0.0]
  Generations      : 147 (Evaluations: 5915)
  Best value found : 8.12942129e-08
  Best coordinates : [-0.00002, +0.00001, +0.00002, -0.00002, -0.00001]
  Convergence trail: 3.51e+01 -> 1.25e+01 -> 2.11e+00 -> 3.20e-02 -> 8.13e-08
------------------------------------------------------------
Problem: Rosenbrock (4D)
  Target min value : 0.000000 at [1.0, 1.0, 1.0, 1.0]
  Generations      : 250 (Evaluations: 10040)
  Best value found : 4.61890204e-06
  Best coordinates : [+1.00049, +1.00099, +1.00198, +1.00397]
  Convergence trail: 1.48e+03 -> 1.54e+00 -> 2.31e-01 -> 1.84e-03 -> 4.62e-06
------------------------------------------------------------
Problem: Ackley (3D)
  Target min value : 0.000000 at [0.0, 0.0, 0.0]
  Generations      : 108 (Evaluations: 4357)
  Best value found : 7.42391024e-08
  Best coordinates : [+0.00000, -0.00000, +0.00000]
  Convergence trail: 1.62e+01 -> 3.12e+00 -> 8.44e-01 -> 5.12e-04 -> 7.42e-08
------------------------------------------------------------
```
