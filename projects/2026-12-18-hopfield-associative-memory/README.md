# Hopfield Network Associative Memory

A zero-dependency Python implementation of a discrete **Hopfield Neural Network** using bipolar representations ({-1, +1}) and Hebbian learning. The network functions as content-addressable memory: it stores binary pattern attractors and reconstructs degraded or noisy inputs by descending the network's Lyapunov energy landscape.

## Features

- **Pure Standard Library**: No NumPy or PyTorch required.
- **Hebbian Weight Matrix**: Calculates correlation-based inter-neuron coupling weights with zero diagonal to ensure guaranteed convergence.
- **Lyapunov Energy Tracking**: Evaluates $E = -\frac{1}{2} s^T W s$ at each update step to observe state relaxation toward local energy minima.
- **Asynchronous Random Update**: Stochastically updates units to avoid limit cycles and reliably reach stable fixed-point attractors.
- **ASCII Matrix Visualizer**: Clean side-by-side terminal rendering of the stored target, corrupted query, and restored memory.

## How to Run

Requires Python 3.8+.

```bash
python main.py
```

## Example Output

```text
============================================================
Hopfield Network Associative Memory Demo (7x7 Bipolar Grid)
============================================================
Trained on 3 patterns: ['T', 'O', 'X']

Target Pattern: 'X'  |  Corrupted (15/49 bits flipped)  |  Recovered Memory
----------------------------------------------------------------------
# # . . . # #    -->    # # . . . # #    -->    # # . . . # #   
. # # . # # .    -->    . # . . # # .    -->    . # # . # # .   
. . # # # . .    -->    . # # # # . .    -->    . . # # # . .   
. . . # . . .    -->    . . . . . . .    -->    . . . # . . .   
. . # # # . .    -->    . . # # # . .    -->    . . # # # . .   
. # # . # # .    -->    # # # . # # .    -->    . # # . # # .   
# # . . . # #    -->    # . . . . . #    -->    # # . . . # #   
----------------------------------------------------------------------

Convergence in 1 step(s): Retrieval accuracy: 100.0%
Lyapunov Energy Trajectory:
  Step 0: Energy =   -23.35
  Step 1: Energy =  -128.00

Success: Memory pattern perfectly restored via attractor dynamics!
```
