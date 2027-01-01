# Barnes-Hut N-Body Gravity Simulator

A lightweight, self-contained Python implementation of the **Barnes-Hut algorithm** for 2D N-body gravitational dynamics. 

Direct gravitational calculation evaluates all $O(N^2)$ pairwise interactions. Barnes-Hut groups distant clusters into a spatial quadtree and approximates each distant sub-tree by its center of mass whenever the opening angle $s / d < \theta$, reducing the per-step cost to $O(N \log N)$.

## Features

- **Hierarchical Quadtree**: Recursive 2D spatial subdivision tracking quadrant centers of mass and total masses.
- **Adaptive Multipole Approximation**: Dynamically substitutes entire subtrees with monopole mass points when angular size $\frac{\text{size}}{d} < \theta$.
- **Plummer Softening**: Prevents numerical singularity issues during close encounters ($F = G \frac{m_1 m_2}{(r^2 + \epsilon^2)^{3/2}}$).
- **Diagnostic Validation**: Validates Barnes-Hut forces against exact direct summation and monitors energy conservation.

## Quick Start

No external packages or dependencies required. Run directly with Python 3.8+:

```bash
python main.py
```

## Example Output

```text
=== Barnes-Hut N-Body Gravity Simulator ===
Bodies: 25 | Theta threshold: 0.5 | G: 10.0
Force check for Sat_01: BH=(-2.9572e+01, -0.0000e+00) vs Direct=(-2.9567e+01, 1.4211e-14)
Relative force approximation error: 0.017%

Running orbital integration (symplectic Euler, dt=0.05)...
Step   1 | Time  0.05s | KE:  14850.12 | Sat_01 (r=13.00, x= 12.96, y=  0.98) | Node visits: 247
Step  25 | Time  1.25s | KE:  14842.34 | Sat_01 (r=12.98, x=  2.41, y= 12.75) | Node visits: 251
Step  50 | Time  2.50s | KE:  14838.71 | Sat_01 (r=12.95, x=-12.55, y=  3.21) | Node visits: 249
Step  75 | Time  3.75s | KE:  14835.95 | Sat_01 (r=12.99, x= -5.10, y=-11.95) | Node visits: 248
Step 100 | Time  5.00s | KE:  14834.12 | Sat_01 (r=13.01, x= 11.23, y= -6.58) | Node visits: 253

Simulation finished. Average interactions evaluated per step: 253 (vs 625 exhaustive pairs).
```
