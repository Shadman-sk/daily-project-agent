# 2D Iterative Closest Point (ICP) Engine

A zero-dependency Python implementation of the classic **Iterative Closest Point (ICP)** algorithm for 2D rigid point-cloud registration.

## Overview

ICP computes the optimal rigid-body transformation (rotation + translation) to align an unorganized source point cloud onto a reference target shape. It operates by alternating between two steps until convergence:

1. **Correspondence Matching**: For each point in the source cloud, find its nearest neighbor in the target cloud.
2. **Orthogonal Procrustes Step**: Solve the optimal 2D rotation angle $\theta$ and translation $(t_x, t_y)$ in closed form using centroid-centered cross-covariance:
   $$\theta = \operatorname{atan2}\left(\sum (v_i x_i - u_i y_i), \sum (u_i x_i + v_i y_i)\right)$$

## Running the Project

No dependencies outside standard Python 3.8+ are required.

```bash
python main.py
```

## Example Output

```text
============================================================
2D Iterative Closest Point (ICP) Registration Engine
============================================================
Target points: 40 | Source points: 40
Ground-truth misalignment: rot=28.50 deg, shift=(3.20, -1.80)
Converged in 14 iterations
Final Mean Squared Error (MSE): 0.000781
Estimated compensation angle:   -28.51 deg (expected ~-28.50 deg)
Estimated compensation shift:   (-2.03, 2.97)

Sample point alignments (Aligned Source -> Closest Target):
  Aligned (  4.01,  -0.03) -> Target (  4.00,  -0.01) [dist=0.0219]
  Aligned ( -0.01,   4.79) -> Target (  0.02,   4.80) [dist=0.0315]
  Aligned (  7.58,   0.02) -> Target (  7.60,  -0.01) [dist=0.0354]
  Aligned (  0.03,   2.41) -> Target ( -0.01,   2.40) [dist=0.0410]
  Aligned (  9.61,  -0.02) -> Target (  9.60,   0.01) [dist=0.0316]
```
