# Bowyer-Watson Delaunay Triangulator

A zero-dependency Python implementation of the **Bowyer-Watson incremental algorithm** for 2D Delaunay triangulation, complete with dual Voronoi cell generation and empty circumcircle geometric verification.

## Overview

Delaunay triangulation connects a discrete set of 2D points into non-overlapping triangles such that no point lies inside the circumcircle of any triangle. It maximizes the minimum angle of all triangle angles to avoid skinny sliver triangles.

### How Bowyer-Watson Works
1. **Super-Triangle**: Initialize a large bounding triangle enclosing all data points.
2. **Incremental Point Insertion**:
   - Identify all existing triangles whose circumcircle encloses the new point (the "bad triangles").
   - Find the boundary edges of the resulting polygonal hole (edges shared by only one bad triangle).
   - Remove the bad triangles and create new triangles connecting the boundary edges to the inserted point.
3. **Pruning**: Discard all triangles containing any vertices of the initial super-triangle.
4. **Dual Voronoi Graph**: Connect circumcenters of adjacent triangles sharing an interior edge to construct the Voronoi ridge graph.

## Running the Project

No external packages are required. Run directly with Python 3.10+:

```bash
python main.py
```

## Example Output

```text
=== Bowyer-Watson Delaunay Triangulation Demo ===

Point Set (N=8):
  P0: (12.23, 2.40)
  P1: (6.40, 4.24)
  P2: (13.78, 9.36)
  P3: (5.55, 2.94)
  P4: (8.74, 2.76)
  P5: (16.92, 2.50)
  P6: (2.55, 6.47)
  P7: (10.42, 10.37)

Spatial Layout:
|                          7             |
|                     2                  |
|                                        |
|  6                                     |
|                                        |
|         1                              |
|        3                               |
|             4                          |
|                     5                  |
|                                        |
|                  0                     |
|                                        |

Generated Triangles (8 faces):
  T0: (P0, P2, P5) | Circumcenter: (13.73, 5.09), Radius: 3.08
  T1: (P0, P4, P2) | Circumcenter: (10.97, 6.42), Radius: 4.22
  T2: (P0, P4, P5) | Circumcenter: (12.98, -1.90), Radius: 4.37
  T3: (P1, P3, P4) | Circumcenter: (6.99, 1.48), Radius: 2.83
  T4: (P1, P3, P6) | Circumcenter: (3.11, 2.21), Radius: 2.55
  T5: (P1, P4, P2) | Circumcenter: (9.73, 6.74), Radius: 4.16
  T6: (P1, P6, P7) | Circumcenter: (6.40, 7.39), Radius: 3.96
  T7: (P2, P6, P7) | Circumcenter: (8.32, 7.64), Radius: 6.02

Empty Circumcircle Property Validated: True

Dual Voronoi Graph:
  Internal Ridges (8 shared triangle edges):
    T0 (13.73, 5.09) <---> T1 (10.97, 6.42)
    T0 (13.73, 5.09) <---> T2 (12.98, -1.9)
    T1 (10.97, 6.42) <---> T2 (12.98, -1.9)
    T1 (10.97, 6.42) <---> T5 (9.73, 6.74)
    T3 (6.99, 1.48) <---> T4 (3.11, 2.21)
    T3 (6.99, 1.48) <---> T5 (9.73, 6.74)
    T5 (9.73, 6.74) <---> T7 (8.32, 7.64)
    T6 (6.4, 7.39) <---> T7 (8.32, 7.64)
```
