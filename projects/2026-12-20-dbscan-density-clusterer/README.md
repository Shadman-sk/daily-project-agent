# DBSCAN Density-Based Spatial Clusterer

A clean, zero-dependency Python implementation of **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise).

Unlike centroid-based methods (such as K-Means) which assume spherical convex clusters and force every outlier into a partition, DBSCAN discovers arbitrarily shaped clusters based on local sample density and explicitly isolates noise.

## Features

- **Non-Convex Geometries**: Accurately separates concentric circles, spirals, and manifolds.
- **Noise Robustness**: Automatically flags sparse anomaly points as noise (`-1`) without distorting cluster boundaries.
- **Built-in ASCII Visualizer**: Visualizes spatial clusters and outliers directly in the terminal.
- **Zero External Dependencies**: Implemented strictly with the Python standard library (`math`, `random`, `collections`).

## How to Run

```bash
python main.py
```

## Example Output

```text
=== DBSCAN Density-Based Spatial Clustering ===

Generated 155 2D spatial points (two rings + noise).
Identified 2 clusters and 17 noise points:
  [·] Noise (unassigned)  : 17 points
  [O] Cluster 0           : 49 points
  [#] Cluster 1           : 89 points

Spatial ASCII Map (O: Cluster 0, #: Cluster 1, ·: Noise):
+--------------------------------------------------+
|                       ######                     |
|                  #####      ####                 |
|               ####              ###              |
|             ##                     ##            |
|           ##                         ##   ·      |
|          ##       ·                    ##        |
|         ##                              ##       |
|        ##              OOOO              #       |
|        #             OOOOOOOO             #      |
|        #            OOOOOOOOOO            ##     |
|        ##          OOOOOOOOOOOO          ##      |
|         ##          OOOOOOOOOO          ##       |
|          ##          OOOOOOOO          ##        |
|           ##           OOOO           ##         |
|            ##                        ##          |
|             ##                      ##           |
|         ·     ###                ###             |
|                 #####        ####                |
|                      ########            ·       |
+--------------------------------------------------+
```
