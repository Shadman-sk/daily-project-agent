# Mean Shift Density Mode Clustering

A zero-dependency, pure Python implementation of Gaussian-kernel **Mean Shift Clustering**. Mean Shift is an unsupervised, non-parametric algorithm that discovers cluster centers by climbing the local gradient of estimated data density—meaning it requires no prior specification of the number of clusters ($k$).

## Features

- **Gaussian Kernel Mode Seeking**: Iteratively calculates kernel-weighted centroids to locate density modes.
- **Automatic Cluster Discovery**: Merges nearby modes and partitions arbitrary dimensional feature vectors without pre-declaring $k$.
- **Intrinsic Quality Evaluation**: Pure Python implementation of Silhouette coefficient to measure cluster separation.
- **ASCII Terminal Visualization**: Visual representation of clustered points and their density peaks directly in standard output.
- **Standard Library Only**: Built with Python `math` and `random`—no external libraries needed.

## How to Run

```bash
python main.py
```

## Example Output

```text
Generated 75 points across 3 target clusters.

Discovered 3 cluster modes (without pre-specifying k):
  Cluster 0 [Center: (1.98, 2.05)]: 25 members
  Cluster 1 [Center: (7.98, 3.01)]: 25 members
  Cluster 2 [Center: (5.07, 7.95)]: 25 members

Silhouette Quality Score: 0.7412

Cluster ASCII Map (Symbols: cluster points, 'X': discovered modes):
+--------------------------------------------------+
|                       *                          |
|                      ***                         |
|                     **X**                        |
|                      ***                         |
|                                                  |
|                                                  |
|                                                  |
|                                                  |
|                                                  |
|                                                  |
|                                                  |
|   oo                                   ++        |
|  oooo                                 ++++       |
|  ooXoo                                +++X+      |
|   ooo                                  +++       |
|    o                                    +        |
|                                                  |
|                                                  |
+--------------------------------------------------+
```
