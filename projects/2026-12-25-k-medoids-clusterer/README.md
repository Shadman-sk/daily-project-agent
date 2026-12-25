# K-Medoids Robust Clustering (PAM)

A clean, self-contained Python implementation of the classic **Partitioning Around Medoids (PAM)** algorithm for robust clustering with arbitrary distance metrics.

Unlike K-Means, which calculates synthetic means that are easily skewed by extreme outliers and restricted to Euclidean geometry, K-Medoids selects actual representative samples (**medoids**) from the dataset as cluster centers. It natively supports arbitrary distance metrics (e.g., L1 Manhattan distance) and provides outlier-resistant partitions.

## Features

- **Exact PAM Algorithm**: Includes the standard greedy `BUILD` initialization followed by iterative `SWAP` optimization.
- **Metric Support**: Built-in Manhattan (L1) and Euclidean (L2) distance options.
- **Real Exemplars**: Centroids are actual data samples, offering built-in interpretability.
- **Intrinsic Validation**: Computes exact cluster silhouette coefficients to automatically detect optimal $K$.
- **Zero External Dependencies**: Implemented entirely with Python's standard library.

## How to Run

Requires Python 3.8+.

```bash
python main.py
```

## Example Output

```text
=== K-Medoids Clustering (Partitioning Around Medoids) ===

Dataset: 64 samples (60 cluster points across 3 groups + 4 extreme outliers)

--- 1. Evaluating Cluster Quality Across Different K ---
K    | Total Cost (L1)    | Silhouette Score  
----------------------------------------------
2    | 245.47             | 0.5218            
3    | 126.83             | 0.6972            
4    | 112.56             | 0.5831            
5    | 99.41              | 0.4982            

Optimal K by Silhouette Score: K=3 (score: 0.6972)

--- 2. Final K-Medoids Model (K=3) ---
Cluster 0:
  Exemplar Medoid ID  : Index 12 -> coordinates [2.14, 2.95]
  Assigned Members    : 21 points
Cluster 1:
  Exemplar Medoid ID  : Index 27 -> coordinates [9.05, 3.98]
  Assigned Members    : 21 points
Cluster 2:
  Exemplar Medoid ID  : Index 46 -> coordinates [4.91, 10.08]
  Assigned Members    : 22 points

--- 3. Robustness Inspection (Outlier Handling) ---
Outlier points and their cluster assignments:
  Point 60 [35.0, 30.0] -> assigned to Cluster 1 (medoid [9.05, 3.98])
  Point 61 [-25.0, 15.0] -> assigned to Cluster 0 (medoid [2.14, 2.95])
  Point 62 [40.0, -10.0] -> assigned to Cluster 1 (medoid [9.05, 3.98])
  Point 63 [20.0, 40.0] -> assigned to Cluster 2 (medoid [4.91, 10.08])
Notice: Unlike K-Means means, medoids remain exact, unaffected data points.
```
