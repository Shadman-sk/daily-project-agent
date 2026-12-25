# Affinity Propagation Clustering Engine

A clean, self-contained Python implementation of **Affinity Propagation** (Frey & Dueck, *Science* 2007) using only the standard library.

## What It Does

Traditional clustering algorithms like K-Means or K-Medoids require pre-specifying the number of clusters $k$ and are sensitive to initial centroid selection. Affinity Propagation removes both requirements:

1. **Message Passing**: Iteratively updates two real-valued message matrices between data points:
   - **Responsibility $r(i, k)$**: Quantifies how well-suited point $k$ is to serve as the exemplar for point $i$.
   - **Availability $a(i, k)$**: Reflects how appropriate it would be for point $i$ to choose point $k$ as its exemplar based on evidence from other points.
2. **Exemplar Selection**: Data points itself are selected as cluster representatives (exemplars), ensuring cluster centers are real observations.
3. **Automatic $k$ Discovery**: The number of clusters emerges naturally from the dataset geometry and preference threshold.

## How to Run

Requires Python 3.8+ with no external packages:

```bash
python main.py
```

## Example Output

```text
Dataset size: 18 samples across 3 true groupings.
Fitting Affinity Propagation (damping=0.75)...

Converged in 28 iterations.
Identified 3 clusters automatically (no k specified).
Exemplar Data Points (Representative Samples):
  Cluster 0: Index  2 -> [2.008, 1.942] (6 members)
  Cluster 1: Index  7 -> [7.962, 2.138] (6 members)
  Cluster 2: Index 14 -> [4.981, 7.915] (6 members)

Inference on new query points:
  Query [2.2, 2.1] -> Assigned to Cluster 0 (Exemplar: [2.008, 1.942])
  Query [7.9, 1.8] -> Assigned to Cluster 1 (Exemplar: [7.962, 2.138])
  Query [5.1, 7.9] -> Assigned to Cluster 2 (Exemplar: [4.981, 7.915])
```
