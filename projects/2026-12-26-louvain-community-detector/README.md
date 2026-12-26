# Louvain Community Detector

An implementation of the **Louvain Method** for community detection in undirected, weighted networks, written in clean Python using only standard library modules.

## Overview

The Louvain algorithm is a heuristic method that extracts community structures from large networks by optimizing the **Newman-Girvan Modularity** ($Q$):

$$Q = \frac{1}{2m} \sum_{i,j} \left[ A_{ij} - \frac{k_i k_j}{2m} \right] \delta(c_i, c_j)$$

where:
- $A_{ij}$ is the edge weight between nodes $i$ and $j$.
- $k_i$ is the degree of node $i$.
- $m$ is the total weight of all edges in the network.
- $\delta(c_i, c_j) = 1$ if nodes $i$ and $j$ share the same community, else $0$.

### Two Repeating Phases:
1. **Local Modularity Optimization**: Each node is iteratively moved into a neighboring community that maximizes the local modularity gain $\Delta Q$.
2. **Network Aggregation**: Communities found in Phase 1 are compressed into super-nodes (preserving self-loops and inter-community edge sums) to create a coarse-grained graph.

Phases 1 and 2 repeat hierarchically until no further modularity gain can be achieved.

## Features

- Pure Python standard library (`collections`, `typing`).
- Supports arbitrary edge weights and self-loops generated during multi-level aggregation.
- Computes exact Newman-Girvan modularity scores.
- Fast convergence on sparse and clustered graphs.

## Running the Demo

```bash
python main.py
```

## Example Output

```text
=================================================================
LOUVAIN MODULARITY COMMUNITY DETECTION DEMO
=================================================================
Total Nodes: 15 | Total Edges: 33
Global Modularity (Q): 0.6083 (strong community structure > 0.3)

Detected Communities:
-----------------------------------------------------------------
  Community 0 (size  5): Nodes [0, 1, 2, 3, 4]
  Community 1 (size  5): Nodes [5, 6, 7, 8, 9]
  Community 2 (size  5): Nodes [10, 11, 12, 13, 14]

Node Assignment Sample:
  Node ID  | Assigned Community
  ------------------------------
       0   |       0
       1   |       0
       2   |       0
       3   |       0
       4   |       0
       5   |       1
       6   |       1
       7   |       1
    ...
=================================================================
```
