# Hierarchical Agglomerative Clusterer

A zero-dependency, pure-Python hierarchical agglomerative clustering (HAC) engine. It constructs a dendrogram tree from arbitrary numerical vectors using single, complete, or average linkage criteria, formats the hierarchy into a clean ASCII tree, and cuts the tree to produce discrete flat cluster assignments.

## Features

- **Bottom-Up Clustering**: Aggregates nearest samples and clusters iteratively.
- **Multiple Linkages**: Supports `single`, `complete`, and `average` (UPGMA) distance metrics.
- **ASCII Dendrogram Printer**: Visualizes the nested hierarchy directly in the console without external plotting libraries.
- **Flat Cluster Cutting**: Extracts top-level partitions for any specified cluster count $k$.
- **Zero External Dependencies**: Implemented entirely with Python standard library tools.

## How to Run

No external packages or virtual environment installations are required:

```bash
python main.py
```

## Example Output

```text
============================================================
 Hierarchical Agglomerative Clustering (Linkage: average)   
============================================================

Merge History:
 Step  Cluster A       Cluster B       Distance   Size 
----------------------------------------------------
 1     Bob             Carol           4.12       2    
 2     Alice           David           4.12       2    
 3     Grace           Heidi           5.00       2    
 4     Eve             Frank           5.00       2    
 5     Node_8          Node_9          38.99      4    
 6     Node_11         Node_10         69.31      4    
 7     Node_12         Node_13         69.60      8    

ASCII Dendrogram:
└── [d=69.60, n=8]
    ├── [d=38.99, n=4]
    │   ├── [d=4.12, n=2]
    │   │   ├── Alice
    │   │   └── David
    │   └── [d=4.12, n=2]
    │       ├── Bob
    │       └── Carol
    └── [d=69.31, n=4]
        ├── [d=5.00, n=2]
        │   ├── Eve
        │   └── Frank
        └── [d=5.00, n=2]
            ├── Grace
            └── Heidi

Flat Cluster Partitioning (k = 3):
  Alice    -> Cluster 1  (Income=$15.0k, Spending=39.0)
  Bob      -> Cluster 1  (Income=$16.0k, Spending=81.0)
  Carol    -> Cluster 1  (Income=$17.0k, Spending=77.0)
  David    -> Cluster 1  (Income=$19.0k, Spending=40.0)
  Eve      -> Cluster 2  (Income=$75.0k, Spending=85.0)
  Frank    -> Cluster 2  (Income=$78.0k, Spending=89.0)
  Grace    -> Cluster 3  (Income=$82.0k, Spending=15.0)
  Heidi    -> Cluster 3  (Income=$85.0k, Spending=19.0)
```
