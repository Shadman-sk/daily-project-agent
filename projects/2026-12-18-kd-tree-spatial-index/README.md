# K-D Tree Spatial Index & Nearest Neighbor Search

A dependency-free, pure Python implementation of a **K-Dimensional Tree (k-d tree)** for fast spatial indexing, $k$-nearest neighbors ($k$-NN) retrieval, and spherical range/radius search across arbitrary dimensions.

## What It Does

- **Recursive Median Splitting**: Automatically constructs a balanced $k$-d tree alternating coordinate axes at each tree level.
- **Branch-and-Bound $k$-NN**: Uses a bounded max-heap to prune subtrees whose hyperplanes cannot contain a point closer than the current $k$-th best candidate.
- **Radius Range Query**: Efficiently locates all data points within a given Euclidean radius $r$ while skipping distant subtrees.
- **Pruning Metrics**: Tracks actual distance computations performed to measure pruning efficiency against exhaustive brute-force search.

## How It Works

1. **Index Build**: Takes an input collection of $d$-dimensional coordinate tuples and payload metadata. At each depth $d$, points are sorted along axis $a = d \pmod k$, and the median is selected as the pivot node.
2. **Nearest Neighbor Traversal**: Descends into the closer child branch first. When unwinding recursion, it checks if the orthogonal distance from the query point to the splitting axis plane is smaller than the current worst distance in the $k$-element heap. If so, it explores the alternative branch; otherwise, the entire branch is pruned.

## How to Run

Requires Python 3.8+ (standard library only):

```bash
python main.py
```

## Example Output

```text
====================================================================
       K-D TREE SPATIAL INDEX & NEAREST NEIGHBOR SEARCH
====================================================================
[*] Building 3D KD-Tree with 500 indexed points...
[*] Query Point: (12.5, -34.2, 48.0)

--- 1. Top 5-Nearest Neighbors ---
Rank  Target Data    Coordinates                  Distance  
------------------------------------------------------------
1     Sensor-074     (16.79, -30.01, 46.12)       6.279     
2     Sensor-039     (7.02, -26.39, 42.13)        11.196    
3     Sensor-208     (20.37, -26.85, 41.77)       12.434    
4     Sensor-402     (7.99, -43.83, 40.54)        12.981    
5     Sensor-182     (21.43, -40.16, 56.63)       13.805    

[+] Accuracy Check vs Brute-Force: PERFECT MATCH
[+] Distance Computations: KD-Tree=41 vs Brute-Force=500
[+] Pruning Speedup: 91.8% search space eliminated

--- 2. Radius Search (Radius = 35.0) ---
[+] Found 16 points within r = 35.0 (evaluated 102 nodes):
Target Data    Coordinates                  Distance  
------------------------------------------------------
Sensor-074     (16.79, -30.01, 46.12)       6.279     
Sensor-039     (7.02, -26.39, 42.13)        11.196    
Sensor-208     (20.37, -26.85, 41.77)       12.434    
Sensor-402     (7.99, -43.83, 40.54)        12.981    
Sensor-182     (21.43, -40.16, 56.63)       13.805    
Sensor-382     (22.84, -23.86, 42.61)       15.541    
... and 10 more.
====================================================================
```
