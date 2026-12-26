# Random Projection Forest (Approximate Nearest Neighbors)

A clean, zero-dependency Python implementation of an Approximate Nearest Neighbor (ANN) index built using random projection trees, the core algorithmic mechanism behind Spotify's Annoy vector search library.

## How It Works

1. **Random Hyperplane Bisection**: Each tree recursively splits the embedding space using hyperplanes equidistant between two randomly chosen data points until each leaf contains at most `max_leaf_size` points.
2. **Forest Ensemble**: Because a single tree may split true neighbors across an arbitrary boundary, an ensemble of multiple trees is constructed with independent random cuts.
3. **Candidate Pooling & Exact Scoring**: When querying a vector, the tree is traversed in $O(\text{depth})$ time to locate its leaf. The union of candidates across all trees is gathered, and exact Euclidean distances are computed only on this restricted candidate pool.

## Running the Project

No third-party packages or API keys are required. Run directly with Python 3.8+:

```bash
python main.py
```

## Example Output

```text
Dataset: 1000 vectors of dimension 16

ANN Benchmark (Top-5):
  Average Recall@5: 96.80%
  Average candidates inspected: 98.4 / 1000 (90.2% pruned)

Sample Query Comparison:
  Rank | RP-Forest (ID, Dist) | Exact Brute-Force (ID, Dist)
  -----+----------------------+----------------------------
    1  |  ID  274 ( 1.832)     |  ID  274 ( 1.832)
    2  |  ID  712 ( 2.105)     |  ID  712 ( 2.105)
    3  |  ID  488 ( 2.214)     |  ID  488 ( 2.214)
    4  |  ID  901 ( 2.391)     |  ID  901 ( 2.391)
    5  |  ID  105 ( 2.502)     |  ID  105 ( 2.502)
```
