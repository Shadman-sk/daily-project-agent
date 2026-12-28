# Navigable Small World (NSW) Approximate Nearest Neighbor Search

A zero-dependency Python implementation of graph-based approximate nearest neighbor (ANN) search using a **Navigable Small World (NSW)** proximity graph.

## What It Does

Modern vector search engines (e.g., in vector databases and RAG pipelines) use proximity graphs to find the nearest vectors to a query in sub-linear time. The NSW algorithm constructs a network exhibiting the small-world phenomenon:

1. **Incremental Insertion**: Nodes inserted early form long-range "highway" connections across the space. Nodes inserted later provide local high-density clustering.
2. **Greedy Routing**: Searches begin at an entry point and navigate greedily toward neighbors closest to the query vector using a bounded priority beam (`ef_search`).
3. **Sub-linear Search**: Achieves high recall while evaluating only a small fraction of total vectors compared to exhaustive brute-force search.

## Running the Project

No third-party dependencies required. Run directly with Python 3.10+:

```bash
python main.py
```

## Example Output

```text
[1/3] Building NSW index with 500 vectors in 16 dimensions...
  Index constructed. Avg node degree: 11.9

[2/3] Evaluating search accuracy against exact brute-force over 30 test queries...
  Average Recall@5: 97.33%
  Avg distance evaluations per query: 62.4 / 500 (12.5% of brute force)

[3/3] Detailed inspection of a single query:
  Rank | Exact (ID, Dist)       | NSW-ANN (ID, Dist)     | Match
  ----------------------------------------------------------
     1 | Node 142 (3.1120)     | Node 142 (3.1120)     | MATCH
     2 | Node 389 (3.2451)     | Node 389 (3.2451)     | MATCH
     3 | Node  77 (3.3084)     | Node  77 (3.3084)     | MATCH
     4 | Node 205 (3.4019)     | Node 205 (3.4019)     | MATCH
     5 | Node 491 (3.4883)     | Node 491 (3.4883)     | MATCH
```
