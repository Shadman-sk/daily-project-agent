# BM25 Ranked Search Engine

A self-contained, dependency-free implementation of the **Okapi BM25** probabilistic relevance algorithm from scratch in Python.

## What It Does

- **Inverted Indexing**: In-memory inverted index tracking term frequencies, document frequencies, and document lengths.
- **Okapi BM25 Ranking**: Computes query-document relevance scores incorporating term saturation (`k1`) and document length normalization (`b`).
- **Contextual Snippets**: Automatically selects the sentence with the highest concentration of query terms and highlights matched keywords.
- **Zero Dependencies**: Implemented entirely with Python standard library modules (`math`, `re`, `collections`).

## How to Run

```bash
python main.py
```

## Example Output

```text
Indexing 5 documents...

--- Running BM25 Search Queries ---

Query: 'transformer self-attention mechanism'
  1. [1.4688] Attention and Transformers (ID: doc1)
     Snippet: "The [transformer] model relies on multi-head [self-attention] mechanisms to capture dependencies between tokens without recurring sequence steps."

Query: 'database cache lookup queries'
  1. [1.4018] Cache Eviction Algorithms (ID: doc4)
     Snippet: "When [cache] hits increase, overall [database] query throughput rises substantially."
  2. [1.2588] Database Indexing Strategies (ID: doc3)
     Snippet: "B-tree and LSM-tree indexes accelerate search [queries] in relational and key-value databases."

Query: 'adaptive learning rate gradient'
  1. [1.5303] Gradient Descent Optimization (ID: doc2)
     Snippet: "Optimizers like Adam combine momentum and [adaptive] [learning] rates to escape saddle points."
  2. [0.3547] Cache Eviction Algorithms (ID: doc4)
     Snippet: "Least Recently Used and [Adaptive] Replacement Cache ensure memory efficiency."
```
