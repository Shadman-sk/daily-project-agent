# MinHash LSH Near-Duplicate Text Deduplicator

A zero-dependency Python implementation of **MinHash** signatures paired with **Banded Locality-Sensitive Hashing (LSH)** for sub-quadratic ($O(N)$ expected candidate checks) text deduplication and fuzzy document grouping.

## What It Does

- **K-Shingling**: Deconstructs raw text into sliding word $k$-grams.
- **MinHash Signatures**: Uses a family of universal hash functions $(a \cdot x + b) \pmod p$ to compress arbitrarily large sets into fixed-size signature vectors that preserve Jaccard similarity.
- **Banded LSH**: Divides the signature matrix into $b$ bands of $r$ rows. Documents colliding in any band become candidate pairs, effectively bypassing exhaustive $O(N^2)$ pairwise comparisons.
- **Duplicate Clustering**: Connects candidate matches that satisfy a configurable Jaccard threshold into cohesive duplicate groups (connected components).

## How to Run

Standard library only (Python 3.9+). No external dependencies needed:

```bash
python main.py
```

## Example Output

```text
Indexing corpus...
Total documents indexed: 6

--- Candidate Duplicate Pair Analysis ---
doc_1 <-> doc_2:
  Exact Jaccard : 1.000
  MinHash Est.  : 1.000
  Match verdict : NEAR-DUPLICATE
doc_1 <-> doc_3:
  Exact Jaccard : 0.625
  MinHash Est.  : 0.641
  Match verdict : NEAR-DUPLICATE
doc_2 <-> doc_3:
  Exact Jaccard : 0.625
  MinHash Est.  : 0.641
  Match verdict : NEAR-DUPLICATE
doc_4 <-> doc_5:
  Exact Jaccard : 0.636
  MinHash Est.  : 0.672
  Match verdict : NEAR-DUPLICATE

--- Duplicate Clusters (Threshold >= 0.45) ---
Cluster 1: ['doc_1', 'doc_2', 'doc_3']
  - [doc_1]: Machine learning models require substantial high quality training data for generalization.
  - [doc_2]: Machine learning models require substantial high quality training data for generalization!
  - [doc_3]: Deep learning models require substantial high quality training data for fast generalization.
Cluster 2: ['doc_4', 'doc_5']
  - [doc_4]: The quick brown fox jumps gracefully over the lazy sleeping dog near the riverbank.
  - [doc_5]: The quick brown fox jumps quickly over the lazy sleeping dog near the sunny riverbank.
```
