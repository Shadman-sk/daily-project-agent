# Non-negative Matrix Factorization (NMF)

A self-contained Python implementation of Non-negative Matrix Factorization using the classic Lee-Seung multiplicative update algorithm for Frobenius reconstruction loss.

## Overview

Given an $n \times m$ non-negative data matrix $V$, NMF approximates $V \approx W \cdot H$, where:
- $W$ ($n \times k$) contains the lower-dimensional representations (e.g., document weights per topic).
- $H$ ($k \times m$) contains the non-negative basis vectors (e.g., topic word distributions).

Unlike SVD or PCA, non-negativity constraints ensure additive, parts-based decompositions that are directly interpretable without negative coefficients.

### Multiplicative Update Rules
- $H \leftarrow H \odot \frac{W^T V}{W^T W H + \epsilon}$
- $W \leftarrow W \odot \frac{V H^T}{W H H^T + \epsilon}$

## Features

- Pure Python standard library implementation (no `numpy` or `scikit-learn` required).
- Configurable number of latent components, convergence tolerances, and random seed.
- Complete Bag-of-Words topic modeling demo demonstrating unsupervised clustering.

## How to Run

```bash
python main.py
```

## Example Output

```text
Dataset: 6 documents across 16 distinct vocabulary terms.
Converged with Frobenius Reconstruction Error: 1.0540

--- Top Keywords Discovered Per Topic ---
Topic #1: dough (1.57), flour (1.49), baking (1.05), pastry (1.02), bread (0.97)
Topic #2: telescope (2.19), galaxy (1.42), orbit (1.14), stars (1.09), astronomy (0.64)

--- Document Topic Proportions (W matrix) ---
Doc 1 [telescope observatory stars orbit galaxy...] -> Topic 1:  0.0%, Topic 2: 100.0%
Doc 2 [galaxy galaxy stars orbit telescope ast...] -> Topic 1:  0.0%, Topic 2: 100.0%
Doc 3 [baking flour bread oven dough pastry ye...] -> Topic 1: 100.0%, Topic 2:  0.0%
Doc 4 [bread yeast dough flour recipe kitchen ...] -> Topic 1: 100.0%, Topic 2:  0.0%
Doc 5 [planet orbit astronomy stars observator...] -> Topic 1:  0.0%, Topic 2: 100.0%
Doc 6 [pastry recipe oven kitchen flour butter...] -> Topic 1: 100.0%, Topic 2:  0.0%
```
