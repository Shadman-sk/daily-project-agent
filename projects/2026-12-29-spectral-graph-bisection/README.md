# Spectral Graph Bisection via Fiedler Vector

A zero-dependency Python implementation of spectral graph partitioning using the **Fiedler vector** (the eigenvector associated with the second-smallest eigenvalue $\lambda_2$ of the unnormalized graph Laplacian $L = D - A$).

## Overview

Graph bisection aims to divide a graph into two disjoint subgraphs while minimizing the number of severed edges (cut size) relative to cluster volume. This project implements:

1. **Unnormalized Graph Laplacian** ($L = D - A$):
   - $\lambda_1 = 0$ corresponds to the trivial constant eigenvector $\mathbf{1}$.
   - $\lambda_2$ (Algebraic Connectivity) measures how well connected the graph is.
2. **Shifted Deflated Power Iteration**:
   - Defines $B = \mu I - L$ where $\mu \ge 2 \cdot d_{\max} + 1$, shifting eigenvalues such that the smallest Laplacian eigenvalues become dominant.
   - Orthogonalizes against $\mathbf{1}$ at each step to project out the nullspace component without computing expensive matrix inverses.
3. **Spectral 1D Embedding & Bisection**:
   - Maps vertices to continuous 1D coordinates via Fiedler vector entries.
   - Bisects at threshold $0$ or median, provably bounding conductance via Cheeger's inequality $\frac{\lambda_2}{2} \le \phi(G) \le \sqrt{2 \lambda_2 d_{\max}}$.

## Running the Project

No external packages or API keys required. Run directly with Python 3.8+:

```bash
python main.py
```

## Example Output

```text
=== Spectral Graph Bisection Demo ===
Total Vertices: 16 | Total Edges: 24
Algebraic Connectivity (λ₂): 0.2831
Partition Cut Edges: 3
Cut Conductance (φ):  0.1304

--- 1D Spectral Embedding (Fiedler Vector Coordinates) ---
      dev_lead | -0.3421 | [     o                        ] -> Cluster A
     backend_1 | -0.3290 | [      o                       ] -> Cluster A
      database | -0.3184 | [      o                       ] -> Cluster A
     backend_2 | -0.3184 | [      o                       ] -> Cluster A
      frontend | -0.2764 | [        o                     ] -> Cluster A
            qa | -0.2687 | [        o                     ] -> Cluster A
      designer | -0.2641 | [        o                     ] -> Cluster A
        devops | -0.1912 | [           o                  ] -> Cluster A
   product_mgr | +0.0245 | [                o             ] -> Cluster B
        vp_ops | +0.2201 | [                     o        ] -> Cluster B
           ceo | +0.2654 | [                       o      ] -> Cluster B
       finance | +0.3129 | [                         o    ] -> Cluster B
            hr | +0.3142 | [                         o    ] -> Cluster B
      vp_sales | +0.3541 | [                           o  ] -> Cluster B
    sales_rep1 | +0.3785 | [                            o ] -> Cluster B
    sales_rep2 | +0.3785 | [                            o ] -> Cluster B

--- Resulting Partitions ---
Cluster A (8 nodes): ['backend_1', 'backend_2', 'database', 'designer', 'dev_lead', 'devops', 'frontend', 'qa']
Cluster B (8 nodes): ['ceo', 'finance', 'hr', 'product_mgr', 'sales_rep1', 'sales_rep2', 'vp_ops', 'vp_sales']
```
