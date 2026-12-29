# Personalized PageRank & Random Walk with Restart

An implementation of Personalized PageRank (PPR), also known as Random Walk with Restart (RWR), written in pure Python with no external dependencies.

## Overview

While standard PageRank identifies overall structural importance across an entire graph, Personalized PageRank biases the random surfer to restart back at specific seed nodes rather than any node uniformly. This models proximity and relevance relative to a specific entity or query.

Personalized PageRank forms the backbone of modern graph recommendations (e.g., Twitter's *Who to Follow*, Pinterest's *Pixie*, knowledge graph search, and link prediction).

### Mathematics

Given teleportation parameter $\alpha = 1 - d$ (where $d$ is damping, typically 0.85) and seed distribution $\mathbf{v}$:

$$\mathbf{r}^{(t+1)} = d \mathbf{r}^{(t)} \mathbf{P} + (1 - d + d \cdot m_{\text{dangling}}) \mathbf{v}$$

where $\mathbf{P}$ is the row-stochastic transition matrix and $m_{\text{dangling}}$ aggregates probability mass from sink nodes (nodes without out-edges) to strictly conserve total probability mass.

## Features

- **Zero External Dependencies**: Pure Python standard library.
- **Dangling Node Conservation**: Handles dead-ends and sinks without probability leakage.
- **Weighted & Directed Support**: Graph edges support directionality and custom edge weights.
- **Versatile Queries**: Computes global PageRank, single-seed queries, or weighted multi-seed distributions.

## How to Run

```bash
python main.py
```

## Example Output

```text
==============================================================
1. GLOBAL PAGERANK (Overall Graph Authority)
==============================================================
  PyTorch                Score: 0.16117
  FastAPI                Score: 0.14150
  repo:dashboard         Score: 0.13401
  Carol                  Score: 0.12513
  repo:inference-api     Score: 0.11306
  React                  Score: 0.08865

==============================================================
2. PERSONALIZED PAGERANK: Seeded at 'Alice' (ML Focus)
==============================================================
  PyTorch                Relevance: 0.28543
  repo:transformer       Relevance: 0.21992
  Python                 Relevance: 0.07599
  repo:inference-api     Relevance: 0.04639
  Carol                  Relevance: 0.03051

==============================================================
3. PERSONALIZED PAGERANK: Seeded at 'Bob' (Frontend Focus)
==============================================================
  React                  Relevance: 0.30138
  repo:dashboard         Relevance: 0.23126
  TypeScript             Relevance: 0.06584
  Dave                   Relevance: 0.04360
  FastAPI                Relevance: 0.02102

==============================================================
4. COLLABORATOR RECOMMENDATION FOR ALICE (People only)
==============================================================
  Carol                  Affiliation Score: 0.03051
  Dave                   Affiliation Score: 0.00767
  Bob                    Affiliation Score: 0.00318
```
