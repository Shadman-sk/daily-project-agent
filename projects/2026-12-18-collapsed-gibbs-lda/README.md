# Collapsed Gibbs Latent Dirichlet Allocation (LDA)

A clean, self-contained implementation of Latent Dirichlet Allocation (LDA) topic modeling via **Collapsed Gibbs Sampling** in pure Python.

## Overview

LDA models text collections as generative mixtures:
- Each **document** is a mixture over a set of latent topics: $\theta_d \sim \text{Dirichlet}(\alpha)$.
- Each **topic** is a mixture over vocabulary words: $\phi_k \sim \text{Dirichlet}(\beta)$.
- **Collapsed Gibbs Sampling** integrates out $\theta$ and $\phi$, iteratively re-sampling the topic assignment $z_i$ for each token conditioned on all other assignments.

## Features

- Zero external dependencies (only Python's `random` and `collections`).
- Full Gibbs sampling loop with analytical conditional Dirichlet-multinomial conjugate updates.
- Extracts top descriptive vocabulary per topic with posterior probabilities.
- Estimates continuous mixed-membership document-topic profiles.

## Running the Demo

```bash
python main.py
```

## Example Output

```
=== Collapsed Gibbs Latent Dirichlet Allocation (LDA) ===

--- Discovered Topics (Top Words) ---
Topic 0: pasta (17.5%), recipe (17.5%), tomato (10.0%), garlic (10.0%)
Topic 1: python (16.2%), algorithm (10.1%), code (10.1%), compiler (5.1%)
Topic 2: galaxy (16.8%), stars (14.2%), planet (11.5%), telescope (11.5%)

--- Document Topic Proportions ---
Doc 0 ['telescope orbit planet stars galaxy cosmos pl...']:
  -> Topic 0:  3.0% | Topic 1:  3.0% | Topic 2: 94.0%
Doc 1 ['galaxy stars cosmos galaxy telescope planet st...']:
  -> Topic 0:  3.3% | Topic 1:  3.3% | Topic 2: 93.3%
Doc 2 ['pasta recipe garlic tomato sauce chef bake ol...']:
  -> Topic 0: 94.5% | Topic 1:  2.7% | Topic 2:  2.7%
Doc 3 ['sauce tomato pasta recipe olive chef garlic b...']:
  -> Topic 0: 94.5% | Topic 1:  2.7% | Topic 2:  2.7%
Doc 4 ['compiler code python algorithm bug function s...']:
  -> Topic 0:  3.0% | Topic 1: 94.0% | Topic 2:  3.0%
Doc 5 ['python code algorithm models planet orbit an...']:
  -> Topic 0:  2.7% | Topic 1: 39.4% | Topic 2: 57.8%

Verification:
* Docs 0-1 heavily favor Astronomy topic (94.0%).
* Docs 2-3 heavily favor Cooking topic (94.5%).
* Doc 5 successfully splits density across both Astronomy and Software topics.
```
