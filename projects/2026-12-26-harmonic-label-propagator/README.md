# Semi-Supervised Harmonic Label Propagator

A lightweight, pure Python implementation of semi-supervised graph label propagation using harmonic energy minimization (Zhu & Ghahramani, 2002).

When labeled data is scarce but relational graph structure is abundant (e.g., fraud networks, document citation rings, social communities), the harmonic propagator fixes known node labels and diffuses class distributions across weighted edges via Markov random walks until stationary harmonic equilibrium is reached.

## Features

- **Exact Harmonic Formulation**: Enforces Dirichlet boundary conditions where seed labels remain clamped while unlabeled nodes satisfy the Laplace equation.
- **Probabilistic Predictions**: Produces full conditional probability distributions $P(c \mid v)$ per node.
- **Uncertainty & Boundary Detection**: Calculates Shannon entropy across class distributions to reveal boundary/inter-community bridging nodes.
- **Zero External Dependencies**: Built entirely with Python's standard library.

## Quick Start

Run the self-contained demonstration:

```bash
python main.py
```

## Example Output

```text
=================================================================
 Harmonic Label Propagation: Semi-Supervised Node Classifier
=================================================================
Total nodes: 24 | Labeled seeds: 3 | Unlabeled: 21
Seeds provided: {'AI_1': 'AI', 'Bio_1': 'Bio', 'Fin_1': 'Fin'}

Propagation converged in 31 iterations.

Sample Inferred Node Distributions:
Node       True    Pred    Confidence (Distribution)        Entropy
--------------------------------------------------------------------
AI_2       AI      AI      AI:0.96 Bio:0.02 Fin:0.02        0.267
AI_8       AI      AI      AI:0.67 Bio:0.05 Fin:0.28        1.096
Bio_3      Bio     Bio     AI:0.03 Bio:0.95 Fin:0.02        0.312
Bio_8      Bio     Bio     AI:0.06 Bio:0.66 Fin:0.28        1.134
Fin_2      Fin     Fin     AI:0.02 Bio:0.02 Fin:0.96        0.254
Fin_7      Fin     Fin     AI:0.08 Bio:0.31 Fin:0.61        1.246
--------------------------------------------------------------------
Test Accuracy on unannotated nodes: 21/21 (100.0%)

Detected Community Bridge Nodes (Highest Uncertainty):
  Node Fin_7 (True: Fin): Entropy = 1.2462 bits (boundary connector)
  Node Bio_8 (True: Bio): Entropy = 1.1341 bits (boundary connector)
  Node AI_8 (True: AI): Entropy = 1.0957 bits (boundary connector)
=================================================================
```
