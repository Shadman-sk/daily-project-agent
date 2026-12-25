# Bayesian Variable Elimination Engine

A lightweight, self-contained exact inference engine for discrete Bayesian networks using the **Variable Elimination** algorithm.

## What It Does

Exact probabilistic inference in Bayesian networks enables updating beliefs given partial or noisy observations (evidence). This project implements the core building blocks from first principles:

1. **Factor Representations**: Potential tables mapping joint variable states to real-valued potentials.
2. **Evidence Conditioning**: Restricting factor potentials to rows compatible with observed variables.
3. **Factor Multiplication**: Joining distributions over overlapping variable domains.
4. **Marginalization (Summing Out)**: Eliminating unobserved nuisance variables by integrating over their discrete support.
5. **Posterior Normalization**: Converting unnormalized factors into exact conditional probability distributions.

It demonstrates essential Bayesian reasoning properties, including **diagnostic updating**, **inter-causal reasoning**, and the **explaining-away phenomenon** (where confirming one cause reduces belief in an alternative cause).

## Running the Project

No third-party packages or external dependencies required; only the Python standard library is used.

```bash
python main.py
```

## Example Output

```
=== Bayesian Network Variable Elimination Engine ===

1. Prior P(Covid=1):                          0.0300
2. Diagnostic P(Covid=1 | Fever=1):            0.3129
3. Specific P(Covid=1 | Fever=1, TasteLoss=1):  0.9385
4. Explaining Away P(Covid=1 | Fever=1, Flu=1): 0.0344
5. Inter-disease P(Flu=1 | LossOfTaste=1):     0.0600
```
