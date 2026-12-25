# Exact Shapley Value Model Explainer

A lightweight, model-agnostic explainability engine implementing exact Shapley values from cooperative game theory in pure Python. It explains individual predictions of arbitrary black-box models with mathematical guarantees.

## What It Does

- **Exact Shapley Attributions**: Computes the exact marginal contribution $\phi_i$ of each feature across all $2^n$ feature subsets weighted by combinatorial probability:
  $$\phi_i(x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \left(v(S \cup \{i\}) - v(S)\right)$$
- **Interventional Conditioning**: Replaces features absent from a coalition with baseline samples drawn from a reference background distribution.
- **Axiomatic Guarantees**:
  - **Efficiency**: Sum of attributions strictly equals the difference between model output $f(x)$ and reference baseline $E[f(X)]$.
  - **Dummy Feature Property**: Features that do not affect the output receive exact attribution $\phi = 0$.
  - **Symmetry & Additivity**.
- **ASCII Waterfall Charts**: Renders text visualizations showing how each feature pushes the score up or down from the baseline.

## How to Run

Requires Python 3.8+ with no external dependencies:

```bash
python main.py
```

## Example Output

```text
======================================================================
APPLICANT A: High Risk Profile Explanations
======================================================================
Expected Base Value E[f(X)]: +49.199
----------------------------------------------------------------------
Feature            Value      Shapley (φ)    Running Total  Direction
----------------------------------------------------------------------
prior_defaults     1              -16.500           32.699   -------------- (-16.50)
dti_ratio          0.48            -6.426           26.273   ----- (-6.43)
fico_score         620             -4.800           21.473   ---- (-4.80)
income_k           50              -1.748           19.725   - (-1.75)
dummy_token        99              +0.000           19.725   0.00
----------------------------------------------------------------------
Final Prediction f(x):        +19.725
Efficiency Axiom Check:       Σ(φ) = -29.474 == Δ = -29.474 [PASSED]
```
