# Propensity Score Matcher

A lightweight, self-contained causal inference engine implementing **Propensity Score Matching (PSM)** with caliper constraints and covariate balance diagnostics.

## What It Does
In observational studies, treatment assignment is confounded: units receiving treatment systematically differ from untreated controls (e.g., higher income individuals are more likely to adopt a product). A naive difference in mean outcomes leads to severe selection bias.

This project:
1. **Estimates Propensity Scores**: Fits an L2-regularized logistic regression $e(X) = P(T=1 \mid X)$ via gradient descent.
2. **Nearest-Neighbor Caliper Matching**: Matches treated units to controls on the logit scale within a fraction of the logit standard deviation (caliper), mitigating interpolation bias.
3. **Covariate Balance Checking**: Computes Standardized Mean Differences (SMD) before and after matching to verify confounding removal (target $\text{SMD} < 0.1$).
4. **Causal Effect Estimation**: Calculates the Average Treatment Effect on the Treated (ATT) and compares it with naive estimates.

## Running the Project

Requires Python 3.8+ and no third-party dependencies.

```bash
python main.py
```

## Example Output

```text
=== Propensity Score Matching for Causal Inference ===

Sample Sizes: 284 treated, 316 control | Matched Pairs: 257
------------------------------------------------------------
Covariate      | Pre-Match SMD  | Post-Match SMD | Balance
------------------------------------------------------------
age            |         0.4688 |         0.0483 | PASSED
income         |         0.7067 |         0.0571 | PASSED
health_risk    |         0.4182 |         0.0392 | PASSED
------------------------------------------------------------

Ground Truth Treatment Effect (ATE):  5.0000
Naive Observational Estimate:         10.5925 (bias: +5.5925)
Propensity Score Matched ATT:         5.1764 (bias: +0.1764)
Confounding Bias Reduction:           96.8%
```
