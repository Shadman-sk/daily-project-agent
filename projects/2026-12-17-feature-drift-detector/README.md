# Feature Drift Detector (PSI)

A lightweight, zero-dependency statistical tool for detecting data and covariate drift in machine learning production systems using the **Population Stability Index (PSI)**.

## What It Does

In machine learning pipelines, production data distributions naturally shift over time (covariate shift), causing model performance to degrade silently. 

This tool:
- Ingests reference/training data records and learns distribution profiles:
  - For **numerical features**: derives dynamic quantile bin partitions.
  - For **categorical features**: tracks category priors with fallback bucket aggregation.
- Computes the symmetric Population Stability Index (PSI) against incoming operational batches:
  - `PSI < 0.10`: No significant distribution change.
  - `0.10 <= PSI < 0.25`: Moderate drift (warning; schedule retraining).
  - `PSI >= 0.25`: Significant drift (action required; model predictions unreliable).

## How to Run

Requires Python 3.8+ and standard library only.

```bash
python main.py
```

## Example Output

```text
==================================================
Batch 1: Stable Production Traffic
==================================================
age             | PSI: 0.0075 | Status: NO DRIFT
income          | PSI: 0.0121 | Status: NO DRIFT
employment      | PSI: 0.0019 | Status: NO DRIFT

==================================================
Batch 2: Covariate Shift Traffic
==================================================
age             | PSI: 1.7642 | Status: SIGNIFICANT
income          | PSI: 0.8871 | Status: SIGNIFICANT
employment      | PSI: 0.3546 | Status: SIGNIFICANT
```
