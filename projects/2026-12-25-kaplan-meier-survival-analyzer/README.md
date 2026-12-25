# Kaplan-Meier Survival Analyzer with Log-Rank Hypothesis Test

A lightweight, self-contained Python toolkit for non-parametric time-to-event (survival) analysis and cohort comparison. Designed for customer retention analysis, clinical research, hardware reliability, and churn modeling without external dependencies.

## Features

- **Kaplan-Meier Estimator**: Calculates step-function survival probabilities $S(t) = \prod_{t_i \le t} (1 - d_i / n_i)$ accounting for right-censored data.
- **Greenwood's Confidence Intervals**: Computes 95% confidence bands using standard variance estimation.
- **Nelson-Aalen Cumulative Hazard**: Tracks instantaneous failure pressure over time.
- **Two-Sample Log-Rank Test**: Evaluates whether observed hazard rate differences between cohorts are statistically significant (Mantel-Haenszel $\chi^2$ test).
- **Zero External Dependencies**: Pure Python standard library (`math`, `collections`, `dataclasses`).

## How to Run

```bash
python main.py
```

## Example Output

```text
====================================================================
  Kaplan-Meier Survival Analyzer & Log-Rank Cohort Comparison
====================================================================

[Cohort A - Standard Onboarding Timeline]
Time (d) | At Risk | Events | Censored |   S(t) |          95% CI
--------------------------------------------------------------------
      14 |      15 |      1 |        0 |   0.93 |    [0.81, 1.00]
      21 |      14 |      1 |        0 |   0.87 |    [0.70, 1.00]
      28 |      13 |      1 |        0 |   0.80 |    [0.60, 1.00]
      35 |      12 |      0 |        1 |   0.80 |    [0.60, 1.00]
      42 |      11 |      1 |        0 |   0.73 |    [0.50, 0.95]
      49 |      10 |      1 |        0 |   0.65 |    [0.42, 0.89]
      60 |       9 |      1 |        1 |   0.58 |    [0.34, 0.82]

Median Survival Time - Cohort A: 75 days
Median B: Not reached (> 180 days)

[Milestone Survival Probability S(t)]
  Day |   Cohort A (Std) |  Cohort B (Concierge) | Difference
------------------------------------------------------------
   30 |            80.0% |                 93.3% |     +13.3%
   60 |            58.0% |                 86.7% |     +28.7%
   90 |            41.4% |                 79.5% |     +38.0%
  120 |            29.6% |                 70.6% |     +41.1%
  180 |            14.8% |                 47.1% |     +32.3%

[Log-Rank Hypothesis Test]
  Observed events (Cohort A): 9
  Expected events (Cohort A): 5.17
  Chi-Square Statistic:       5.5142
  P-value:                    1.8860e-02
  Conclusion:                 Statistically significant (p < 0.05)
```
