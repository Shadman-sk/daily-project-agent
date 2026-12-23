# Bayesian A/B/n Experiment Evaluator

A zero-dependency Bayesian experimentation engine designed for decision-oriented A/B/n testing. Instead of relying on p-values that are prone to peeking fallacies, this engine calculates exact posterior distribution samples, variant win probabilities, equal-tailed credible intervals, and Expected Loss (Bayesian risk).

## Features

- **Beta-Bernoulli Conjugate Updates**: Uses uniform or custom Beta priors with analytical posterior updates for binomial conversion data.
- **Posterior Monte Carlo Sampling**: Computes joint distribution metrics via vector-free random draws (`random.betavariate`).
- **Expected Loss (Risk)**: Calculates the expected loss in conversion rate if a chosen variant is deployed, providing an actionable stopping criterion.
- **95% Equal-Tailed Credible Intervals**: Directly intuitive probability bounds on true underlying conversion rates.
- **Pure Standard Library**: Fully runnable with standard Python 3.8+ without NumPy or SciPy.

## How to Run

```bash
python main.py
```

## Example Output

```text
Scenario 1: Checkout Flow Experiment (Early Stage - Underpowered)
========================================================================================
                      BAYESIAN A/B/N EXPERIMENT REPORT
========================================================================================
Variant      Impr     Conv    Rate     95% Credible Interval   P(Best)   Exp.Loss   Lift
----------------------------------------------------------------------------------------
Control      2500     120     4.80%    [4.017%,  5.714%]       12.16%     0.6625%   baseline
Variant_A    2500     138     5.52%    [4.685%,  6.486%]       87.84%     0.0769%   +15.00%
----------------------------------------------------------------------------------------
Decision: Inconclusive: Continue running experiment to collect more sample data.

Scenario 2: Checkout Flow Experiment (Mature Stage - Clear Winner)
========================================================================================
                      BAYESIAN A/B/N EXPERIMENT REPORT
========================================================================================
Variant      Impr     Conv    Rate     95% Credible Interval   P(Best)   Exp.Loss   Lift
----------------------------------------------------------------------------------------
Control      15000    720     4.80%    [4.469%,  5.158%]        0.00%     0.9009%   baseline
Variant_A    15000    855     5.70%    [5.337%,  6.079%]      100.00%     0.0001%   +18.75%
Variant_B    15000    735     4.90%    [4.562%,  5.258%]        0.00%     0.8010%   +2.08%
----------------------------------------------------------------------------------------
Decision: Deploy 'Variant_A': Expected loss (0.0001%) is below tolerance risk.
```
