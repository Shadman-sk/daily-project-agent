# Isotonic Probability Calibrator

A zero-dependency, self-contained implementation of **Isotonic Regression** using the **Pool-Adjacent-Violators Algorithm (PAVA)** for calibrating modern machine learning classifier probabilities.

Modern classifiers (deep networks, gradient-boosted trees, SVMs) often output overconfident scores that do not reflect true empirical probabilities. This project calibrates raw outputs non-parametrically while strictly preserving monotonic ordering, evaluates **Expected Calibration Error (ECE)** and **Brier Score**, and renders ASCII reliability diagrams.

---

## How It Works

1. **Pool-Adjacent-Violators Algorithm (PAVA)**:
   - Sorts `(score, label)` pairs by score.
   - Maintains weighted empirical averages in consecutive blocks.
   - When monotonicity is violated ($y_{k} > y_{k+1}$), adjacent blocks are pooled together and backtracked until the entire sequence is non-decreasing.
2. **Inference**:
   - Maps unseen test scores via $O(\log K)$ binary search lookup across monotonic step thresholds.
3. **Metrics & Diagnostics**:
   - **ECE (Expected Calibration Error)**: Quantifies the gap between predicted confidence and observed empirical accuracy across bins.
   - **Brier Score**: Mean squared error between predicted probabilities and binary outcomes.
   - **ASCII Reliability Diagram**: Visualizes calibration gaps (`+` overconfident, `-` underconfident).

---

## Quickstart

Run with standard Python 3 (no third-party packages required):

```bash
python main.py
```

---

## Example Output

```text
Simulating overconfident binary classifier predictions...

=== UNRELIABLE / OVERCONFIDENT (Test Set) ===
 Bin Range  | Count |  Conf  |  Acc   | Calibration Gap (|Conf - Acc|)
--------------------------------------------------------------------
 [0.0, 0.1) |   230 |  0.016 |  0.070 | -0.054 #
 [0.1, 0.2) |    43 |  0.144 |  0.279 | -0.135 ###
 [0.2, 0.3) |    40 |  0.244 |  0.375 | -0.131 ###
 [0.3, 0.4) |    29 |  0.354 |  0.414 | -0.060 #
 [0.4, 0.5) |    34 |  0.449 |  0.412 | +0.038 #
 [0.5, 0.6) |    30 |  0.556 |  0.567 | -0.011 
 [0.6, 0.7) |    31 |  0.648 |  0.677 | -0.029 #
 [0.7, 0.8) |    39 |  0.757 |  0.744 | +0.013 
 [0.8, 0.9) |    47 |  0.852 |  0.681 | +0.171 ####
 [0.9, 1.0) |   277 |  0.983 |  0.906 | +0.077 ##

=== CALIBRATED VIA PAVA (Test Set) ===
 Bin Range  | Count |  Conf  |  Acc   | Calibration Gap (|Conf - Acc|)
--------------------------------------------------------------------
 [0.0, 0.1) |   196 |  0.057 |  0.061 | -0.005 
 [0.1, 0.2) |    57 |  0.139 |  0.140 | -0.002 
 [0.2, 0.3) |    48 |  0.252 |  0.250 | +0.002 
 [0.3, 0.4) |    48 |  0.362 |  0.375 | -0.013 
 [0.4, 0.5) |    53 |  0.457 |  0.472 | -0.014 
 [0.5, 0.6) |    39 |  0.540 |  0.538 | +0.001 
 [0.6, 0.7) |    45 |  0.646 |  0.667 | -0.020 
 [0.7, 0.8) |    52 |  0.740 |  0.731 | +0.009 
 [0.8, 0.9) |    64 |  0.849 |  0.844 | +0.005 
 [0.9, 1.0) |   198 |  0.932 |  0.924 | +0.008 

=== Calibration Summary (Held-out Test Set) ===
  Expected Calibration Error (ECE): 0.0818 -> 0.0086 (-89.5%)
  Brier Score (Mean Squared Error): 0.1245 -> 0.1171 (-5.9%)
  Unique step segments learned:     22
```
