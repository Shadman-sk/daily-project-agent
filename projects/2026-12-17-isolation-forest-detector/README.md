# Isolation Forest Anomaly Detector

A lightweight, dependency-free implementation of the **Isolation Forest** unsupervised anomaly detection algorithm in pure Python.

## Overview

Isolation Forest exploits two quantitative properties of anomalies:
1. They are few in number.
2. They possess attribute-values that are divergent from normal instances.

By randomly partitioning feature space, anomalous points are isolated near the root of recursive binary partition trees, resulting in noticeably shorter average path lengths. Scores are computed against the expected binary search tree depth normalization factor $c(n)$.

- Scores near **1.0** indicate clear anomalies.
- Scores below **0.5** indicate normal instances.
- Scores around **0.5** indicate lack of distinct anomaly signature across the dataset.

## Features

- **Pure Standard Library**: No NumPy or Scikit-Learn dependencies required.
- **Subsampling & Depth Limiting**: Automatically scales partition tree limits according to sample sizing.
- **Interpretable Scores**: Directly exposes normalized isolation scores and configurable classification thresholds.

## How to Run

```bash
python main.py
```

## Example Output

```text
Training Isolation Forest on 124 samples (120 inliers + 4 synthetic outliers)...

Sample Description   | Coordinates      | Score    | Status
----------------------------------------------------------
Dense Inlier A       | ( 10.1,   9.8)   | 0.3842   | INLIER
Dense Inlier B       | ( 11.2,  10.5)   | 0.3951   | INLIER
Mild Edge Point      | ( 13.8,  13.5)   | 0.5218   | INLIER
Extreme Outlier 1    | ( 25.0,  25.0)   | 0.7302   | ANOMALY
Extreme Outlier 2    | (  0.0,   0.0)   | 0.7188   | ANOMALY
Remote Outlier 3     | (-12.0,  40.0)   | 0.7410   | ANOMALY
```
