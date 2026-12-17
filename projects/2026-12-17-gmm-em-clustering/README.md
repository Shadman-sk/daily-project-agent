# Gaussian Mixture Model with Expectation-Maximization (1D)

A lightweight, dependency-free implementation of a 1D Gaussian Mixture Model (GMM) fitted using the **Expectation-Maximization (EM)** algorithm in pure Python.

## What It Does

- Takes unlabelled, multimodal numerical data (such as API response times consisting of cache hits, database queries, and cold starts).
- Performs iterative **E-steps** (computing posterior component responsibilities) and **M-steps** (updating weights, means, and standard deviations).
- Supports soft clustering (`predict_proba`) and hard assignment (`predict`) on new incoming values without requiring NumPy or SciPy.

## How to Run

Ensure Python 3.8+ is installed. Run directly:

```bash
python main.py
```

## Example Output

```text
============================================================
  Gaussian Mixture Model (EM) - Latency Modality Profiler   
============================================================

Generated 800 API response latency data points.

Ground-Truth Parameters:
  * Cache Hit   : weight=0.50, mean= 12.0 ms, std= 2.5 ms
  * DB Query    : weight=0.35, mean= 45.0 ms, std= 6.0 ms
  * Cold Start  : weight=0.15, mean=120.0 ms, std=15.0 ms

Converged EM Learned Components:
  Component 0: weight=0.49, mean= 12.1 ms, std= 2.6 ms
  Component 1: weight=0.37, mean= 45.2 ms, std= 6.4 ms
  Component 2: weight=0.14, mean=118.7 ms, std=14.1 ms

Latency Cluster Classification Probes:
  Latency    | Prob(Comp 0)  | Prob(Comp 1)  | Prob(Comp 2)  | Best Cluster
  ----------------------------------------------------------------------
  11.5 ms    | 1.000         | 0.000         | 0.000         | Component 0
  25.0 ms    | 0.942         | 0.058         | 0.000         | Component 0
  48.0 ms    | 0.000         | 1.000         | 0.000         | Component 1
  85.0 ms    | 0.000         | 0.224         | 0.776         | Component 2
  125.0 ms   | 0.000         | 0.000         | 1.000         | Component 2

[OK] Model successfully disentangled 3 latent response behaviors.
```
