# Pareto Frontier & Non-Dominated Sorting Ranker

A lightweight, zero-dependency implementation of Deb's Fast Non-Dominated Sorting algorithm and Crowding Distance calculation (the core engine of NSGA-II) for multi-objective optimization, model architecture selection, and Pareto frontier discovery.

## Overview

In real-world engineering and machine learning problems, decisions rarely depend on a single metric. You typically balance conflicting goals (e.g., maximizing accuracy while minimizing latency and model footprint).

This utility:
1. Identifies Pareto-optimal frontiers by partitioning candidates into non-dominated tiers.
2. Computes **crowding distance** along each front to quantify diversity and prevent clustering in objective space.
3. Provides a `select_top_k` selector to extract the most diverse, high-performing candidates.

## Running

No dependencies required beyond Python 3.8+.

```bash
python main.py
```

## Example Output

```text
=== Pareto Non-Dominated Sorting ===

Front 0 (Pareto Optimal) - 6 models:
  - MobileNetV3-S    | Latency:   4.2ms | Params:  2.5M | Acc: 67.4% | Crowding Dist: 0.288
  - MobileNetV3-L    | Latency:   7.5ms | Params:  5.4M | Acc: 75.2% | Crowding Dist: 0.176
  - EfficientNet-B0  | Latency:   8.9ms | Params:  5.3M | Acc: 77.1% | Crowding Dist: 0.231
  - EfficientNet-B2  | Latency:  15.3ms | Params:  9.1M | Acc: 80.1% | Crowding Dist: 0.380
  - TinyConv-A       | Latency:   2.1ms | Params:  1.1M | Acc: 61.5% | Crowding Dist: inf
  - HeavyNet-101     | Latency:  45.0ms | Params: 44.5M | Acc: 81.3% | Crowding Dist: inf

Front 1 (Sub-tier 1) - 2 models:
  - ResNet-18        | Latency:  12.4ms | Params: 11.7M | Acc: 69.8% | Crowding Dist: inf
  - DenseNet-121     | Latency:  24.0ms | Params:  8.0M | Acc: 74.4% | Crowding Dist: inf

Front 2 (Sub-tier 2) - 1 models:
  - TinyConv-B       | Latency:   3.5ms | Params:  1.8M | Acc: 60.2% | Crowding Dist: inf

=== Top-4 Diverse Solutions Selection ===
1. TinyConv-A        (Rank 0, Crowding: inf)
2. HeavyNet-101      (Rank 0, Crowding: inf)
3. EfficientNet-B2   (Rank 0, Crowding: 0.380)
4. MobileNetV3-S     (Rank 0, Crowding: 0.288)
```
