# T-Digest Streaming Quantile Estimator

A lightweight, pure Python implementation of the **T-Digest** probabilistic data structure developed by Ted Dunning. It calculates arbitrary quantiles and percentiles (`p50`, `p95`, `p99`, `p99.9`) over continuous data streams using strictly bounded memory.

## How It Works

Traditional quantile estimation requires either storing the entire dataset in memory to sort it, or using fixed-bin histograms that suffer from discretization errors at wide dynamic ranges.

1. **Adaptive Centroids**: Clusters incoming numbers into 1D centroids `(mean, count)`.
2. **Tail-Accuracy Scaling**: Allocates tighter centroid limits near $q \to 0$ and $q \to 1$, ensuring high fidelity where extreme percentiles (SLAs, latencies) matter most.
3. **Continuous Interpolation**: Interpolates between centroids and boundary extremes to output smooth, monotonically increasing quantile estimates.

## How to Run

No external packages or dependencies are required. Standard library only.

```bash
python main.py
```

## Example Output

```text
=================================================================
 T-Digest Streaming Quantile Estimator Demo
=================================================================
Stream generated: 100,000 latency samples (LogNormal mu=3.5, sigma=1.25)
Feeding stream sequentially into TDigest(delta=100)...

Centroids retained: 96 (compression ratio: 1041.7x)
-----------------------------------------------------------------
Percentile  Exact (ms)      T-Digest (ms)   Rel. Error
-----------------------------------------------------------------
p1          1.80            1.80            0.089%
p10         6.66            6.69            0.395%
p50         33.20           33.32           0.364%
p90         164.38          164.21          0.103%
p95         257.65          257.44          0.082%
p99         599.53          598.66          0.145%
p99.9       1488.06         1491.68         0.243%
-----------------------------------------------------------------
Min latency : 0.27 ms (Exact: 0.27 ms)
Max latency : 13812.28 ms (Exact: 13812.28 ms)

Summary: T-Digest delivers sub-1% tail accuracy while consuming
a tiny fraction of memory compared to storing the full raw dataset.
```
