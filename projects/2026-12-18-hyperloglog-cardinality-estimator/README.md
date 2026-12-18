# HyperLogLog Cardinality Estimator

A lightweight, self-contained Python implementation of the **HyperLogLog (HLL)** probabilistic algorithm for estimating distinct element counts in high-volume data streams with logarithmic memory.

## Features

- **Logarithmic Memory Usage**: Configurable precision parameter $p$ ($m = 2^p$ registers). For $p=10$, it uses only 1,024 byte registers (~1 KB) to count millions of unique items.
- **Small Cardinality Correction**: Applies Flajolet's Linear Counting bias correction when register occupancy is low.
- **Lossless Sketch Merging**: Merges independent sketches via element-wise maximum register values, enabling parallel and distributed cardinality estimation (e.g., daily partitions, multi-node streams).
- **Zero External Dependencies**: Pure Python standard library (`hashlib`, `math`, `random`).

## How It Works

1. Each incoming item is hashed into a 64-bit integer using SHA-256.
2. The first $p$ bits index one of $m = 2^p$ registers.
3. The remaining $64 - p$ bits are inspected for the position of the first `1`-bit (number of leading zeros + 1).
4. The register tracks the maximum observed rank.
5. Cardinality is estimated from the normalized harmonic mean of $2^{-M[j]}$, with linear counting fallback for small sets.

## Quick Start

Run the self-contained demonstration directly:

```bash
python main.py
```

## Example Output

```text
==============================================================
       HyperLogLog Stream Cardinality Estimator Demo       
==============================================================
Registers (m): 1024 (p=10)
Theoretical relative error: 3.25%
Memory usage per sketch: ~1024 bytes (6-bit ints packed or byte array)

Dataset                    |    Exact |  HLL Estimate |  Rel Error
-----------------------------------------------------------------
Partition A (e.g. Day 1)   |   25,000 |        24,812 |     0.75%
Partition B (e.g. Day 2)   |   20,000 |        19,891 |     0.54%
Union (Day 1 + Day 2)      |   35,000 |        34,884 |     0.33%
-----------------------------------------------------------------

Key observation: Merging sketches produces an accurate union count
without storing raw items or replaying individual event streams.
```
