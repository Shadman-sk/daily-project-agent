# Vietoris-Rips Persistent Homology Engine

A lightweight, dependency-free Python implementation of Topological Data Analysis (TDA) using Vietoris-Rips filtrations and standard $Z_2$ boundary reduction.

## What It Does

- **Simplicial Complex Construction**: Builds 0-simplices (vertices), 1-simplices (edges), and 2-simplices (triangles) parameterized by filtration scale $\epsilon$.
- **Matrix Reduction over $\mathbb{Z}_2$**: Reduces boundary matrices via column operations to track topological feature births and deaths.
- **Homology Tracking ($H_0$ & $H_1$)**:
  - $H_0$: Connected components coalescing into clusters as radius grows.
  - $H_1$: One-dimensional holes / loops that persist over scales vs. short-lived geometric noise.
- **ASCII Barcode Visualization**: Displays topological persistence intervals directly in the terminal.

## How to Run

Requires Python 3.8+ with standard library only.

```bash
python main.py
```

## Example Output

```text
=== Vietoris-Rips Persistent Homology Engine ===

1. Analyzing Noisy Circle (16 points, r=1.0, has topological 1-hole):
Dim   Birth    Death    Persistence  Barcode (0 to 1.95)
----------------------------------------------------------------------
H0    0.000    inf      inf          [==============================>
H1    0.390    1.733    1.343             [====================]
-> Dominant H1 feature lifespan: 1.3432 (strong loop detected)

2. Analyzing Solid Filled Disk (16 points, r=1.0, no true 1-hole):
Dim   Birth    Death    Persistence  Barcode (0 to 1.76)
----------------------------------------------------------------------
H0    0.000    inf      inf          [==============================>
H1    0.395    0.686    0.291            [=====]
-> Dominant H1 feature lifespan: 0.2913 (transient noise)
```
