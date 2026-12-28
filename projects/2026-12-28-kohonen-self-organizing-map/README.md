# Kohonen Self-Organizing Map (SOM)

A lightweight, dependency-free implementation of a Kohonen Self-Organizing Map in pure Python. The SOM performs unsupervised dimensionality reduction and non-linear manifold learning, mapping high-dimensional input vectors to a discrete, topologically ordered 2D lattice.

## Features

- **Pure Python**: Standard library only (`math`, `random`), zero external dependencies.
- **Adaptive Neighborhood Learning**: Dynamic exponential decay for neighborhood radius and learning rate.
- **BMU Search & Loss Tracking**: Fast Best Matching Unit (BMU) selection and Quantization Error monitoring.
- **ANSI Truecolor Manifold Visualizer**: Renders learned 2D manifold topologies directly in your terminal using 24-bit RGB escape sequences.

## How It Works

1. **Competitive Learning**: For an input vector $\mathbf{x}$, the map identifies the Best Matching Unit (BMU) $c$ via minimum Euclidean distance:
   $$c = \arg\min_i \|\mathbf{x} - \mathbf{w}_i\|$$
2. **Cooperative Adaptation**: All lattice units $i$ within radius $\sigma(t)$ are updated proportionally to their distance from the BMU via Gaussian neighborhood influence $h_{c, i}(t)$:
   $$\mathbf{w}_i(t+1) = \mathbf{w}_i(t) + \eta(t) h_{c, i}(t) [\mathbf{x}(t) - \mathbf{w}_i(t)]$$
3. **Cooling Schedule**: Both radius $\sigma(t)$ and learning rate $\eta(t)$ exponentially shrink over training iterations, transitioning the map from global topological ordering to local fine-tuning.

## Running the Project

```bash
python main.py
```

## Example Output

```text
Initializing 14x14 SOM with 3D color vectors...
Initial Quantization Error: 0.6124

Training Kohonen SOM for 500 epochs...
  Epoch   0 | Quantization Error: 0.5401
  Epoch 100 | Quantization Error: 0.2847
  Epoch 200 | Quantization Error: 0.2013
  Epoch 300 | Quantization Error: 0.1420
  Epoch 400 | Quantization Error: 0.1195
  Epoch 499 | Quantization Error: 0.1042

Trained Color Manifold (ANSI 24-bit truecolor grid):
[Displays smooth 14x14 color gradient in compatible terminals]

Evaluation on Unseen Test Colors (Best Matching Units):
  Orange  [1.0, 0.5, 0.0] -> Grid (12,  5) | Node RGB: [0.93, 0.44, 0.05]
  Purple  [0.5, 0.0, 0.5] -> Grid ( 2, 11) | Node RGB: [0.55, 0.02, 0.51]
  Lime    [0.5, 1.0, 0.0] -> Grid ( 7,  1) | Node RGB: [0.48, 0.94, 0.06]
  Navy    [0.0, 0.0, 0.5] -> Grid ( 0,  9) | Node RGB: [0.04, 0.05, 0.52]
```
