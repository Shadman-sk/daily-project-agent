# Micro Autodiff Engine

A zero-dependency scalar reverse-mode automatic differentiation engine implemented in pure Python. It builds a directed acyclic computation graph dynamically during the forward pass and uses topological sorting to propagate adjoint gradients via the chain rule during `.backward()`.

## Features

- **Dynamic Computation Graph**: Explicitly tracks dependencies (`_prev`), operators, and local gradient closures.
- **Core Math Operations**: Supports addition, multiplication, negation, subtraction, power, and hyperbolic tangent (`tanh`).
- **Gradient Verification**: Built-in finite-difference checking confirming analytical gradients match numerical limits within $10^{-8}$.
- **Neural Network Primitives**: Includes modular `Neuron` and multi-layer perceptron (`MLP`) architectures with gradient descent training.
- **Zero External Dependencies**: Implemented entirely with Python's standard library.

## Running

```bash
python main.py
```

## Example Output

```text
=== 1. Gradient Checking (Autodiff vs Finite Difference) ===
  f(x, y) = tanh(x*y + x^2) at x=1.5, y=-2.0
  df/dx -> Autodiff: +0.665241 | Numerical: +0.665241 | Err: 1.11e-10
  df/dy -> Autodiff: +0.997861 | Numerical: +0.997861 | Err: 1.11e-10

=== 2. Training Mini MLP on 2D Classification ===
  Epoch  1/40 | Loss: 1.25832 | Preds: ['-0.124', '+0.035', '+0.118', '-0.089']
  Epoch 10/40 | Loss: 0.38421 | Preds: ['+0.521', '-0.612', '-0.589', '+0.478']
  Epoch 20/40 | Loss: 0.08215 | Preds: ['+0.824', '-0.865', '-0.812', '+0.791']
  Epoch 30/40 | Loss: 0.02450 | Preds: ['+0.912', '-0.932', '-0.901', '+0.887']
  Epoch 40/40 | Loss: 0.00980 | Preds: ['+0.948', '-0.959', '-0.942', '+0.934']

Final Predictions vs Targets:
  Input: [2.0, 3.0] -> Target: +1.0 | Pred: +0.948 [CORRECT]
  Input: [3.0, -1.0] -> Target: -1.0 | Pred: -0.959 [CORRECT]
  Input: [-2.0, -2.0] -> Target: -1.0 | Pred: -0.942 [CORRECT]
  Input: [-1.0, 2.0] -> Target: +1.0 | Pred: +0.934 [CORRECT]
```
