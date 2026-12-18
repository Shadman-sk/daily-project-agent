import math
import random


class Value:
    """Scalar value supporting automatic backpropagation on dynamic computation graphs."""

    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "Power must be numeric"
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += (other * (self.data ** (other - 1))) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t**2) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def backward(self):
        """Topological sort pass followed by reverse accumulation of gradients."""
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


class Neuron:
    def __init__(self, nin):
        self.w = [Value(random.uniform(-0.8, 0.8)) for _ in range(nin)]
        self.b = Value(0.0)

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self):
        return self.w + [self.b]


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = []
        for i in range(len(nouts)):
            self.layers.append([Neuron(sz[i]) for _ in range(sz[i + 1])])

    def __call__(self, x):
        for layer in self.layers:
            x = [n(x) for n in layer]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for n in layer for p in n.parameters()]


def check_gradients():
    """Validate analytical autodiff gradients against numerical finite differences."""
    print("=== 1. Gradient Checking (Autodiff vs Finite Difference) ===")
    x_val, y_val = 1.5, -2.0
    h = 1e-6

    def func(x, y):
        return (x * y + (x**2)).tanh()

    # Analytical gradient via autodiff
    x = Value(x_val)
    y = Value(y_val)
    out = func(x, y)
    out.backward()

    # Finite difference approximation
    grad_x_num = (func(x_val + h, y_val).data - func(x_val - h, y_val).data) / (2 * h)
    grad_y_num = (func(x_val, y_val + h).data - func(x_val, y_val - h).data) / (2 * h)

    print(f"  f(x, y) = tanh(x*y + x^2) at x={x_val}, y={y_val}")
    print(f"  df/dx -> Autodiff: {x.grad:+.6f} | Numerical: {grad_x_num:+.6f} | Err: {abs(x.grad - grad_x_num):.2e}")
    print(f"  df/dy -> Autodiff: {y.grad:+.6f} | Numerical: {grad_y_num:+.6f} | Err: {abs(y.grad - grad_y_num):.2e}")


def train_demo():
    """Train a 2-layer MLP on a toy non-linear binary classification task."""
    print("\n=== 2. Training Mini MLP on 2D Classification ===")
    random.seed(42)
    model = MLP(nin=2, nouts=[4, 1])

    # 4 sample coordinate pairs and target labels (-1.0 or +1.0)
    X = [[2.0, 3.0], [3.0, -1.0], [-2.0, -2.0], [-1.0, 2.0]]
    y = [1.0, -1.0, -1.0, 1.0]

    lr = 0.1
    epochs = 40

    for epoch in range(1, epochs + 1):
        # Forward pass: MSE loss
        preds = [model([Value(xi[0]), Value(xi[1])]) for xi in X]
        loss = sum((pred - target) ** 2 for pred, target in zip(preds, y)) * (1.0 / len(y))

        # Zero gradients
        for p in model.parameters():
            p.grad = 0.0

        # Backward pass
        loss.backward()

        # Gradient descent update
        for p in model.parameters():
            p.data -= lr * p.grad

        if epoch == 1 or epoch % 10 == 0:
            pred_vals = [f"{p.data:+.3f}" for p in preds]
            print(f"  Epoch {epoch:2d}/{epochs} | Loss: {loss.data:.5f} | Preds: {pred_vals}")

    print("\nFinal Predictions vs Targets:")
    for xi, target in zip(X, y):
        pred = model([Value(xi[0]), Value(xi[1])])
        status = "CORRECT" if (pred.data > 0) == (target > 0) else "WRONG"
        print(f"  Input: {xi} -> Target: {target:+.1f} | Pred: {pred.data:+.3f} [{status}]")


if __name__ == "__main__":
    check_gradients()
    train_demo()
