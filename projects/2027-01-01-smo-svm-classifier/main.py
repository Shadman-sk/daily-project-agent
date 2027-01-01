"""Support Vector Machine classifier trained with Platt's Simplified SMO algorithm."""

import math
import random


def rbf_kernel(x1, x2, gamma=2.0):
    dist_sq = sum((a - b) ** 2 for a, b in zip(x1, x2))
    return math.exp(-gamma * dist_sq)


class SupportVectorMachine:
    def __init__(self, c=1.0, tol=1e-3, max_passes=5, kernel=rbf_kernel):
        self.c = c
        self.tol = tol
        self.max_passes = max_passes
        self.kernel = kernel
        self.alphas, self.b = [], 0.0
        self.x_train, self.y_train = [], []

    def decision_function(self, x):
        val = self.b
        for a, y, x_i in zip(self.alphas, self.y_train, self.x_train):
            if a > 1e-5:
                val += a * y * self.kernel(x_i, x)
        return val

    def predict(self, x):
        return 1 if self.decision_function(x) >= 0 else -1

    def fit(self, x, y, seed=42):
        rng = random.Random(seed)
        m = len(x)
        self.x_train, self.y_train = x, y
        self.alphas, self.b = [0.0] * m, 0.0
        km = [[self.kernel(x[i], x[j]) for j in range(m)] for i in range(m)]

        passes = 0
        while passes < self.max_passes:
            num_changed = 0
            for i in range(m):
                ei = sum(self.alphas[k] * y[k] * km[k][i] for k in range(m)) + self.b - y[i]
                if (y[i] * ei < -self.tol and self.alphas[i] < self.c) or (y[i] * ei > self.tol and self.alphas[i] > 0):
                    j = rng.choice([idx for idx in range(m) if idx != i])
                    ej = sum(self.alphas[k] * y[k] * km[k][j] for k in range(m)) + self.b - y[j]
                    ai_old, aj_old = self.alphas[i], self.alphas[j]

                    if y[i] != y[j]:
                        low, high = max(0.0, aj_old - ai_old), min(self.c, self.c + aj_old - ai_old)
                    else:
                        low, high = max(0.0, ai_old + aj_old - self.c), min(self.c, ai_old + aj_old)
                    if low >= high:
                        continue

                    eta = 2.0 * km[i][j] - km[i][i] - km[j][j]
                    if eta >= 0:
                        continue

                    new_aj = aj_old - (y[j] * (ei - ej)) / eta
                    new_aj = min(high, max(low, new_aj))
                    if abs(new_aj - aj_old) < 1e-5:
                        continue

                    new_ai = ai_old + y[i] * y[j] * (aj_old - new_aj)
                    b1 = self.b - ei - y[i] * (new_ai - ai_old) * km[i][i] - y[j] * (new_aj - aj_old) * km[i][j]
                    b2 = self.b - ej - y[i] * (new_ai - ai_old) * km[i][j] - y[j] * (new_aj - aj_old) * km[j][j]

                    if 0 < new_ai < self.c:
                        self.b = b1
                    elif 0 < new_aj < self.c:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2.0

                    self.alphas[i], self.alphas[j] = new_ai, new_aj
                    num_changed += 1
            passes = passes + 1 if num_changed == 0 else 0

    @property
    def support_vectors(self):
        return [(i, self.x_train[i], self.y_train[i], self.alphas[i])
                for i, a in enumerate(self.alphas) if a > 1e-4]


def generate_concentric_data(n_inner=30, n_outer=40, seed=123):
    rng = random.Random(seed)
    data, labels = [], []
    for _ in range(n_inner):
        r, th = rng.uniform(0.05, 0.45), rng.uniform(0, 2 * math.pi)
        data.append([r * math.cos(th), r * math.sin(th)])
        labels.append(1)
    for _ in range(n_outer):
        r, th = rng.uniform(0.75, 1.15), rng.uniform(0, 2 * math.pi)
        data.append([r * math.cos(th), r * math.sin(th)])
        labels.append(-1)
    return data, labels


def render_ascii_boundary(clf, span=1.2, steps=21):
    grid = []
    step_size = (2 * span) / (steps - 1)
    for row in range(steps):
        y = span - row * step_size
        line = []
        for col in range(steps):
            x = -span + col * step_size
            score = clf.decision_function([x, y])
            if abs(score) < 0.18:
                line.append("*")  # Decision boundary
            elif score > 0:
                line.append("+")  # Inner class (+1)
            else:
                line.append(".")  # Outer class (-1)
        grid.append("".join(line))
    return "\n".join(grid)


def main():
    train_x, train_y = generate_concentric_data(n_inner=30, n_outer=40, seed=7)
    test_x, test_y = generate_concentric_data(n_inner=20, n_outer=20, seed=99)

    svm = SupportVectorMachine(c=5.0, tol=1e-3, max_passes=8, kernel=lambda u, v: rbf_kernel(u, v, gamma=2.5))
    svm.fit(train_x, train_y)

    train_acc = sum(svm.predict(x) == y for x, y in zip(train_x, train_y)) / len(train_y)
    test_acc = sum(svm.predict(x) == y for x, y in zip(test_x, test_y)) / len(test_y)
    svs = svm.support_vectors

    print("=== Support Vector Machine (Platt's SMO) ===")
    print(f"Training samples: {len(train_y)} | Test samples: {len(test_y)}")
    print(f"Support vectors identified: {len(svs)} / {len(train_y)}")
    print(f"Training accuracy: {train_acc * 100:.1f}%")
    print(f"Test accuracy:     {test_acc * 100:.1f}%")
    print(f"Fitted bias (b):   {svm.b:.4f}")

    print("\n--- Learned Non-Linear Decision Surface (* = boundary, + = class +1, . = class -1) ---")
    print(render_ascii_boundary(svm))


if __name__ == "__main__":
    main()
