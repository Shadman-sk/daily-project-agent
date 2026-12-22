"""
Split Conformal Prediction for regression with locally-adaptive intervals.
Provides distribution-free prediction bands with finite-sample coverage guarantees.
"""

import math
import random
from typing import List, Tuple


class KernelRegressor:
    """Nadaraya-Watson kernel regressor with Gaussian RBF kernel."""

    def __init__(self, bandwidth: float = 0.20):
        self.bandwidth = bandwidth
        self.x_train: List[float] = []
        self.y_train: List[float] = []

    def fit(self, x: List[float], y: List[float]) -> "KernelRegressor":
        self.x_train = list(x)
        self.y_train = list(y)
        return self

    def predict(self, x: List[float]) -> List[float]:
        preds = []
        h2 = 2.0 * (self.bandwidth ** 2)
        mean_y = sum(self.y_train) / len(self.y_train) if self.y_train else 0.0
        for xi in x:
            weights = [math.exp(-((xi - xj) ** 2) / h2) for xj in self.x_train]
            w_sum = sum(weights)
            if w_sum < 1e-12:
                preds.append(mean_y)
            else:
                preds.append(sum(w * yj for w, yj in zip(weights, self.y_train)) / w_sum)
        return preds


class ConformalRegressor:
    """
    Split conformal predictor supporting standard and locally-adaptive intervals.
    Guarantees P(Y in C(X)) >= 1 - alpha under data exchangeability.
    """

    def __init__(self, adaptive: bool = True, bandwidth: float = 0.20, eps: float = 1e-4):
        self.adaptive = adaptive
        self.eps = eps
        self.mean_model = KernelRegressor(bandwidth=bandwidth)
        self.disp_model = KernelRegressor(bandwidth=bandwidth * 1.5) if adaptive else None
        self.cal_scores: List[float] = []

    def fit(self, x_train: List[float], y_train: List[float],
            x_cal: List[float], y_cal: List[float]) -> "ConformalRegressor":
        # 1. Fit conditional mean predictor on training split
        self.mean_model.fit(x_train, y_train)

        # 2. Fit conditional dispersion predictor if adaptive
        if self.adaptive and self.disp_model:
            train_preds = self.mean_model.predict(x_train)
            train_residuals = [abs(yt - yp) for yt, yp in zip(y_train, train_preds)]
            self.disp_model.fit(x_train, train_residuals)

        # 3. Compute nonconformity scores on calibration split
        cal_preds = self.mean_model.predict(x_cal)
        if self.adaptive and self.disp_model:
            disp_preds = [max(d, self.eps) for d in self.disp_model.predict(x_cal)]
            self.cal_scores = [abs(yc - yp) / dp for yc, yp, dp in zip(y_cal, cal_preds, disp_preds)]
        else:
            self.cal_scores = [abs(yc - yp) for yc, yp in zip(y_cal, cal_preds)]

        self.cal_scores.sort()
        return self

    def _conformal_quantile(self, alpha: float) -> float:
        """Calculates the ceil((n + 1) * (1 - alpha)) / n empirical quantile."""
        n = len(self.cal_scores)
        idx = math.ceil((n + 1) * (1.0 - alpha)) - 1
        idx = max(0, min(idx, n - 1))
        return self.cal_scores[idx]

    def predict_intervals(self, x: List[float], alpha: float = 0.10) -> List[Tuple[float, float, float]]:
        """Returns predictions and conformal intervals: (pred, lower, upper)."""
        preds = self.mean_model.predict(x)
        q = self._conformal_quantile(alpha)

        if self.adaptive and self.disp_model:
            disp_preds = [max(d, self.eps) for d in self.disp_model.predict(x)]
            scales = [q * dp for dp in disp_preds]
        else:
            scales = [q] * len(x)

        return [(p, p - s, p + s) for p, s in zip(preds, scales)]


def generate_heteroscedastic_data(n: int, seed: int = 42) -> Tuple[List[float], List[float]]:
    """Generates synthetic heteroscedastic data: y = sin(pi * x) + noise(x)."""
    rng = random.Random(seed)
    x, y = [], []
    for _ in range(n):
        xi = rng.uniform(-1.5, 1.5)
        noise_std = 0.08 + 0.40 * (xi ** 2)  # Noise variance expands away from origin
        yi = math.sin(math.pi * xi) + rng.gauss(0, noise_std)
        x.append(xi)
        y.append(yi)
    return x, y


def main():
    random.seed(42)

    # Generate train (400), calibration (200), and test (300) samples
    x_train, y_train = generate_heteroscedastic_data(400, seed=1)
    x_cal, y_cal = generate_heteroscedastic_data(200, seed=2)
    x_test, y_test = generate_heteroscedastic_data(300, seed=3)

    target_confidence = 0.90
    alpha = 1.0 - target_confidence

    # 1. Standard Split Conformal (homoscedastic fixed-width bands)
    standard_cp = ConformalRegressor(adaptive=False, bandwidth=0.20)
    standard_cp.fit(x_train, y_train, x_cal, y_cal)
    std_intervals = standard_cp.predict_intervals(x_test, alpha=alpha)

    # 2. Locally-Adaptive Conformal (heteroscedastic variable-width bands)
    adaptive_cp = ConformalRegressor(adaptive=True, bandwidth=0.20)
    adaptive_cp.fit(x_train, y_train, x_cal, y_cal)
    adapt_intervals = adaptive_cp.predict_intervals(x_test, alpha=alpha)

    def evaluate(name: str, intervals: List[Tuple[float, float, float]], y_true: List[float]):
        covered = sum(1 for yt, (_, low, high) in zip(y_true, intervals) if low <= yt <= high)
        coverage_pct = (covered / len(y_true)) * 100.0
        avg_width = sum(high - low for _, low, high in intervals) / len(intervals)
        print(f"{name:30s} | Coverage: {coverage_pct:5.1f}% (target: {target_confidence * 100:.0f}%) | Mean Width: {avg_width:.3f}")

    print("=== Conformal Prediction Regression Benchmark ===")
    print(f"Calibration size: {len(x_cal)}, Test size: {len(x_test)}, Alpha: {alpha:.2f}\n")
    evaluate("Standard Split Conformal", std_intervals, y_test)
    evaluate("Locally-Adaptive Conformal", adapt_intervals, y_test)

    # Compare width behavior between low noise (|x| < 0.3) and high noise (|x| > 1.2) regions
    print("\n--- Local Width Adaptation: Low Noise vs High Noise ---")
    low_idx = [i for i, xi in enumerate(x_test) if abs(xi) < 0.3]
    high_idx = [i for i, xi in enumerate(x_test) if abs(xi) > 1.2]

    for label, indices in [("Low Noise Region (|x| < 0.3)", low_idx), ("High Noise Region (|x| > 1.2)", high_idx)]:
        std_w = sum(std_intervals[i][2] - std_intervals[i][1] for i in indices) / len(indices)
        adp_w = sum(adapt_intervals[i][2] - adapt_intervals[i][1] for i in indices) / len(indices)
        print(f"{label}:")
        print(f"   Standard Width: {std_w:.3f} | Adaptive Width: {adp_w:.3f} (ratio: {adp_w / std_w:.2f}x)")

    # Display representative test predictions
    print("\n--- Sample Predictions with 90% Adaptive Conformal Bounds ---")
    sample_indices = sorted(range(len(x_test)), key=lambda i: x_test[i])[::60][:5]
    print(f"{'x':>7s} | {'y_true':>7s} | {'y_pred':>7s} | {'90% Conformal Interval':>23s} | {'Covered?':>8s}")
    print("-" * 58)
    for idx in sample_indices:
        xi = x_test[idx]
        yt = y_test[idx]
        pred, low, high = adapt_intervals[idx]
        is_cov = "YES" if low <= yt <= high else "NO"
        print(f"{xi:7.2f} | {yt:7.2f} | {pred:7.2f} | [{low:8.2f}, {high:8.2f}] | {is_cov:>8s}")


if __name__ == "__main__":
    main()
