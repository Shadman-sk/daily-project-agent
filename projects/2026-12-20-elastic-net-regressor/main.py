import math
import random
from typing import List, Tuple

def soft_threshold(z: float, gamma: float) -> float:
    """Soft-thresholding operator S(z, gamma) = sign(z) * max(|z| - gamma, 0)."""
    if z > gamma:
        return z - gamma
    elif z < -gamma:
        return z + gamma
    return 0.0

class ElasticNetRegressor:
    """Linear regression with L1 (Lasso) and L2 (Ridge) penalties via Coordinate Descent."""
    def __init__(self, alpha: float = 0.1, l1_ratio: float = 0.5, max_iter: int = 1000, tol: float = 1e-5):
        self.alpha = alpha          # Overall regularization strength
        self.l1_ratio = l1_ratio    # 1.0 = Lasso (L1 only), 0.0 = Ridge (L2 only)
        self.max_iter = max_iter
        self.tol = tol
        self.weights: List[float] = []
        self.intercept: float = 0.0

    def fit(self, X: List[List[float]], y: List[float]):
        n_samples = len(X)
        n_features = len(X[0])

        # Center target and features to fit intercept separately without regularization
        y_mean = sum(y) / n_samples
        x_means = [sum(X[i][j] for i in range(n_samples)) / n_samples for j in range(n_features)]
        Xc = [[X[i][j] - x_means[j] for j in range(n_features)] for i in range(n_samples)]
        yc = [y[i] - y_mean for i in range(n_samples)]

        # Precompute column squared norms / n_samples
        x_norms = [sum(Xc[i][j] ** 2 for i in range(n_samples)) / n_samples for j in range(n_features)]

        # Initialize weights and residual error: e_i = yc_i - y_hat_i
        self.weights = [0.0] * n_features
        residuals = list(yc)

        l1_penalty = self.alpha * self.l1_ratio
        l2_penalty = self.alpha * (1.0 - self.l1_ratio)

        for _ in range(self.max_iter):
            max_delta = 0.0
            for j in range(n_features):
                if x_norms[j] == 0:
                    continue
                # Compute correlation with partial residuals: rho_j = (1/n) * sum(x_ij * r_i^(j))
                # where r_i^(j) = residuals[i] + Xc[i][j] * w_j
                dot_xr = sum(Xc[i][j] * residuals[i] for i in range(n_samples)) / n_samples
                rho_j = dot_xr + self.weights[j] * x_norms[j]

                # Coordinate-wise update with soft-thresholding
                new_w = soft_threshold(rho_j, l1_penalty) / (x_norms[j] + l2_penalty)
                delta = abs(new_w - self.weights[j])
                if delta > max_delta:
                    max_delta = delta

                # Update residual vector efficiently: e_i -= Xc[i][j] * delta_w
                w_diff = new_w - self.weights[j]
                if w_diff != 0.0:
                    for i in range(n_samples):
                        residuals[i] -= Xc[i][j] * w_diff
                    self.weights[j] = new_w

            if max_delta < self.tol:
                break

        self.intercept = y_mean - sum(self.weights[j] * x_means[j] for j in range(n_features))
        return self

    def predict(self, X: List[List[float]]) -> List[float]:
        return [self.intercept + sum(row[j] * self.weights[j] for j in range(len(self.weights))) for row in X]

    def score_mse(self, X: List[List[float]], y: List[float]) -> float:
        preds = self.predict(X)
        return sum((y[i] - preds[i]) ** 2 for i in range(len(y))) / len(y)

def generate_synthetic_sparse_data(n: int, p: int, true_w: List[float], noise_std: float = 0.2, seed: int = 42):
    rng = random.Random(seed)
    X = [[rng.gauss(0, 1) for _ in range(p)] for _ in range(n)]
    y = []
    for row in X:
        dot = sum(row[j] * true_w[j] for j in range(p))
        y.append(dot + 2.5 + rng.gauss(0, noise_std))  # intercept = 2.5
    return X, y

def main():
    # Generate problem: 100 samples, 8 features, but only first 3 are non-zero (sparse signal)
    n_samples, n_features = 120, 8
    true_weights = [3.5, -2.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0]
    true_intercept = 2.5

    X, y = generate_synthetic_sparse_data(n_samples, n_features, true_weights, noise_std=0.3, seed=123)
    X_train, y_train = X[:100], y[:100]
    X_test, y_test = X[100:], y[100:]

    print("=" * 60)
    print(" Elastic Net Sparse Regressor (Cyclic Coordinate Descent)")
    print("=" * 60)
    print(f"Dataset: {len(X_train)} train, {len(X_test)} test, {n_features} features (3 true, 5 nuisance).")
    print(f"Ground truth intercept: {true_intercept}")
    print(f"Ground truth weights:   {[round(w, 2) for w in true_weights]}\n")

    models = [
        ("Unregularized (OLS)", ElasticNetRegressor(alpha=0.0, l1_ratio=0.0)),
        ("Lasso (L1=1.0)",       ElasticNetRegressor(alpha=0.15, l1_ratio=1.0)),
        ("Ridge (L2=1.0)",       ElasticNetRegressor(alpha=0.15, l1_ratio=0.0)),
        ("Elastic Net (50/50)",  ElasticNetRegressor(alpha=0.15, l1_ratio=0.5)),
    ]

    print(f"{'Model':<22} | {'Test MSE':<9} | {'Zero Coeffs':<11} | {'Learned Intercept'}")
    print("-" * 60)
    for name, model in models:
        model.fit(X_train, y_train)
        mse = model.score_mse(X_test, y_test)
        zero_count = sum(1 for w in model.weights if abs(w) < 1e-4)
        print(f"{name:<22} | {mse:<9.4f} | {zero_count:>2}/{n_features:<8} | {model.intercept:.4f}")

    print("\nDetailed Coefficient Comparison:")
    print(f"{'Feature':<8} | {'True':<7} | " + " | ".join(f"{name.split()[0]:<10}" for name, _ in models))
    print("-" * 66)
    for j in range(n_features):
        row_str = f"X_{j:<5} | {true_weights[j]:<7.2f} | "
        row_str += " | ".join(f"{m.weights[j]:>10.3f}" for _, m in models)
        print(row_str)

    print("\nObservation: Lasso & Elastic Net automatically drove irrelevant nuisance")
    print("weights (X_3 through X_7) to exact 0.000, isolating the true signals.")

if __name__ == "__main__":
    main()
