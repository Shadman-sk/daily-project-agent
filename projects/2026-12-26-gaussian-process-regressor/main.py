import math
import random


def cholesky(A):
    """Compute lower-triangular Cholesky factor L such that L @ L.T = A."""
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - s
                L[i][j] = math.sqrt(max(val, 1e-12))
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def solve_triangular(L, b, lower=True):
    """Solve L x = b (lower triangular) or U x = b (upper triangular)."""
    n = len(L)
    x = [0.0] * n
    if lower:
        for i in range(n):
            s = sum(L[i][j] * x[j] for j in range(i))
            x[i] = (b[i] - s) / L[i][i]
    else:
        for i in range(n - 1, -1, -1):
            s = sum(L[i][j] * x[j] for j in range(i + 1, n))
            x[i] = (b[i] - s) / L[i][i]
    return x


class GaussianProcessRegressor:
    """Non-parametric Bayesian regression with Squared Exponential (RBF) kernel."""

    def __init__(self, length_scale=1.0, sigma_f=1.0, noise_level=0.1):
        self.length_scale = length_scale
        self.sigma_f = sigma_f
        self.noise_level = noise_level
        self.X_train = []
        self.y_train = []
        self.L = []
        self.alpha = []

    def _kernel(self, x1, x2):
        """Radial Basis Function (RBF) covariance kernel."""
        dist_sq = (x1 - x2) ** 2
        return (self.sigma_f ** 2) * math.exp(-0.5 * dist_sq / (self.length_scale ** 2))

    def fit(self, X, y):
        """Fit GP by factoring K + sigma_n^2 * I and computing weights alpha."""
        self.X_train = list(X)
        self.y_train = list(y)
        n = len(X)
        K = [[self._kernel(X[i], X[j]) for j in range(n)] for i in range(n)]
        for i in range(n):
            K[i][i] += self.noise_level ** 2

        self.L = cholesky(K)
        v = solve_triangular(self.L, self.y_train, lower=True)
        # Solve L^T * alpha = v
        LT = [[self.L[j][i] for j in range(n)] for i in range(n)]
        self.alpha = solve_triangular(LT, v, lower=False)
        return self

    def predict(self, x_star):
        """Predict posterior mean and variance for a single input query point."""
        k_star = [self._kernel(x_star, xi) for xi in self.X_train]
        mu = sum(k_star[i] * self.alpha[i] for i in range(len(self.X_train)))

        # v = L^{-1} k_star
        v = solve_triangular(self.L, k_star, lower=True)
        prior_var = self._kernel(x_star, x_star)
        post_var = max(prior_var - sum(vi ** 2 for vi in v), 0.0)
        return mu, math.sqrt(post_var)

    def log_marginal_likelihood(self):
        """Compute log p(y | X, theta) for hyperparameter assessment."""
        n = len(self.y_train)
        data_fit = -0.5 * sum(self.y_train[i] * self.alpha[i] for i in range(n))
        complexity = -sum(math.log(self.L[i][i]) for i in range(n))
        norm_const = -0.5 * n * math.log(2.0 * math.pi)
        return data_fit + complexity + norm_const


def main():
    random.seed(42)

    def ground_truth(x):
        return math.sin(x) + 0.5 * math.cos(2.0 * x)

    # Generate noisy training data in [-3, 3]
    train_x = [-2.8, -2.1, -1.4, -0.7, 0.0, 0.6, 1.3, 2.0, 2.7]
    noise_sigma = 0.15
    train_y = [ground_truth(x) + random.gauss(0.0, noise_sigma) for x in train_x]

    print("=== Gaussian Process Regression Demo ===\n")
    print(f"Training set: {len(train_x)} noisy samples generated from f(x) = sin(x) + 0.5*cos(2x)")

    # Model selection comparison over candidate length scales
    print("\n--- Hyperparameter Evidence (Log Marginal Likelihood) ---")
    best_l, best_lml, best_gp = None, -float("inf"), None
    for l in [0.2, 0.5, 1.0, 2.0]:
        gp = GaussianProcessRegressor(length_scale=l, sigma_f=1.0, noise_level=noise_sigma)
        gp.fit(train_x, train_y)
        lml = gp.log_marginal_likelihood()
        print(f"Length-scale: {l:4.1f} | Log Marginal Likelihood: {lml:7.3f}")
        if lml > best_lml:
            best_lml, best_l, best_gp = lml, l, gp

    print(f"=> Selected optimal length-scale: {best_l} (highest evidence: {best_lml:.3f})")

    # Evaluation on a test grid covering interpolation and extrapolation
    test_x = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
    print("\n--- Predictions with 95% Posterior Credible Intervals (CI) ---")
    print(f"{'x':>6} | {'True f(x)':>10} | {'Pred Mean':>10} | {'Std Dev':>8} | {'95% CI':>20} | {'In CI?':>6}")
    print("-" * 70)

    for tx in test_x:
        mu, sigma = best_gp.predict(tx)
        y_true = ground_truth(tx)
        low, high = mu - 1.96 * sigma, mu + 1.96 * sigma
        covered = low <= y_true <= high
        flag = "YES" if covered else "NO"
        print(f"{tx:6.2f} | {y_true:10.4f} | {mu:10.4f} | {sigma:8.4f} | [{low:8.3f}, {high:8.3f}] | {flag:>6}")

    print("\nNotice: Extrapolating beyond observations (|x| > 3.0) produces wider uncertainty bounds.")


if __name__ == "__main__":
    main()
