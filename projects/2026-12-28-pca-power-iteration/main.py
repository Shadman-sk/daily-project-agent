import math
import random
from typing import List, Tuple


def dot(u: List[float], v: List[float]) -> float:
    """Compute dot product of two vectors."""
    return sum(ui * vi for ui, vi in zip(u, v))


def norm(v: List[float]) -> float:
    """Compute Euclidean L2 norm of a vector."""
    return math.sqrt(sum(x * x for x in v))


def mat_vec(A: List[List[float]], x: List[float]) -> List[float]:
    """Multiply matrix A (m x n) by vector x (n)."""
    return [sum(row[j] * x[j] for j in range(len(x))) for row in A]


class PowerPCA:
    """Principal Component Analysis using Power Iteration and Hotelling Deflation."""

    def __init__(self, n_components: int, max_iter: int = 300, tol: float = 1e-9):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.mean: List[float] = []
        self.components: List[List[float]] = []  # Eigenvectors (rows)
        self.eigenvalues: List[float] = []
        self.explained_variance_ratio: List[float] = []
        self.total_variance: float = 0.0

    def fit(self, X: List[List[float]]) -> "PowerPCA":
        n_samples = len(X)
        n_features = len(X[0])
        if self.n_components > n_features:
            raise ValueError("n_components cannot exceed feature dimension.")

        # 1. Compute mean for each feature and center the data
        self.mean = [sum(X[i][j] for i in range(n_samples)) / n_samples for j in range(n_features)]
        X_centered = [[X[i][j] - self.mean[j] for j in range(n_features)] for i in range(n_samples)]

        # 2. Compute sample covariance matrix: C = (1 / (N - 1)) * X^T * X
        cov = [[0.0] * n_features for _ in range(n_features)]
        for i in range(n_features):
            for j in range(i, n_features):
                cov_ij = sum(X_centered[k][i] * X_centered[k][j] for k in range(n_samples)) / (n_samples - 1)
                cov[i][j] = cov_ij
                cov[j][i] = cov_ij

        self.total_variance = sum(cov[i][i] for i in range(n_features))

        # 3. Successively extract principal components via power iteration and deflation
        C_def = [row[:] for row in cov]
        self.components = []
        self.eigenvalues = []

        rng = random.Random(42)
        for _ in range(self.n_components):
            # Initial random vector
            v = [rng.gauss(0.0, 1.0) for _ in range(n_features)]
            v_norm = norm(v)
            v = [x / v_norm for x in v]

            # Power iteration
            for _ in range(self.max_iter):
                v_next = mat_vec(C_def, v)
                mag = norm(v_next)
                if mag < 1e-12:
                    break
                v_next = [x / mag for x in v_next]

                # Check convergence (angle / euclidean distance)
                diff = math.sqrt(sum((v_next[j] - v[j]) ** 2 for j in range(n_features)))
                v = v_next
                if diff < self.tol:
                    break

            # Rayleigh quotient for eigenvalue: lambda = v^T * C_def * v
            lam = dot(v, mat_vec(C_def, v))
            self.components.append(v)
            self.eigenvalues.append(lam)

            # Hotelling deflation: C_next = C - lam * (v * v^T)
            for r in range(n_features):
                for c in range(n_features):
                    C_def[r][c] -= lam * v[r] * v[c]

        self.explained_variance_ratio = [
            (lam / self.total_variance) if self.total_variance > 0 else 0.0 for lam in self.eigenvalues
        ]
        return self

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        """Project centered data onto principal components."""
        X_centered = [[x[j] - self.mean[j] for j in range(len(self.mean))] for x in X]
        return [[dot(row, comp) for comp in self.components] for row in X_centered]

    def inverse_transform(self, X_proj: List[List[float]]) -> List[List[float]]:
        """Reconstruct original space from principal component projections."""
        n_features = len(self.mean)
        reconstructed = []
        for proj in X_proj:
            row = [self.mean[j] for j in range(n_features)]
            for comp_idx, weight in enumerate(proj):
                comp = self.components[comp_idx]
                for j in range(n_features):
                    row[j] += weight * comp[j]
            reconstructed.append(row)
        return reconstructed


def main():
    # Generate synthetic 4D data governed predominantly by 2 latent factors
    random.seed(1337)
    n_samples = 80
    X = []
    for _ in range(n_samples):
        z1 = random.gauss(0.0, 3.0)  # Major axis
        z2 = random.gauss(0.0, 1.2)  # Secondary axis
        noise = [random.gauss(0.0, 0.15) for _ in range(4)]
        # Linear combinations with minor noise
        x0 = 1.5 * z1 - 0.5 * z2 + 2.0 + noise[0]
        x1 = -0.8 * z1 + 1.2 * z2 - 1.0 + noise[1]
        x2 = 2.0 * z1 + 1.0 * z2 + 0.5 + noise[2]
        x3 = 0.5 * z1 - 1.5 * z2 + 3.0 + noise[3]
        X.append([x0, x1, x2, x3])

    print("=== Principal Component Analysis (Power Iteration & Deflation) ===\n")
    print(f"Dataset: {n_samples} samples x {len(X[0])} dimensions (latent rank = 2)\n")

    pca = PowerPCA(n_components=4).fit(X)

    print(f"Total Variance: {pca.total_variance:.4f}\n")
    print("Principal Components Breakdown:")
    print(f"{'Component':<12}{'Eigenvalue':<14}{'Explained Var %':<18}{'Cumulative %':<15}")
    print("-" * 58)

    cum_var = 0.0
    for i, (lam, ratio) in enumerate(zip(pca.eigenvalues, pca.explained_variance_ratio)):
        cum_var += ratio * 100.0
        print(f"PC{i+1:<10}{lam:<14.4f}{ratio * 100:<17.2f}%{cum_var:<14.2f}%")

    print("\nComponent Loading Vectors:")
    for i, comp in enumerate(pca.components):
        formatted = ", ".join(f"{w:+.3f}" for w in comp)
        print(f"  PC{i+1}: [{formatted}]")

    # Demonstration of Dimensionality Reduction & Reconstruction Error (MSE)
    print("\nReconstruction Quality across Latent Dimensions:")
    for k in range(1, 5):
        sub_pca = PowerPCA(n_components=k).fit(X)
        proj = sub_pca.transform(X)
        recon = sub_pca.inverse_transform(proj)
        mse = sum(
            (X[i][j] - recon[i][j]) ** 2
            for i in range(n_samples)
            for j in range(len(X[0]))
        ) / (n_samples * len(X[0]))
        print(f"  k = {k}: Reconstruction MSE = {mse:.6f}")


if __name__ == "__main__":
    main()
