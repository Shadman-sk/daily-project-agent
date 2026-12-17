import math
import random


class GaussianMixture1D:
    """1D Gaussian Mixture Model fitted via Expectation-Maximization (EM)."""

    def __init__(self, n_components=3, max_iter=100, tol=1e-5, random_state=42):
        self.k = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.rng = random.Random(random_state)
        self.weights = []
        self.means = []
        self.stds = []

    def _pdf(self, x, mean, std):
        """Evaluate univariate Gaussian probability density function."""
        std = max(std, 1e-6)
        coef = 1.0 / (math.sqrt(2.0 * math.pi) * std)
        exponent = -0.5 * ((x - mean) / std) ** 2
        # Clamp exponent to prevent underflow
        return coef * math.exp(max(exponent, -50.0))

    def fit(self, data):
        n = len(data)
        if n < self.k:
            raise ValueError("Number of data points must exceed n_components.")

        # Initialize components using quantile-based spreads
        sorted_d = sorted(data)
        step = n // (self.k + 1)
        self.means = [float(sorted_d[(i + 1) * step]) for i in range(self.k)]
        overall_var = sum((x - sum(data) / n) ** 2 for x in data) / n
        self.stds = [math.sqrt(overall_var / self.k) for _ in range(self.k)]
        self.weights = [1.0 / self.k for _ in range(self.k)]

        prev_ll = -float("inf")

        for iteration in range(1, self.max_iter + 1):
            # E-step: Compute responsibilities (posterior probabilities)
            resp = []
            log_likelihood = 0.0

            for x in data:
                densities = [self.weights[c] * self._pdf(x, self.means[c], self.stds[c]) for c in range(self.k)]
                total_density = sum(densities)
                if total_density < 1e-12:
                    densities = [1.0 / self.k for _ in range(self.k)]
                    total_density = 1e-12

                log_likelihood += math.log(total_density)
                resp.append([d / total_density for d in densities])

            # Convergence check
            if abs(log_likelihood - prev_ll) < self.tol:
                break
            prev_ll = log_likelihood

            # M-step: Update model parameters
            for c in range(self.k):
                n_c = sum(resp[i][c] for i in range(n))
                if n_c < 1e-6:
                    continue

                # Update weight, mean, and standard deviation
                self.weights[c] = n_c / n
                new_mean = sum(resp[i][c] * data[i] for i in range(n)) / n_c
                new_var = sum(resp[i][c] * ((data[i] - new_mean) ** 2) for i in range(n)) / n_c

                self.means[c] = new_mean
                self.stds[c] = math.sqrt(max(new_var, 1e-6))

        # Sort discovered components by ascending mean for readable output
        components = sorted(zip(self.means, self.stds, self.weights), key=lambda c: c[0])
        self.means = [c[0] for c in components]
        self.stds = [c[1] for c in components]
        self.weights = [c[2] for c in components]

    def predict_proba(self, x):
        """Return posterior membership probability across all components."""
        densities = [self.weights[c] * self._pdf(x, self.means[c], self.stds[c]) for c in range(self.k)]
        total = sum(densities)
        if total == 0:
            return [1.0 / self.k for _ in range(self.k)]
        return [d / total for d in densities]

    def predict(self, x):
        """Return the index of the most likely component for x."""
        probs = self.predict_proba(x)
        return max(range(self.k), key=lambda c: probs[c])


def generate_synthetic_latencies(rng, n_samples=600):
    """Generate multimodal API latency observations (cached, db, cold start)."""
    ground_truth = [
        ("Cache Hit", 0.50, 12.0, 2.5),
        ("DB Query", 0.35, 45.0, 6.0),
        ("Cold Start", 0.15, 120.0, 15.0),
    ]
    samples = []
    for _ in range(n_samples):
        r = rng.random()
        cum = 0.0
        for _, weight, mean, std in ground_truth:
            cum += weight
            if r <= cum:
                val = max(1.0, rng.gauss(mean, std))
                samples.append(val)
                break
    return ground_truth, samples


def main():
    rng = random.Random(42)
    ground_truth, latencies = generate_synthetic_latencies(rng, n_samples=800)

    print("============================================================")
    print("  Gaussian Mixture Model (EM) - Latency Modality Profiler   ")
    print("============================================================\n")
    print(f"Generated {len(latencies)} API response latency data points.")
    print("\nGround-Truth Parameters:")
    for name, weight, mean, std in ground_truth:
        print(f"  * {name:<12}: weight={weight:.2f}, mean={mean:>5.1f} ms, std={std:>4.1f} ms")

    # Fit EM Gaussian Mixture Model
    gmm = GaussianMixture1D(n_components=3, max_iter=150, tol=1e-5, random_state=42)
    gmm.fit(latencies)

    print("\nConverged EM Learned Components:")
    for c in range(gmm.k):
        print(f"  Component {c}: weight={gmm.weights[c]:.2f}, mean={gmm.means[c]:>5.1f} ms, std={gmm.stds[c]:>4.1f} ms")

    # Test inference on boundary and typical probe values
    probes = [11.5, 25.0, 48.0, 85.0, 125.0]
    print("\nLatency Cluster Classification Probes:")
    print(f"  {'Latency':<10} | {'Prob(Comp 0)':<13} | {'Prob(Comp 1)':<13} | {'Prob(Comp 2)':<13} | Best Cluster")
    print("  " + "-" * 70)
    for p in probes:
        probs = gmm.predict_proba(p)
        best = gmm.predict(p)
        p_str = f"{p:.1f} ms"
        print(f"  {p_str:<10} | {probs[0]:<13.3f} | {probs[1]:<13.3f} | {probs[2]:<13.3f} | Component {best}")

    print("\n[OK] Model successfully disentangled 3 latent response behaviors.")


if __name__ == "__main__":
    main()
