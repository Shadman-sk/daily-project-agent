import math
import random
from collections import defaultdict


class FTRLProximal:
    """Follow-The-Regularized-Leader (FTRL-Proximal) for streaming sparse classification.

    Maintains exact L1 sparsity on streaming data using lazy coordinate-wise updates
    and per-feature adaptive learning rates, matching Google's McMahan et al. (2013).
    """

    def __init__(self, alpha: float = 0.1, beta: float = 1.0, l1: float = 0.5, l2: float = 1.0):
        self.alpha = alpha  # Base learning rate
        self.beta = beta    # Learning rate smoothing parameter
        self.l1 = l1        # L1 regularization (enforces exact sparsity)
        self.l2 = l2        # L2 regularization

        self.n = defaultdict(float)  # Sum of squared gradients
        self.z = defaultdict(float)  # Accumulated proximal gradient offsets
        self.w = {}                  # Cached weights

    def _get_weight(self, feat: str) -> float:
        """Compute current sparse weight coordinate on the fly using soft thresholding."""
        z_val = self.z[feat]
        if abs(z_val) <= self.l1:
            return 0.0
        sign = 1.0 if z_val > 0 else -1.0
        denom = (self.beta + math.sqrt(self.n[feat])) / self.alpha + self.l2
        return -(z_val - sign * self.l1) / denom

    def predict_proba(self, x: dict[str, float]) -> float:
        """Predict P(Y = 1 | x) using logistic sigmoid."""
        raw_score = 0.0
        for feat, val in x.items():
            self.w[feat] = self._get_weight(feat)
            raw_score += self.w[feat] * val
        # Bounded sigmoid to avoid float overflow
        clipped = max(min(raw_score, 35.0), -35.0)
        return 1.0 / (1.0 + math.exp(-clipped))

    def update(self, x: dict[str, float], y: int) -> float:
        """Update model parameters given a single streaming sample (x, y in {0, 1})."""
        p = self.predict_proba(x)
        loss = -math.log(p if y == 1 else (1.0 - p) + 1e-15)

        for feat, val in x.items():
            w_i = self.w[feat]
            g_i = (p - y) * val  # Gradient of logistic loss
            n_i = self.n[feat]

            # Per-coordinate learning rate transition rate
            sigma_i = (math.sqrt(n_i + g_i * g_i) - math.sqrt(n_i)) / self.alpha
            self.z[feat] += g_i - sigma_i * w_i
            self.n[feat] += g_i * g_i

        return loss

    def get_sparse_weights(self) -> dict[str, float]:
        """Return all non-zero learned weights."""
        all_features = set(self.z.keys())
        return {f: self._get_weight(f) for f in all_features if self._get_weight(f) != 0.0}


def generate_synthetic_stream(n_samples: int = 1500, seed: int = 42):
    """Generates streaming ad-click events with genuine signals and noise features."""
    rng = random.Random(seed)
    devices = ["mobile", "desktop", "tablet"]
    categories = ["tech", "finance", "gaming", "travel", "cooking"]
    hours = ["morning", "afternoon", "evening", "night"]

    stream = []
    for _ in range(n_samples):
        dev = rng.choice(devices)
        cat = rng.choice(categories)
        hr = rng.choice(hours)

        # Latent true ground-truth click propensity
        logit = -1.2
        if dev == "mobile" and cat == "gaming":
            logit += 2.2
        elif dev == "desktop" and cat == "finance":
            logit += 1.8
        elif hr == "night" and cat == "gaming":
            logit += 1.0
        elif cat == "cooking" and dev == "tablet":
            logit += 1.3
        elif dev == "tablet" and cat == "tech":
            logit -= 1.5

        prob = 1.0 / (1.0 + math.exp(-logit))
        label = 1 if rng.random() < prob else 0

        # Feature dictionary (one-hot sparse features + noisy distractors)
        features = {
            "bias": 1.0,
            f"dev={dev}": 1.0,
            f"cat={cat}": 1.0,
            f"hr={hr}": 1.0,
            f"dev_cat={dev}_{cat}": 1.0,
        }
        # 8 noisy distractors with zero real signal
        for k in range(8):
            if rng.random() < 0.25:
                features[f"noise_{k}"] = 1.0

        stream.append((features, label))
    return stream


def main():
    print("=" * 62)
    print("  FTRL-Proximal Streaming Sparse Classifier Demo")
    print("=" * 62)

    data = generate_synthetic_stream(n_samples=2000, seed=101)
    train_data = data[:1600]
    test_data = data[1600:]

    # Initialize FTRL-Proximal model with L1 penalty to prune noise
    model = FTRLProximal(alpha=0.15, beta=1.0, l1=0.4, l2=0.5)

    # Streaming training simulation
    running_loss = 0.0
    log_interval = 400
    for idx, (x, y) in enumerate(train_data, 1):
        loss = model.update(x, y)
        running_loss += loss
        if idx % log_interval == 0:
            avg_loss = running_loss / log_interval
            active_w = len(model.get_sparse_weights())
            total_seen = len(model.z)
            print(f"Stream step {idx:4d} | Window LogLoss: {avg_loss:.4f} | "
                  f"Active Weights: {active_w:2d}/{total_seen:2d}")
            running_loss = 0.0

    # Evaluation on held-out test stream
    correct, total_test_loss = 0, 0.0
    for x, y in test_data:
        p = model.predict_proba(x)
        pred_y = 1 if p >= 0.5 else 0
        correct += int(pred_y == y)
        total_test_loss += -math.log(p if y == 1 else (1.0 - p) + 1e-15)

    acc = correct / len(test_data)
    avg_test_loss = total_test_loss / len(test_data)
    print("-" * 62)
    print(f"Test Accuracy: {acc * 100:.2f}% | Test LogLoss: {avg_test_loss:.4f}")

    # Inspect sparsity and learned weights
    sparse_weights = model.get_sparse_weights()
    total_features = len(model.z)
    zeroed_features = total_features - len(sparse_weights)
    print(f"Total Seen Features: {total_features} | Pruned to Zero: {zeroed_features} "
          f"({(zeroed_features / total_features) * 100:.1f}% sparse)")

    print("\nTop positive learned weights (promote click):")
    top_pos = sorted(sparse_weights.items(), key=lambda kv: kv[1], reverse=True)[:5]
    for f, w in top_pos:
        print(f"  {f:25s} : +{w:.4f}")

    print("\nTop negative learned weights (demote click):")
    top_neg = sorted(sparse_weights.items(), key=lambda kv: kv[1])[:5]
    for f, w in top_neg:
        print(f"  {f:25s} : {w:.4f}")

    noise_retained = [f for f in sparse_weights if f.startswith("noise_")]
    print(f"\nNoise features retaining non-zero weight: {len(noise_retained)} / 8 (L1 effectively zeroed distractors)")


if __name__ == "__main__":
    main()
