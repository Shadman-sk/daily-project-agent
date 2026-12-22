import bisect
import math
import random


class IsotonicCalibrator:
    """Non-parametric isotonic regressor via the Pool-Adjacent-Violators Algorithm (PAVA).
    Guarantees monotonic mapping from raw classifier scores to calibrated probabilities.
    """
    def __init__(self, out_bounds=(0.0, 1.0)):
        self.out_bounds = out_bounds
        self.x_thresholds = []
        self.y_values = []

    def fit(self, scores, labels):
        # Sort samples by input score
        sorted_pairs = sorted(zip(scores, labels), key=lambda p: p[0])
        x_sorted = [p[0] for p in sorted_pairs]
        y_sorted = [float(p[1]) for p in sorted_pairs]

        # Each block: [count, sum_y, mean_y, min_x, max_x]
        blocks = []
        for x, y in zip(x_sorted, y_sorted):
            cur = [1, y, y, x, x]
            while blocks and blocks[-1][2] > cur[2]:
                prev = blocks.pop()
                new_cnt = prev[0] + cur[0]
                new_sum = prev[1] + cur[1]
                cur = [new_cnt, new_sum, new_sum / new_cnt, prev[3], cur[4]]
            blocks.append(cur)

        # Store rightmost x of each pool and its calibrated y value
        self.x_thresholds = [b[4] for b in blocks]
        lo, hi = self.out_bounds
        self.y_values = [max(lo, min(hi, b[2])) for b in blocks]
        return self

    def predict_one(self, score):
        if not self.x_thresholds:
            return 0.5
        idx = bisect.bisect_left(self.x_thresholds, score)
        if idx >= len(self.y_values):
            return self.y_values[-1]
        return self.y_values[idx]

    def predict(self, scores):
        return [self.predict_one(s) for s in scores]


def brier_score(y_true, y_prob):
    """Mean squared error of probabilistic predictions."""
    return sum((yt - yp) ** 2 for yt, yp in zip(y_true, y_prob)) / len(y_true)


def compute_calibration_bins(y_true, y_prob, n_bins=10):
    """Partition predictions into equal-width bins to compute ECE and reliability stats."""
    bins = [[] for _ in range(n_bins)]
    for yt, yp in zip(y_true, y_prob):
        b_idx = min(int(yp * n_bins), n_bins - 1)
        bins[b_idx].append((yt, yp))

    total = len(y_true)
    ece = 0.0
    bin_stats = []
    for idx, b in enumerate(bins):
        low = idx / n_bins
        high = (idx + 1) / n_bins
        if not b:
            bin_stats.append((low, high, 0, None, None))
            continue
        cnt = len(b)
        acc = sum(p[0] for p in b) / cnt
        conf = sum(p[1] for p in b) / cnt
        ece += (cnt / total) * abs(acc - conf)
        bin_stats.append((low, high, cnt, conf, acc))
    return ece, bin_stats


def print_reliability_diagram(bin_stats, title):
    print(f"\n=== {title} ===")
    print(f" Bin Range  | Count |  Conf  |  Acc   | Calibration Gap (|Conf - Acc|)")
    print("-" * 68)
    for low, high, cnt, conf, acc in bin_stats:
        if cnt == 0:
            print(f" [{low:.1f}, {high:.1f}) | {cnt:5d} |   --   |   --   | (empty bin)")
            continue
        gap = conf - acc
        bar = "#" * int(round(abs(gap) * 25))
        sign = "+" if gap >= 0 else "-"
        print(f" [{low:.1f}, {high:.1f}) | {cnt:5d} | {conf:6.3f} | {acc:6.3f} | {sign}{abs(gap):.3f} {bar}")


def generate_synthetic_data(n_samples, seed=42):
    """Generate realistic labels and distorted overconfident model outputs."""
    rng = random.Random(seed)
    scores, labels = [], []
    for _ in range(n_samples):
        z = rng.gauss(0.0, 1.2)
        true_prob = 1.0 / (1.0 + math.exp(-z))
        label = 1 if rng.random() < true_prob else 0
        # Simulate an overconfident classifier (temperature T = 0.4)
        overconfident_prob = 1.0 / (1.0 + math.exp(-2.5 * z))
        scores.append(round(overconfident_prob, 4))
        labels.append(label)
    return scores, labels


def main():
    print("Simulating overconfident binary classifier predictions...")
    train_scores, train_y = generate_synthetic_data(1200, seed=101)
    test_scores, test_y = generate_synthetic_data(800, seed=202)

    # Evaluate raw uncalibrated predictions
    raw_ece, raw_bins = compute_calibration_bins(test_y, test_scores)
    raw_brier = brier_score(test_y, test_scores)

    # Fit Isotonic Calibrator via PAVA
    calibrator = IsotonicCalibrator().fit(train_scores, train_y)
    cal_scores = calibrator.predict(test_scores)

    # Evaluate calibrated predictions
    cal_ece, cal_bins = compute_calibration_bins(test_y, cal_scores)
    cal_brier = brier_score(test_y, cal_scores)

    print_reliability_diagram(raw_bins, "UNRELIABLE / OVERCONFIDENT (Test Set)")
    print_reliability_diagram(cal_bins, "CALIBRATED VIA PAVA (Test Set)")

    print("\n=== Calibration Summary (Held-out Test Set) ===")
    print(f"  Expected Calibration Error (ECE): {raw_ece:.4f} -> {cal_ece:.4f} "
          f"({((cal_ece - raw_ece) / raw_ece) * 100:+.1f}%)")
    print(f"  Brier Score (Mean Squared Error): {raw_brier:.4f} -> {cal_brier:.4f} "
          f"({((cal_brier - raw_brier) / raw_brier) * 100:+.1f}%)")
    print(f"  Unique step segments learned:     {len(calibrator.y_values)}")


if __name__ == "__main__":
    main()
