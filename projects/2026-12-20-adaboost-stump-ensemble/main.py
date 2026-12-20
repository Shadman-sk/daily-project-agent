import math
import random
from typing import List, Tuple, Dict


class DecisionStump:
    """Weak learner that splits on a single feature threshold."""

    def __init__(self):
        self.feature_idx: int = 0
        self.threshold: float = 0.0
        self.polarity: int = 1  # 1: <= threshold is +1; -1: <= threshold is -1
        self.alpha: float = 0.0

    def predict_single(self, x: List[float]) -> int:
        val = x[self.feature_idx]
        if self.polarity == 1:
            return 1 if val <= self.threshold else -1
        return -1 if val <= self.threshold else 1

    def predict(self, X: List[List[float]]) -> List[int]:
        return [self.predict_single(x) for x in X]


class AdaBoostClassifier:
    """AdaBoost.M1 binary ensemble classifier (-1 vs +1 labels)."""

    def __init__(self, n_estimators: int = 25):
        self.n_estimators = n_estimators
        self.estimators: List[DecisionStump] = []

    def fit(self, X: List[List[float]], y: List[int]) -> List[Dict[str, float]]:
        n_samples = len(X)
        n_features = len(X[0])
        weights = [1.0 / n_samples] * n_samples
        history: List[Dict[str, float]] = []

        for step in range(self.n_estimators):
            best_stump = DecisionStump()
            min_error = float("inf")

            for feature in range(n_features):
                vals = sorted(set(X[i][feature] for i in range(n_samples)))
                thresholds = [
                    (vals[i] + vals[i + 1]) / 2.0 for i in range(len(vals) - 1)
                ]
                if not thresholds:
                    thresholds = [vals[0]]

                for thresh in thresholds:
                    for polarity in (1, -1):
                        error = 0.0
                        for i in range(n_samples):
                            pred = (1 if X[i][feature] <= thresh else -1) if polarity == 1 else (-1 if X[i][feature] <= thresh else 1)
                            if pred != y[i]:
                                error += weights[i]

                        if error < min_error:
                            min_error = error
                            best_stump.feature_idx = feature
                            best_stump.threshold = thresh
                            best_stump.polarity = polarity

            # Numerical stability clamping
            err = max(1e-10, min(min_error, 1.0 - 1e-10))
            alpha = 0.5 * math.log((1.0 - err) / err)
            best_stump.alpha = alpha

            # Update and normalize weights
            norm_sum = 0.0
            for i in range(n_samples):
                pred = best_stump.predict_single(X[i])
                weights[i] *= math.exp(-alpha * y[i] * pred)
                norm_sum += weights[i]
            weights = [w / norm_sum for w in weights]

            self.estimators.append(best_stump)
            history.append({"step": step + 1, "error": err, "alpha": alpha, "feat": best_stump.feature_idx})

        return history

    def decision_function(self, X: List[List[float]]) -> List[float]:
        total_alpha = sum(stump.alpha for stump in self.estimators) or 1.0
        scores = [0.0] * len(X)
        for stump in self.estimators:
            preds = stump.predict(X)
            for i, p in enumerate(preds):
                scores[i] += stump.alpha * p
        return [s / total_alpha for s in scores]

    def predict(self, X: List[List[float]]) -> List[int]:
        return [1 if s >= 0.0 else -1 for s in self.decision_function(X)]

    def feature_importances(self, n_features: int) -> List[float]:
        importances = [0.0] * n_features
        total_weight = sum(s.alpha for s in self.estimators) or 1.0
        for s in self.estimators:
            importances[s.feature_idx] += s.alpha
        return [round(imp / total_weight, 4) for imp in importances]


def generate_synthetic_data(n: int = 240, seed: int = 42) -> Tuple[List[List[float]], List[int]]:
    """Generates a non-linear 4D classification problem with two informative and two noise features."""
    rnd = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        x0 = rnd.uniform(-2.0, 2.0)
        x1 = rnd.uniform(-2.0, 2.0)
        noise_1 = rnd.gauss(0, 1.0)
        noise_2 = rnd.gauss(0, 1.0)
        # Non-linear decision boundary: inner ring vs outer region with slight margin overlap
        label = 1 if (0.5 <= (x0**2 + x1**2) <= 2.2) else -1
        X.append([round(v, 4) for v in (x0, x1, noise_1, noise_2)])
        y.append(label)
    return X, y


def evaluate(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == -1 and p == -1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == -1 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == -1)
    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    print("=== AdaBoost.M1 Classifier Demo (Decision Stumps) ===\n")
    X, y = generate_synthetic_data(n=260, seed=123)
    split = int(len(X) * 0.75)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    feature_names = ["x0 (radial)", "x1 (radial)", "noise_1", "noise_2"]
    clf = AdaBoostClassifier(n_estimators=20)
    history = clf.fit(X_train, y_train)

    print("Training Iteration Highlights (5-step intervals):")
    print("Iter | Feature Used | Stump Error | Weight (Alpha)")
    print("-" * 46)
    for row in history[::5] + [history[-1]]:
        feat_name = feature_names[row['feat']]
        print(f"{row['step']:4d} | {feat_name:12s} | {row['error']:11.4f} | {row['alpha']:14.4f}")

    # Test Evaluation
    y_pred = clf.predict(X_test)
    metrics = evaluate(y_test, y_pred)
    print("\nTest Set Metrics (65 holdout samples):")
    for k, v in metrics.items():
        print(f"  {k.capitalize():10s}: {v * 100:.2f}%")

    # Feature Importances
    importances = clf.feature_importances(len(feature_names))
    print("\nFeature Importance Attribution:")
    for name, imp in zip(feature_names, importances):
        bar = "#" * int(imp * 40)
        print(f"  {name:12s} [{imp:6.2%}] {bar}")

    # Margin Analysis
    margins = [y_true * score for y_true, score in zip(y_test, clf.decision_function(X_test))]
    confident_correct = sum(1 for m in margins if m > 0.2)
    misclassified = sum(1 for m in margins if m < 0.0)
    print(f"\nSample Margin Distribution:")
    print(f"  Mean Normalized Margin: {sum(margins)/len(margins):+.4f}")
    print(f"  Confident Correct (>0.2): {confident_correct}/{len(y_test)}")
    print(f"  Misclassified (<0.0):     {misclassified}/{len(y_test)}")


if __name__ == "__main__":
    main()
