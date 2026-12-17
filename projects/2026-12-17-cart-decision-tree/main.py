from collections import Counter
import math
import random

class Node:
    """Represents a decision node or leaf in the CART tree."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None, impurity=0.0, n_samples=0):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.impurity = impurity
        self.n_samples = n_samples

    @property
    def is_leaf(self):
        return self.value is not None


class DecisionTreeClassifier:
    """Binary CART decision tree using Gini impurity."""
    def __init__(self, max_depth=4, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.n_features = 0
        self.importances_ = []

    def _gini(self, y):
        if not y:
            return 0.0
        n = len(y)
        counts = Counter(y).values()
        return 1.0 - sum((count / n) ** 2 for count in counts)

    def _best_split(self, X, y):
        best_gain = -1.0
        best_feat, best_thresh = None, None
        current_impurity = self._gini(y)
        n = len(y)

        for f in range(self.n_features):
            # Extract unique values to test candidate thresholds
            values = sorted(set(row[f] for row in X))
            for i in range(len(values) - 1):
                thresh = (values[i] + values[i + 1]) / 2.0
                left_y = [y[idx] for idx in range(n) if X[idx][f] <= thresh]
                right_y = [y[idx] for idx in range(n) if X[idx][f] > thresh]

                if not left_y or not right_y:
                    continue

                p_left = len(left_y) / n
                gain = current_impurity - (p_left * self._gini(left_y) + (1.0 - p_left) * self._gini(right_y))
                if gain > best_gain:
                    best_gain = gain
                    best_feat = f
                    best_thresh = thresh

        return best_feat, best_thresh, best_gain

    def _build_tree(self, X, y, depth=0):
        n_samples = len(y)
        node_impurity = self._gini(y)
        majority_class = Counter(y).most_common(1)[0][0]

        # Stop condition: pure node, max depth, or insufficient samples
        if node_impurity == 0.0 or depth >= self.max_depth or n_samples < self.min_samples_split:
            return Node(value=majority_class, impurity=node_impurity, n_samples=n_samples)

        feat, thresh, gain = self._best_split(X, y)
        if feat is None or gain <= 1e-7:
            return Node(value=majority_class, impurity=node_impurity, n_samples=n_samples)

        # Track feature importance proportional to impurity reduction
        self.importances_[feat] += gain * (n_samples / self._total_samples)

        left_idx = [i for i in range(n_samples) if X[i][feat] <= thresh]
        right_idx = [i for i in range(n_samples) if X[i][feat] > thresh]

        left_node = self._build_tree([X[i] for i in left_idx], [y[i] for i in left_idx], depth + 1)
        right_node = self._build_tree([X[i] for i in right_idx], [y[i] for i in right_idx], depth + 1)
        return Node(feature=feat, threshold=thresh, left=left_node, right=right_node,
                    impurity=node_impurity, n_samples=n_samples)

    def fit(self, X, y):
        self.n_features = len(X[0])
        self._total_samples = len(y)
        self.importances_ = [0.0] * self.n_features
        self.root = self._build_tree(X, y)
        total_imp = sum(self.importances_)
        if total_imp > 0:
            self.importances_ = [imp / total_imp for imp in self.importances_]
        return self

    def _predict_row(self, node, row):
        if node.is_leaf:
            return node.value
        if row[node.feature] <= node.threshold:
            return self._predict_row(node.left, row)
        return self._predict_row(node.right, row)

    def predict(self, X):
        return [self._predict_row(self.root, row) for row in X]

    def print_tree(self, node=None, depth=0, feature_names=None, prefix="R: "):
        node = node or self.root
        indent = "  " * depth
        if node.is_leaf:
            print(f"{indent}{prefix}-> Predict: {node.value} (samples={node.n_samples}, gini={node.impurity:.2f})")
            return
        f_name = feature_names[node.feature] if feature_names else f"F{node.feature}"
        print(f"{indent}{prefix}[{f_name} <= {node.threshold:.2f}] (samples={node.n_samples}, gini={node.impurity:.2f})")
        self.print_tree(node.left, depth + 1, feature_names, prefix="T: ")
        self.print_tree(node.right, depth + 1, feature_names, prefix="F: ")


def generate_synthetic_data(n_samples=160, seed=42):
    random.seed(seed)
    data, labels = [], []
    for _ in range(n_samples):
        age = random.uniform(18, 75)
        income = random.uniform(20, 150)
        credit_score = random.uniform(400, 850)
        # Target logic: higher income & credit score lowers default risk
        score = (credit_score / 850) * 0.6 + (income / 150) * 0.4 + random.gauss(0, 0.08)
        label = "Approve" if score > 0.55 and age >= 21 else "Deny"
        data.append([round(age, 1), round(income, 1), round(credit_score, 1)])
        labels.append(label)
    return data, labels


def main():
    feature_names = ["Age", "Annual Income ($k)", "Credit Score"]
    X, y = generate_synthetic_data()

    # 75/25 Train-Test Split
    split = int(0.75 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    clf = DecisionTreeClassifier(max_depth=3, min_samples_split=4)
    clf.fit(X_train, y_train)

    print("=" * 60)
    print("CART DECISION TREE STRUCTURE")
    print("=" * 60)
    clf.print_tree(feature_names=feature_names)

    # Evaluation
    preds = clf.predict(X_test)
    correct = sum(p == t for p, t in zip(preds, y_test))
    acc = (correct / len(y_test)) * 100

    print("\n" + "=" * 60)
    print(f"TEST EVALUATION (Samples: {len(y_test)})")
    print(f"Accuracy: {acc:.2f}%")
    print("-" * 60)
    print("FEATURE IMPORTANCES (Normalized Gini Reduction):")
    for name, imp in zip(feature_names, clf.importances_):
        bar = "#" * int(imp * 30)
        print(f"  {name:<20}: {imp:6.2%} | {bar}")


if __name__ == "__main__":
    main()
