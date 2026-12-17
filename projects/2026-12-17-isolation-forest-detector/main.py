import math
import random
from typing import List, Optional


def c_factor(n: int) -> float:
    """Average path length of unsuccessful search in a Binary Search Tree (BST)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    euler_mascheroni = 0.5772156649
    return 2.0 * (math.log(n - 1) + euler_mascheroni) - (2.0 * (n - 1) / n)


class Node:
    def __init__(self, left=None, right=None, split_feature: Optional[int] = None, split_value: Optional[float] = None, size: int = 0):
        self.left = left
        self.right = right
        self.split_feature = split_feature
        self.split_value = split_value
        self.size = size
        self.is_leaf = left is None and right is None


class IsolationTree:
    def __init__(self, max_depth: int):
        self.max_depth = max_depth
        self.root: Optional[Node] = None

    def fit(self, data: List[List[float]], current_depth: int = 0) -> Node:
        n_samples = len(data)
        if n_samples <= 1 or current_depth >= self.max_depth:
            return Node(size=n_samples)

        n_features = len(data[0])
        feat_idx = random.randrange(n_features)
        feat_values = [row[feat_idx] for row in data]
        min_v, max_v = min(feat_values), max(feat_values)

        if min_v == max_v:
            return Node(size=n_samples)

        split_val = random.uniform(min_v, max_v)
        left_data = [row for row in data if row[feat_idx] < split_val]
        right_data = [row for row in data if row[feat_idx] >= split_val]

        left_node = self.fit(left_data, current_depth + 1)
        right_node = self.fit(right_data, current_depth + 1)
        return Node(left=left_node, right=right_node, split_feature=feat_idx, split_value=split_val, size=n_samples)

    def path_length(self, x: List[float], node: Node, current_depth: int = 0) -> float:
        if node.is_leaf:
            return current_depth + c_factor(node.size)
        if x[node.split_feature] < node.split_value:
            return self.path_length(x, node.left, current_depth + 1)
        return self.path_length(x, node.right, current_depth + 1)


class IsolationForest:
    """Ensemble of Isolation Trees for unsupervised anomaly detection."""

    def __init__(self, n_estimators: int = 100, max_samples: int = 256, seed: int = 42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.seed = seed
        self.trees: List[IsolationTree] = []
        self.c_norm: float = 1.0

    def fit(self, data: List[List[float]]) -> "IsolationForest":
        random.seed(self.seed)
        n_samples = len(data)
        subsample_size = min(self.max_samples, n_samples)
        max_depth = math.ceil(math.log2(max(subsample_size, 2)))
        self.c_norm = c_factor(subsample_size)

        self.trees = []
        for _ in range(self.n_estimators):
            subsample = random.sample(data, subsample_size)
            itree = IsolationTree(max_depth=max_depth)
            itree.root = itree.fit(subsample)
            self.trees.append(itree)
        return self

    def score_sample(self, x: List[float]) -> float:
        """Returns anomaly score in [0, 1]. Values > 0.6 strongly indicate anomalies."""
        if not self.trees or self.c_norm == 0:
            return 0.5
        avg_path = sum(t.path_length(x, t.root) for t in self.trees) / len(self.trees)
        return 2.0 ** (- (avg_path / self.c_norm))

    def predict(self, data: List[List[float]], threshold: float = 0.6) -> List[int]:
        """Returns -1 for anomaly, 1 for inlier."""
        return [-1 if self.score_sample(x) >= threshold else 1 for x in data]


def main():
    # Generate normal cluster around (10.0, 10.0) with slight jitter
    random.seed(1337)
    normal_data = [
        [10.0 + random.gauss(0, 1.2), 10.0 + random.gauss(0, 1.2)]
        for _ in range(120)
    ]

    # Injected known outliers
    outliers = [
        [25.0, 25.0],
        [-5.0, 11.0],
        [11.0, 30.0],
        [0.0, 0.0]
    ]

    dataset = normal_data + outliers
    print(f"Training Isolation Forest on {len(dataset)} samples (120 inliers + {len(outliers)} synthetic outliers)...\n")

    iso_forest = IsolationForest(n_estimators=100, max_samples=64, seed=42)
    iso_forest.fit(dataset)

    # Evaluate on a mixed probe set
    test_cases = [
        ("Dense Inlier A", [10.1, 9.8]),
        ("Dense Inlier B", [11.2, 10.5]),
        ("Mild Edge Point", [13.8, 13.5]),
        ("Extreme Outlier 1", [25.0, 25.0]),
        ("Extreme Outlier 2", [0.0, 0.0]),
        ("Remote Outlier 3", [-12.0, 40.0]),
    ]

    print(f"{'Sample Description':<20} | {'Coordinates':<16} | {'Score':<8} | {'Status'}")
    print("-" * 58)
    for desc, pt in test_cases:
        score = iso_forest.score_sample(pt)
        status = "ANOMALY" if score >= 0.60 else "INLIER"
        coords = f"({pt[0]:5.1f}, {pt[1]:5.1f})"
        print(f"{desc:<20} | {coords:<16} | {score:6.4f} | {status}")


if __name__ == "__main__":
    main()
