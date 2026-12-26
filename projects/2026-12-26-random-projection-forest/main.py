import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def dist_sq(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


class RPTreeNode:
    def __init__(self, is_leaf=False):
        self.is_leaf = is_leaf
        self.indices = []         # populated if leaf
        self.normal = None        # separating hyperplane normal
        self.offset = 0.0         # projection offset
        self.left = None
        self.right = None


class RPForest:
    """Approximate Nearest Neighbor index using Random Projection Trees (similar to Annoy)."""

    def __init__(self, n_trees=12, max_leaf_size=8, seed=42):
        self.n_trees = n_trees
        self.max_leaf_size = max_leaf_size
        self.rng = random.Random(seed)
        self.trees = []
        self.data = []

    def _build_tree(self, indices):
        node = RPTreeNode()
        if len(indices) <= self.max_leaf_size:
            node.is_leaf = True
            node.indices = indices
            return node

        # Choose two distinct points at random to define a bisecting hyperplane
        idx1, idx2 = self.rng.sample(indices, 2)
        p1, p2 = self.data[idx1], self.data[idx2]
        normal = [b - a for a, b in zip(p1, p2)]
        norm_len = math.sqrt(dot(normal, normal))

        if norm_len < 1e-9:
            # Degenerate case: identical points
            node.is_leaf = True
            node.indices = indices
            return node

        normal = [n / norm_len for n in normal]
        midpoint = [(a + b) / 2.0 for a, b in zip(p1, p2)]
        offset = dot(midpoint, normal)

        left_idx, right_idx = [], []
        for i in indices:
            if dot(self.data[i], normal) - offset < 0:
                left_idx.append(i)
            else:
                right_idx.append(i)

        # Prevent infinite recursion if all points fall on one side
        if not left_idx or not right_idx:
            node.is_leaf = True
            node.indices = indices
            return node

        node.normal = normal
        node.offset = offset
        node.left = self._build_tree(left_idx)
        node.right = self._build_tree(right_idx)
        return node

    def fit(self, data):
        self.data = data
        self.trees = []
        indices = list(range(len(data)))
        for _ in range(self.n_trees):
            self.trees.append(self._build_tree(indices))

    def _traverse(self, node, query):
        curr = node
        while not curr.is_leaf:
            if dot(query, curr.normal) - curr.offset < 0:
                curr = curr.left
            else:
                curr = curr.right
        return curr.indices

    def query(self, query_vec, top_k=5):
        candidates = set()
        for tree in self.trees:
            candidates.update(self._traverse(tree, query_vec))

        scored = [
            (idx, math.sqrt(dist_sq(query_vec, self.data[idx])))
            for idx in candidates
        ]
        scored.sort(key=lambda x: x[1])
        return scored[:top_k], len(candidates)


def brute_force_knn(data, query_vec, top_k=5):
    scored = [(idx, math.sqrt(dist_sq(query_vec, vec))) for idx, vec in enumerate(data)]
    scored.sort(key=lambda x: x[1])
    return scored[:top_k]


def main():
    rng = random.Random(1337)
    dim = 16
    n_samples = 1000
    n_clusters = 5

    # Generate clustered synthetic embeddings
    centroids = [[rng.gauss(0, 5) for _ in range(dim)] for _ in range(n_clusters)]
    data = []
    for _ in range(n_samples):
        c = rng.choice(centroids)
        data.append([val + rng.gauss(0, 0.5) for val in c])

    print(f"Dataset: {n_samples} vectors of dimension {dim}")
    forest = RPForest(n_trees=16, max_leaf_size=10, seed=42)
    forest.fit(data)

    # Evaluate against exact brute-force search over 50 test queries
    test_queries = [
        [rng.gauss(0, 5) + rng.gauss(0, 0.5) for _ in range(dim)]
        for _ in range(50)
    ]

    top_k = 5
    total_recall = 0.0
    total_candidates = 0

    for q in test_queries:
        ann_results, n_cand = forest.query(q, top_k=top_k)
        exact_results = brute_force_knn(data, q, top_k=top_k)

        ann_ids = {idx for idx, _ in ann_results}
        exact_ids = {idx for idx, _ in exact_results}
        recall = len(ann_ids & exact_ids) / top_k

        total_recall += recall
        total_candidates += n_cand

    avg_recall = total_recall / len(test_queries)
    avg_inspected = total_candidates / len(test_queries)
    pruned_pct = 100.0 * (1.0 - avg_inspected / n_samples)

    print(f"\nANN Benchmark (Top-{top_k}):")
    print(f"  Average Recall@{top_k}: {avg_recall * 100:.2f}%")
    print(f"  Average candidates inspected: {avg_inspected:.1f} / {n_samples} ({pruned_pct:.1f}% pruned)")

    # Sample query inspection
    sample_q = test_queries[0]
    ann_res, _ = forest.query(sample_q, top_k=top_k)
    exact_res = brute_force_knn(data, sample_q, top_k=top_k)

    print("\nSample Query Comparison:")
    print("  Rank | RP-Forest (ID, Dist) | Exact Brute-Force (ID, Dist)")
    print("  -----+----------------------+----------------------------")
    for rank in range(top_k):
        ann_id, ann_d = ann_res[rank] if rank < len(ann_res) else (-1, 0.0)
        ex_id, ex_d = exact_res[rank]
        print(f"   {rank + 1:>2}  |  ID {ann_id:>4} ({ann_d:6.3f})     |  ID {ex_id:>4} ({ex_d:6.3f})")


if __name__ == "__main__":
    main()
