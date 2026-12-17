import math
from typing import List, Tuple, Dict, Optional


def euclidean(p1: List[float], p2: List[float]) -> float:
    """Compute Euclidean distance between two vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


class ClusterNode:
    """Node in the hierarchical clustering dendrogram."""
    def __init__(self, node_id: int, left=None, right=None, dist: float = 0.0, label: str = ""):
        self.id = node_id
        self.left = left
        self.right = right
        self.dist = dist
        self.label = label
        self.elements: List[int] = (left.elements + right.elements) if left and right else [node_id]

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class AgglomerativeClusterer:
    """Agglomerative (bottom-up) hierarchical clustering with multiple linkages."""
    def __init__(self, linkage: str = "average"):
        if linkage not in ("single", "complete", "average"):
            raise ValueError(f"Unsupported linkage '{linkage}'. Use 'single', 'complete', or 'average'.")
        self.linkage = linkage
        self.root: Optional[ClusterNode] = None
        self.nodes: Dict[int, ClusterNode] = {}
        self.history: List[Tuple[int, int, float, int]] = []

    def _cluster_distance(self, c1: ClusterNode, c2: ClusterNode, dist_matrix: Dict[Tuple[int, int], float]) -> float:
        dists = [dist_matrix[min(i, j), max(i, j)] for i in c1.elements for j in c2.elements]
        if self.linkage == "single":
            return min(dists)
        elif self.linkage == "complete":
            return max(dists)
        return sum(dists) / len(dists)

    def fit(self, data: List[List[float]], labels: Optional[List[str]] = None) -> "AgglomerativeClusterer":
        n = len(data)
        labels = labels or [f"P{i}" for i in range(n)]
        self.nodes = {i: ClusterNode(i, label=labels[i]) for i in range(n)}
        dist_matrix = {(min(i, j), max(i, j)): euclidean(data[i], data[j]) for i in range(n) for j in range(i + 1, n)}

        active_ids = list(range(n))
        next_id = n

        while len(active_ids) > 1:
            best_pair = (active_ids[0], active_ids[1])
            min_dist = float("inf")
            for i in range(len(active_ids)):
                for j in range(i + 1, len(active_ids)):
                    id1, id2 = active_ids[i], active_ids[j]
                    d = self._cluster_distance(self.nodes[id1], self.nodes[id2], dist_matrix)
                    if d < min_dist:
                        min_dist = d
                        best_pair = (id1, id2)

            id1, id2 = best_pair
            merged = ClusterNode(next_id, self.nodes[id1], self.nodes[id2], dist=round(min_dist, 3))
            self.nodes[next_id] = merged
            self.history.append((id1, id2, merged.dist, len(merged.elements)))
            active_ids.remove(id1)
            active_ids.remove(id2)
            active_ids.append(next_id)
            next_id += 1

        self.root = self.nodes[active_ids[0]]
        return self

    def cut(self, k: int) -> Dict[str, int]:
        """Extract flat cluster assignments for exactly k clusters."""
        if not self.root:
            raise RuntimeError("Call fit() before cut().")
        clusters = [self.root]
        while len(clusters) < k:
            clusters.sort(key=lambda n: n.dist if not n.is_leaf() else -1.0, reverse=True)
            node = clusters.pop(0)
            if node.is_leaf():
                clusters.append(node)
                break
            clusters.extend([node.left, node.right])

        assignments = {}
        for cluster_idx, cl in enumerate(sorted(clusters, key=lambda c: min(c.elements))):
            for elem_id in cl.elements:
                assignments[self.nodes[elem_id].label] = cluster_idx + 1
        return assignments

    def format_dendrogram(self, node: Optional[ClusterNode] = None, prefix: str = "", is_tail: bool = True) -> str:
        """Render an ASCII dendrogram representation."""
        curr = node or self.root
        if curr is None:
            return ""
        connector = "└── " if is_tail else "├── "
        info = f"{curr.label}" if curr.is_leaf() else f"[d={curr.dist:.2f}, n={len(curr.elements)}]"
        lines = [f"{prefix}{connector}{info}"]
        if not curr.is_leaf():
            sub_prefix = prefix + ("    " if is_tail else "│   ")
            lines.append(self.format_dendrogram(curr.left, sub_prefix, False))
            lines.append(self.format_dendrogram(curr.right, sub_prefix, True))
        return "\n".join(lines)


def main():
    # Customer behavioral profiles: [Annual Income ($k), Spending Score (1-100)]
    customers = [
        ("Alice",   [15.0, 39.0]),
        ("Bob",     [16.0, 81.0]),
        ("Carol",   [17.0, 77.0]),
        ("David",   [19.0, 40.0]),
        ("Eve",     [75.0, 85.0]),
        ("Frank",   [78.0, 89.0]),
        ("Grace",   [82.0, 15.0]),
        ("Heidi",   [85.0, 19.0]),
    ]
    labels = [c[0] for c in customers]
    vectors = [c[1] for c in customers]

    print("============================================================")
    print(" Hierarchical Agglomerative Clustering (Linkage: average)   ")
    print("============================================================")
    clusterer = AgglomerativeClusterer(linkage="average")
    clusterer.fit(vectors, labels=labels)

    print("\nMerge History:")
    print(f" {'Step':<5} {'Cluster A':<15} {'Cluster B':<15} {'Distance':<10} {'Size':<5}")
    print("-" * 52)
    for step, (a, b, dist, sz) in enumerate(clusterer.history, start=1):
        lbl_a = clusterer.nodes[a].label or f"Node_{a}"
        lbl_b = clusterer.nodes[b].label or f"Node_{b}"
        print(f" {step:<5} {lbl_a:<15} {lbl_b:<15} {dist:<10.2f} {sz:<5}")

    print("\nASCII Dendrogram:")
    print(clusterer.format_dendrogram())

    print("\nFlat Cluster Partitioning (k = 3):")
    assignments = clusterer.cut(k=3)
    for name, cluster_id in sorted(assignments.items()):
        vec = next(v for n, v in customers if n == name)
        print(f"  {name:<8} -> Cluster {cluster_id}  (Income=${vec[0]}k, Spending={vec[1]})")


if __name__ == "__main__":
    main()
