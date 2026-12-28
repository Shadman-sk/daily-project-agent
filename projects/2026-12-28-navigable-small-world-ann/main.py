import heapq
import math
import random


def euclidean_dist(v1: list[float], v2: list[float]) -> float:
    """Compute standard Euclidean distance between two vectors."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))


class NavigableSmallWorld:
    """Approximate Nearest Neighbor (ANN) index based on a Navigable Small World graph."""

    def __init__(self, m: int = 4, ef_construction: int = 16):
        self.m = m  # Number of bidirectional connections per inserted node
        self.ef_construction = ef_construction  # Search width during indexing
        self.nodes: dict[int, list[float]] = {}
        self.adj: dict[int, set[int]] = {}
        self.entry_point: int | None = None
        self.dist_evals: int = 0

    def _dist(self, v1: list[float], v2: list[float]) -> float:
        self.dist_evals += 1
        return euclidean_dist(v1, v2)

    def _search_graph(self, query: list[float], ef: int) -> list[tuple[float, int]]:
        """Best-first greedy routing through the proximity graph."""
        if self.entry_point is None:
            return []

        entry = self.entry_point
        d_entry = self._dist(query, self.nodes[entry])

        visited = {entry}
        # Candidate min-heap: (distance, node_id)
        candidates = [(d_entry, entry)]
        # Results max-heap (negated distances) bounded by size ef: (-distance, node_id)
        results = [(-d_entry, entry)]

        while candidates:
            c_dist, c_node = heapq.heappop(candidates)
            worst_dist = -results[0][0]

            # Early stopping: if closest candidate is farther than the worst in full results
            if c_dist > worst_dist and len(results) >= ef:
                break

            for neighbor in self.adj[c_node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    n_dist = self._dist(query, self.nodes[neighbor])
                    worst_dist = -results[0][0]

                    if n_dist < worst_dist or len(results) < ef:
                        heapq.heappush(candidates, (n_dist, neighbor))
                        heapq.heappush(results, (-n_dist, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)

        # Unpack and return sorted by ascending distance
        return sorted([(-d, nid) for d, nid in results], key=lambda x: x[0])

    def insert(self, node_id: int, vector: list[float]) -> None:
        """Insert vector and connect to nearest existing nodes in the NSW graph."""
        self.nodes[node_id] = vector
        self.adj[node_id] = set()

        if self.entry_point is None:
            self.entry_point = node_id
            return

        # Find nearest candidates to form short/long-range navigational links
        candidates = self._search_graph(vector, self.ef_construction)
        connect_targets = [nid for _, nid in candidates[: self.m]]

        for target in connect_targets:
            self.adj[node_id].add(target)
            self.adj[target].add(node_id)

    def search(self, query: list[float], k: int = 5, ef_search: int = 24) -> list[tuple[float, int]]:
        """Find k nearest neighbors to the query vector with given search beam width."""
        self.dist_evals = 0
        candidates = self._search_graph(query, max(ef_search, k))
        return candidates[:k]


def brute_force_knn(query: list[float], nodes: dict[int, list[float]], k: int) -> list[tuple[float, int]]:
    """Exact k-nearest neighbor search via exhaustive linear scan."""
    all_dists = [(euclidean_dist(query, vec), nid) for nid, vec in nodes.items()]
    return sorted(all_dists, key=lambda x: x[0])[:k]


def main():
    random.seed(42)
    dims = 16
    n_points = 500
    k = 5

    print(f"[1/3] Building NSW index with {n_points} vectors in {dims} dimensions...")
    dataset = {
        i: [random.gauss(0, 1) for _ in range(dims)] for i in range(n_points)
    }

    index = NavigableSmallWorld(m=6, ef_construction=32)
    for nid, vec in dataset.items():
        index.insert(nid, vec)

    print(f"  Index constructed. Avg node degree: {sum(len(v) for v in index.adj.values()) / n_points:.1f}")

    print("\n[2/3] Evaluating search accuracy against exact brute-force over 30 test queries...")
    n_queries = 30
    recalls = []
    eval_counts = []

    for _ in range(n_queries):
        query = [random.gauss(0, 1) for _ in range(dims)]
        exact_results = brute_force_knn(query, dataset, k=k)
        exact_ids = {nid for _, nid in exact_results}

        ann_results = index.search(query, k=k, ef_search=32)
        ann_ids = {nid for _, nid in ann_results}

        recalls.append(len(exact_ids & ann_ids) / k)
        eval_counts.append(index.dist_evals)

    mean_recall = sum(recalls) / len(recalls)
    mean_evals = sum(eval_counts) / len(eval_counts)
    print(f"  Average Recall@{k}: {mean_recall * 100:.2f}%")
    print(f"  Avg distance evaluations per query: {mean_evals:.1f} / {n_points} ({mean_evals / n_points * 100:.1f}% of brute force)")

    print("\n[3/3] Detailed inspection of a single query:")
    sample_query = [random.gauss(0, 1) for _ in range(dims)]
    exact = brute_force_knn(sample_query, dataset, k=k)
    ann = index.search(sample_query, k=k, ef_search=32)

    print("  Rank | Exact (ID, Dist)       | NSW-ANN (ID, Dist)     | Match")
    print("  " + "-" * 58)
    for r in range(k):
        e_dist, e_id = exact[r]
        a_dist, a_id = ann[r]
        match_str = "MATCH" if e_id == a_id else "diff"
        print(f"  {r + 1:>4} | Node {e_id:>3} ({e_dist:.4f})     | Node {a_id:>3} ({a_dist:.4f})     | {match_str}")


if __name__ == "__main__":
    main()
