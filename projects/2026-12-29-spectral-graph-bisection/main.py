import math
import random
from typing import Dict, List, Set, Tuple


class SpectralBisector:
    """Spectral graph bisection using algebraic connectivity and the Fiedler vector.

    Computes the second-smallest eigenvector of the unnormalized graph Laplacian
    L = D - A via shifted, deflated power iteration without external linear
    algebra dependencies.
    """

    def __init__(self, adj: Dict[str, List[str]]):
        # Ensure symmetric graph representation
        self.adj: Dict[str, Set[str]] = {u: set(neighbors) for u, neighbors in adj.items()}
        for u, neighbors in adj.items():
            for v in neighbors:
                self.adj.setdefault(v, set()).add(u)
        self.nodes: List[str] = sorted(self.adj.keys())
        self.n = len(self.nodes)
        self.node_to_idx = {u: i for i, u in enumerate(self.nodes)}

    def compute_fiedler(self, max_iter: int = 500, tol: float = 1e-8) -> Tuple[float, Dict[str, float]]:
        """Finds algebraic connectivity (lambda_2) and the Fiedler vector v_2.

        Applies power iteration to shifted matrix B = mu * I - L, where mu >= 2 * d_max.
        Projecting out the constant vector (null space of L) isolates lambda_2.
        """
        n = self.n
        deg = [len(self.adj[u]) for u in self.nodes]
        max_deg = max(deg) if deg else 1
        mu = 2.0 * max_deg + 1.0  # Guarantees B is positive semi-definite

        # Initialize deterministic pseudo-random unit vector orthogonal to 1
        rng = random.Random(42)
        v = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        mean_v = sum(v) / n
        v = [x - mean_v for x in v]
        norm_v = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / norm_v for x in v]

        for _ in range(max_iter):
            # Compute w = B * v = (mu * I - D + A) * v
            w = [0.0] * n
            for i, u in enumerate(self.nodes):
                neighbor_sum = sum(v[self.node_to_idx[nbr]] for nbr in self.adj[u])
                w[i] = (mu - deg[i]) * v[i] + neighbor_sum

            # Deflation: project out constant nullspace component (eigenvector for lambda_1 = 0)
            mean_w = sum(w) / n
            w = [x - mean_w for x in w]
            norm_w = math.sqrt(sum(x * x for x in w))
            if norm_w > 0:
                w = [x / norm_w for x in w]

            # Convergence check
            diff = math.sqrt(sum((w[i] - v[i]) ** 2 for i in range(n)))
            diff_neg = math.sqrt(sum((w[i] + v[i]) ** 2 for i in range(n)))
            v = w
            if min(diff, diff_neg) < tol:
                break

        # Exact Rayleigh quotient: lambda_2 = v^T * L * v
        lambda_2 = 0.0
        for u in self.nodes:
            i = self.node_to_idx[u]
            for nbr in self.adj[u]:
                j = self.node_to_idx[nbr]
                if i < j:
                    lambda_2 += (v[i] - v[j]) ** 2

        return lambda_2, {node: v[self.node_to_idx[node]] for node in self.nodes}

    def bisect(self, use_median: bool = False) -> Tuple[Set[str], Set[str], Dict[str, float]]:
        """Partitions nodes into two sets A and B based on the Fiedler vector threshold."""
        _, fiedler = self.compute_fiedler()
        if use_median:
            median_val = sorted(fiedler.values())[len(fiedler) // 2]
            part_a = {u for u, val in fiedler.items() if val < median_val}
        else:
            part_a = {u for u, val in fiedler.items() if val < 0.0}

        part_b = set(self.nodes) - part_a
        # Fallback if partition ended up empty
        if not part_a or not part_b:
            med = sorted(fiedler.values())[len(fiedler) // 2]
            part_a = {u for u, val in fiedler.items() if val <= med}
            part_b = set(self.nodes) - part_a
        return part_a, part_b, fiedler

    def evaluate_cut(self, part_a: Set[str], part_b: Set[str]) -> Tuple[int, float]:
        """Calculates cut size (number of boundary edges) and conductance phi."""
        cut_edges = 0
        vol_a = sum(len(self.adj[u]) for u in part_a)
        vol_b = sum(len(self.adj[u]) for u in part_b)
        for u in part_a:
            for nbr in self.adj[u]:
                if nbr in part_b:
                    cut_edges += 1
        min_vol = min(vol_a, vol_b)
        conductance = (cut_edges / min_vol) if min_vol > 0 else 0.0
        return cut_edges, conductance


def main():
    # Benchmark: Two dense clusters (Cluster-1: C1_*, Cluster-2: C2_*) connected by bridge edges
    graph: Dict[str, List[str]] = {
        # Cluster 1 (Tech Hub)
        "dev_lead": ["backend_1", "backend_2", "frontend", "qa", "devops"],
        "backend_1": ["dev_lead", "backend_2", "database"],
        "backend_2": ["dev_lead", "backend_1", "database"],
        "database": ["backend_1", "backend_2"],
        "frontend": ["dev_lead", "qa", "designer"],
        "designer": ["frontend", "qa"],
        "qa": ["dev_lead", "frontend", "designer"],
        # Cluster 2 (Business Hub)
        "ceo": ["vp_sales", "vp_ops", "product_mgr", "finance"],
        "vp_sales": ["ceo", "sales_rep1", "sales_rep2"],
        "sales_rep1": ["vp_sales", "sales_rep2"],
        "sales_rep2": ["vp_sales", "sales_rep1"],
        "vp_ops": ["ceo", "hr", "finance"],
        "hr": ["vp_ops"],
        "finance": ["ceo", "vp_ops"],
        # Bottleneck bridge edges connecting Tech and Business
        "product_mgr": ["ceo", "frontend", "dev_lead"],
        "devops": ["dev_lead", "vp_ops"],
    }

    bisector = SpectralBisector(graph)
    lambda_2, fiedler = bisector.compute_fiedler()
    part_a, part_b, _ = bisector.bisect(use_median=False)
    cut_edges, conductance = bisector.evaluate_cut(part_a, part_b)

    print("=== Spectral Graph Bisection Demo ===")
    print(f"Total Vertices: {len(graph)} | Total Edges: {sum(len(v) for v in graph.values()) // 2}")
    print(f"Algebraic Connectivity (λ₂): {lambda_2:.4f}")
    print(f"Partition Cut Edges: {cut_edges}")
    print(f"Cut Conductance (φ):  {conductance:.4f}\n")

    print("--- 1D Spectral Embedding (Fiedler Vector Coordinates) ---")
    sorted_coords = sorted(fiedler.items(), key=lambda item: item[1])
    for node, coord in sorted_coords:
        bar_offset = int((coord + 0.5) * 30)
        bar_offset = max(0, min(30, bar_offset))
        cluster = "Cluster A" if node in part_a else "Cluster B"
        bar = " " * bar_offset + "o"
        print(f"{node:>12} | {coord:+.4f} | [{bar:<31}] -> {cluster}")

    print("\n--- Resulting Partitions ---")
    print(f"Cluster A ({len(part_a)} nodes): {sorted(part_a)}")
    print(f"Cluster B ({len(part_b)} nodes): {sorted(part_b)}")


if __name__ == "__main__":
    main()
