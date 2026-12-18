import math
import heapq
import random
from typing import List, Tuple, Any, Optional


def euclidean_dist(p1: Tuple[float, ...], p2: Tuple[float, ...]) -> float:
    """Compute Euclidean distance between two points of arbitrary dimensions."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


class KDNode:
    """Node in a K-D Tree storing a point, user data, axis, and children."""
    def __init__(self, point: Tuple[float, ...], data: Any, axis: int):
        self.point = point
        self.data = data
        self.axis = axis
        self.left: Optional[KDNode] = None
        self.right: Optional[KDNode] = None


class KDTree:
    """K-Dimensional Tree for spatial partitioning and fast proximity queries."""

    def __init__(self, items: List[Tuple[Tuple[float, ...], Any]]):
        self.dim = len(items[0][0]) if items else 0
        self.dist_calcs = 0  # Counter to measure query efficiency
        self.root = self._build(items, depth=0)

    def _build(self, items: List[Tuple[Tuple[float, ...], Any]], depth: int) -> Optional[KDNode]:
        if not items:
            return None

        axis = depth % self.dim
        # Sort points by coordinate along current split axis
        items.sort(key=lambda item: item[0][axis])
        median_idx = len(items) // 2

        median_point, median_data = items[median_idx]
        node = KDNode(median_point, median_data, axis)
        node.left = self._build(items[:median_idx], depth + 1)
        node.right = self._build(items[median_idx + 1:], depth + 1)
        return node

    def k_nearest(self, query: Tuple[float, ...], k: int = 1) -> List[Tuple[float, Tuple[float, ...], Any]]:
        """
        Find k-nearest neighbors to query point.
        Returns sorted list of (distance, point, data).
        """
        self.dist_calcs = 0
        # Max-heap storing (-dist, entry_id, point, data)
        heap: List[Tuple[float, int, Tuple[float, ...], Any]] = []
        entry_id = 0

        def _search(node: Optional[KDNode]):
            nonlocal entry_id
            if node is None:
                return

            self.dist_calcs += 1
            dist = euclidean_dist(query, node.point)

            if len(heap) < k:
                heapq.heappush(heap, (-dist, entry_id, node.point, node.data))
                entry_id += 1
            elif dist < -heap[0][0]:
                heapq.heapreplace(heap, (-dist, entry_id, node.point, node.data))
                entry_id += 1

            axis = node.axis
            diff = query[axis] - node.point[axis]
            near_branch, far_branch = (node.left, node.right) if diff <= 0 else (node.right, node.left)

            # Explore near sub-tree first
            _search(near_branch)

            # Check if hyperplane crossing could yield a closer neighbor
            current_worst = -heap[0][0] if len(heap) == k else float('inf')
            if abs(diff) < current_worst:
                _search(far_branch)

        _search(self.root)
        # Extract from heap and sort in ascending order
        results = [(-item[0], item[2], item[3]) for item in heap]
        results.sort(key=lambda x: x[0])
        return results

    def within_radius(self, query: Tuple[float, ...], radius: float) -> List[Tuple[float, Tuple[float, ...], Any]]:
        """
        Find all points within a specified Euclidean radius.
        Returns list of (distance, point, data) sorted by distance.
        """
        self.dist_calcs = 0
        results: List[Tuple[float, Tuple[float, ...], Any]] = []

        def _search(node: Optional[KDNode]):
            if node is None:
                return

            self.dist_calcs += 1
            dist = euclidean_dist(query, node.point)
            if dist <= radius:
                results.append((dist, node.point, node.data))

            axis = node.axis
            diff = query[axis] - node.point[axis]
            near_branch, far_branch = (node.left, node.right) if diff <= 0 else (node.right, node.left)

            _search(near_branch)
            if abs(diff) <= radius:
                _search(far_branch)

        _search(self.root)
        results.sort(key=lambda x: x[0])
        return results


def brute_force_knn(points: List[Tuple[Tuple[float, ...], Any]], query: Tuple[float, ...], k: int):
    """Exhaustive linear search for verification."""
    scored = [(euclidean_dist(query, p), p, data) for p, data in points]
    scored.sort(key=lambda x: x[0])
    return scored[:k]


def main():
    print("=" * 68)
    print("       K-D TREE SPATIAL INDEX & NEAREST NEIGHBOR SEARCH")
    print("=" * 68)

    # Generate 500 3D spatial points (e.g. drone/sensor telemetry)
    random.seed(42)
    num_points = 500
    dataset = [
        (
            (round(random.uniform(-100, 100), 2),
             round(random.uniform(-100, 100), 2),
             round(random.uniform(-100, 100), 2)),
            f"Sensor-{i:03d}"
        )
        for i in range(num_points)
    ]

    print(f"[*] Building 3D KD-Tree with {num_points} indexed points...")
    tree = KDTree(dataset)
    query_pt = (12.50, -34.20, 48.00)
    k = 5
    radius = 35.0

    print(f"[*] Query Point: {query_pt}\n")

    # 1. k-Nearest Neighbors Query
    print(f"--- 1. Top {k}-Nearest Neighbors ---")
    knn_results = tree.k_nearest(query_pt, k=k)
    tree_calcs_knn = tree.dist_calcs
    bf_knn = brute_force_knn(dataset, query_pt, k=k)

    print(f"{'Rank':<5} {'Target Data':<14} {'Coordinates':<28} {'Distance':<10}")
    print("-" * 60)
    for rank, (dist, pt, data) in enumerate(knn_results, 1):
        pt_str = f"({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f})"
        print(f"{rank:<5} {data:<14} {pt_str:<28} {dist:<10.3f}")

    # Verification check against brute-force
    matches = all(a[1] == b[1] for a, b in zip(knn_results, bf_knn))
    print(f"\n[+] Accuracy Check vs Brute-Force: {'PERFECT MATCH' if matches else 'MISMATCH'}")
    print(f"[+] Distance Computations: KD-Tree={tree_calcs_knn} vs Brute-Force={num_points}")
    print(f"[+] Pruning Speedup: {(1.0 - tree_calcs_knn / num_points) * 100:.1f}% search space eliminated")

    # 2. Radius Search Query
    print(f"\n--- 2. Radius Search (Radius = {radius}) ---")
    radius_results = tree.within_radius(query_pt, radius=radius)
    print(f"[+] Found {len(radius_results)} points within r = {radius} (evaluated {tree.dist_calcs} nodes):")
    print(f"{'Target Data':<14} {'Coordinates':<28} {'Distance':<10}")
    print("-" * 54)
    for dist, pt, data in radius_results[:6]:  # preview top 6
        pt_str = f"({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f})"
        print(f"{data:<14} {pt_str:<28} {dist:<10.3f}")
    if len(radius_results) > 6:
        print(f"... and {len(radius_results) - 6} more.")
    print("=" * 68)


if __name__ == "__main__":
    main()
