import math
import random
from collections import Counter


class DBSCAN:
    """Density-Based Spatial Clustering of Applications with Noise (DBSCAN)."""

    def __init__(self, eps: float = 1.8, min_samples: int = 4):
        self.eps = eps
        self.min_samples = min_samples

    def _dist(self, p1: tuple[float, float], p2: tuple[float, float]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _region_query(self, data: list[tuple[float, float]], idx: int) -> list[int]:
        target = data[idx]
        return [i for i, pt in enumerate(data) if self._dist(target, pt) <= self.eps]

    def fit_predict(self, data: list[tuple[float, float]]) -> list[int]:
        """Assigns cluster IDs (0, 1, ...) or -1 for noise points."""
        n = len(data)
        labels = [None] * n
        cluster_id = 0

        for i in range(n):
            if labels[i] is not None:
                continue

            neighbors = self._region_query(data, i)
            if len(neighbors) < self.min_samples:
                labels[i] = -1  # Tentatively mark as noise
                continue

            # Expand new cluster
            labels[i] = cluster_id
            seeds = list(neighbors)
            visited_seeds = set(seeds)
            cursor = 0

            while cursor < len(seeds):
                curr_idx = seeds[cursor]
                cursor += 1

                # If previously marked as noise, it's a border point
                if labels[curr_idx] == -1:
                    labels[curr_idx] = cluster_id

                if labels[curr_idx] is not None:
                    continue

                labels[curr_idx] = cluster_id
                curr_neighbors = self._region_query(data, curr_idx)
                if len(curr_neighbors) >= self.min_samples:
                    for n_idx in curr_neighbors:
                        if n_idx not in visited_seeds:
                            visited_seeds.add(n_idx)
                            seeds.append(n_idx)

            cluster_id += 1

        return [lbl if lbl is not None else -1 for lbl in labels]


def generate_concentric_rings(n_inner=50, n_outer=90, n_noise=15, seed=42):
    """Generates inner disk, outer ring, and uniform background noise."""
    rng = random.Random(seed)
    points = []

    # Inner dense cluster
    for _ in range(n_inner):
        r = rng.uniform(0.0, 2.2)
        theta = rng.uniform(0.0, 2 * math.pi)
        points.append((10.0 + r * math.cos(theta), 10.0 + r * math.sin(theta)))

    # Outer ring cluster
    for _ in range(n_outer):
        r = rng.uniform(5.2, 7.0)
        theta = rng.uniform(0.0, 2 * math.pi)
        points.append((10.0 + r * math.cos(theta), 10.0 + r * math.sin(theta)))

    # Outlier noise points
    for _ in range(n_noise):
        points.append((rng.uniform(1.0, 19.0), rng.uniform(1.0, 19.0)))

    return points


def render_ascii(points: list[tuple[float, float]], labels: list[int], width=50, height=22):
    """Renders 2D clustering results on a text-based ASCII grid."""
    min_x = min(p[0] for p in points)
    max_x = max(p[0] for p in points)
    min_y = min(p[1] for p in points)
    max_y = max(p[1] for p in points)

    grid = [[" " for _ in range(width)] for _ in range(height)]
    symbols = ["O", "#", "+", "*", "$", "%"]

    for (x, y), label in zip(points, labels):
        col = int((x - min_x) / (max_x - min_x + 1e-9) * (width - 1))
        row = int((max_y - y) / (max_y - min_y + 1e-9) * (height - 1))
        char = "·" if label == -1 else symbols[label % len(symbols)]
        grid[row][col] = char

    print("+" + "-" * width + "+")
    for row in grid:
        print("|" + "".join(row) + "|")
    print("+" + "-" * width + "+")


def main():
    print("=== DBSCAN Density-Based Spatial Clustering ===\n")
    data = generate_concentric_rings()
    print(f"Generated {len(data)} 2D spatial points (two rings + noise).")

    dbscan = DBSCAN(eps=1.8, min_samples=4)
    labels = dbscan.fit_predict(data)

    counts = Counter(labels)
    n_clusters = len([c for c in counts.keys() if c != -1])
    n_noise = counts.get(-1, 0)

    print(f"Identified {n_clusters} clusters and {n_noise} noise points:")
    for cid in sorted(counts.keys()):
        name = f"Cluster {cid}" if cid != -1 else "Noise (unassigned)"
        symbol = '·' if cid == -1 else ['O', '#', '+', '*', '$', '%'][cid % 6]
        print(f"  [{symbol}] {name:20s}: {counts[cid]} points")

    print("\nSpatial ASCII Map (O: Cluster 0, #: Cluster 1, ·: Noise):")
    render_ascii(data, labels)


if __name__ == "__main__":
    main()
