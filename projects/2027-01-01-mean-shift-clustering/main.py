import math
import random

def euclidean_dist(p1, p2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

class MeanShift:
    """Non-parametric clustering algorithm that seeks modes of a kernel density estimate."""
    def __init__(self, bandwidth=1.0, max_iter=50, tol=1e-3):
        self.bandwidth = bandwidth
        self.max_iter = max_iter
        self.tol = tol
        self.cluster_centers_ = []
        self.labels_ = []

    def fit(self, points):
        dim = len(points[0])
        two_h_sq = 2.0 * (self.bandwidth ** 2)
        shifted_points = []

        # Phase 1: Shift each point towards the local density mode
        for p in points:
            curr = list(p)
            for _ in range(self.max_iter):
                weights = []
                total_weight = 0.0
                for other in points:
                    dist_sq = sum((c - o) ** 2 for c, o in zip(curr, other))
                    w = math.exp(-dist_sq / two_h_sq)
                    weights.append(w)
                    total_weight += w

                if total_weight == 0:
                    break
                next_curr = [
                    sum(w * other[d] for w, other in zip(weights, points)) / total_weight
                    for d in range(dim)
                ]
                shift = euclidean_dist(curr, next_curr)
                curr = next_curr
                if shift < self.tol:
                    break
            shifted_points.append(curr)

        # Phase 2: Merge modes within bandwidth / 2
        centers = []
        merge_radius = self.bandwidth * 0.5
        for mode in shifted_points:
            found = False
            for c in centers:
                if euclidean_dist(mode, c) < merge_radius:
                    found = True
                    break
            if not found:
                centers.append(mode)

        # Phase 3: Assign points to nearest cluster center
        self.cluster_centers_ = centers
        self.labels_ = []
        for p in points:
            dists = [euclidean_dist(p, c) for c in self.cluster_centers_]
            self.labels_.append(dists.index(min(dists)))
        return self

def silhouette_score(points, labels):
    """Computes mean Silhouette coefficient across all clustered samples."""
    unique_labels = set(labels)
    if len(unique_labels) <= 1 or len(unique_labels) >= len(points):
        return 0.0

    by_cluster = {k: [] for k in unique_labels}
    for idx, (p, label) in enumerate(zip(points, labels)):
        by_cluster[label].append((idx, p))

    scores = []
    for i, p in enumerate(points):
        own_c = labels[i]
        # a(i): intra-cluster mean distance
        own_pts = by_cluster[own_c]
        if len(own_pts) > 1:
            a = sum(euclidean_dist(p, other[1]) for other in own_pts if other[0] != i) / (len(own_pts) - 1)
        else:
            a = 0.0

        # b(i): min mean distance to other clusters
        b = float("inf")
        for other_c, other_pts in by_cluster.items():
            if other_c == own_c:
                continue
            dist_to_cluster = sum(euclidean_dist(p, other[1]) for other in other_pts) / len(other_pts)
            b = min(b, dist_to_cluster)

        denom = max(a, b)
        scores.append((b - a) / denom if denom > 0 else 0.0)

    return sum(scores) / len(scores)

def ascii_scatter(points, labels, centers, width=50, height=18):
    """Renders a text-based scatter plot of clusters and their centers."""
    all_pts = points + centers
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    min_x, max_x = min(xs) - 0.5, max(xs) + 0.5
    min_y, max_y = min(ys) - 0.5, max(ys) + 0.5

    grid = [[" " for _ in range(width)] for _ in range(height)]
    symbols = ["o", "*", "+", "#", "^"]

    for p, label in zip(points, labels):
        col = int((p[0] - min_x) / (max_x - min_x) * (width - 1))
        row = int((max_y - p[1]) / (max_y - min_y) * (height - 1))
        grid[row][col] = symbols[label % len(symbols)]

    for c in centers:
        col = int((c[0] - min_x) / (max_x - min_x) * (width - 1))
        row = int((max_y - c[1]) / (max_y - min_y) * (height - 1))
        grid[row][col] = "X"

    border = "+" + "-" * width + "+"
    print(border)
    for row in grid:
        print("|" + "".join(row) + "|")
    print(border)

def main():
    random.seed(42)
    # Generate 3 synthetic 2D clusters with true centers at (2, 2), (8, 3), (5, 8)
    ground_truth = [(2.0, 2.0), (8.0, 3.0), (5.0, 8.0)]
    points = []
    for cx, cy in ground_truth:
        for _ in range(25):
            points.append((
                random.gauss(cx, 0.65),
                random.gauss(cy, 0.65)
            ))

    print(f"Generated {len(points)} points across 3 target clusters.")
    ms = MeanShift(bandwidth=1.8, max_iter=60)
    ms.fit(points)

    print(f"\nDiscovered {len(ms.cluster_centers_)} cluster modes (without pre-specifying k):")
    for idx, c in enumerate(ms.cluster_centers_):
        count = ms.labels_.count(idx)
        print(f"  Cluster {idx} [Center: ({c[0]:.2f}, {c[1]:.2f})]: {count} members")

    sil = silhouette_score(points, ms.labels_)
    print(f"\nSilhouette Quality Score: {sil:.4f}")

    print("\nCluster ASCII Map (Symbols: cluster points, 'X': discovered modes):")
    ascii_scatter(points, ms.labels_, ms.cluster_centers_)

if __name__ == "__main__":
    main()
