import math
import random
from typing import List, Tuple, Dict, Any


def compute_distance_matrix(points: List[List[float]], metric: str = "manhattan") -> List[List[float]]:
    """Precompute pairwise distances between all data points."""
    n = len(points)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if metric == "manhattan":
                d = sum(abs(a - b) for a, b in zip(points[i], points[j]))
            elif metric == "euclidean":
                d = math.sqrt(sum((a - b) ** 2 for a, b in zip(points[i], points[j])))
            else:
                raise ValueError(f"Unknown metric: {metric}")
            dist[i][j] = dist[j][i] = d
    return dist


class KMedoids:
    """Partitioning Around Medoids (PAM) clustering algorithm."""

    def __init__(self, n_clusters: int = 3, metric: str = "manhattan", max_iter: int = 100):
        self.k = n_clusters
        self.metric = metric
        self.max_iter = max_iter
        self.medoid_indices_: List[int] = []
        self.labels_: List[int] = []
        self.inertia_: float = 0.0

    def fit(self, X: List[List[float]]) -> "KMedoids":
        n = len(X)
        if self.k > n:
            raise ValueError("Number of clusters cannot exceed sample size.")

        dist = compute_distance_matrix(X, metric=self.metric)

        # --- PAM BUILD STEP ---
        # 1. First medoid is the point minimizing total distance to all other points
        first_medoid = min(range(n), key=lambda i: sum(dist[i][j] for j in range(n)))
        medoids = [first_medoid]

        # 2. Greedily pick remaining k-1 medoids
        while len(medoids) < self.k:
            best_candidate = None
            best_cost = float("inf")
            for c in range(n):
                if c in medoids:
                    continue
                trial = medoids + [c]
                cost = sum(min(dist[j][m] for m in trial) for j in range(n))
                if cost < best_cost:
                    best_cost = cost
                    best_candidate = c
            medoids.append(best_candidate)

        # --- PAM SWAP STEP ---
        # Iteratively swap a medoid with a non-medoid if it reduces total cost
        for _ in range(self.max_iter):
            current_cost = sum(min(dist[j][m] for m in medoids) for j in range(n))
            best_swap = None
            best_delta = 0.0

            non_medoids = [i for i in range(n) if i not in medoids]
            for m_idx, m in enumerate(medoids):
                for o in non_medoids:
                    trial = list(medoids)
                    trial[m_idx] = o
                    cost = sum(min(dist[j][tm] for tm in trial) for j in range(n))
                    delta = cost - current_cost
                    if delta < best_delta:
                        best_delta = delta
                        best_swap = (m_idx, o)

            if best_swap and best_delta < -1e-9:
                m_idx, o = best_swap
                medoids[m_idx] = o
            else:
                break

        self.medoid_indices_ = sorted(medoids)
        self.labels_ = [min(range(self.k), key=lambda i: dist[j][self.medoid_indices_[i]]) for j in range(n)]
        self.inertia_ = sum(dist[j][self.medoid_indices_[self.labels_[j]]] for j in range(n))
        self._dist = dist
        return self

    def silhouette_score(self) -> float:
        """Compute mean silhouette coefficient for validation."""
        n = len(self.labels_)
        cluster_members: Dict[int, List[int]] = {c: [] for c in range(self.k)}
        for i, lab in enumerate(self.labels_):
            cluster_members[lab].append(i)

        scores = []
        for i in range(n):
            own_cluster = self.labels_[i]
            own_members = cluster_members[own_cluster]
            if len(own_members) <= 1:
                scores.append(0.0)
                continue

            a_i = sum(self._dist[i][j] for j in own_members if j != i) / (len(own_members) - 1)
            b_i = min(
                sum(self._dist[i][j] for j in cluster_members[other_c]) / len(cluster_members[other_c])
                for other_c in cluster_members
                if other_c != own_cluster and len(cluster_members[other_c]) > 0
            )
            denom = max(a_i, b_i)
            scores.append((b_i - a_i) / denom if denom > 0 else 0.0)

        return sum(scores) / len(scores)


def generate_demo_dataset() -> Tuple[List[List[float]], List[int]]:
    """Generates 3 2D Gaussian-like clusters with heavy outlier noise."""
    random.seed(42)
    centers = [(2.0, 3.0), (9.0, 4.0), (5.0, 10.0)]
    points = []
    true_labels = []
    for c_id, (cx, cy) in enumerate(centers):
        for _ in range(20):
            points.append([round(random.gauss(cx, 0.7), 2), round(random.gauss(cy, 0.7), 2)])
            true_labels.append(c_id)
    # Add 4 extreme anomaly outliers that would distort standard k-means
    outliers = [[35.0, 30.0], [-25.0, 15.0], [40.0, -10.0], [20.0, 40.0]]
    points.extend(outliers)
    true_labels.extend([-1] * len(outliers))
    return points, true_labels


def main():
    print("=== K-Medoids Clustering (Partitioning Around Medoids) ===\n")
    X, ground_truth = generate_demo_dataset()
    print(f"Dataset: {len(X)} samples (60 cluster points across 3 groups + 4 extreme outliers)")

    print("\n--- 1. Evaluating Cluster Quality Across Different K ---")
    print(f"{'K':<4} | {'Total Cost (L1)':<18} | {'Silhouette Score':<18}")
    print("-" * 46)
    best_k, best_sil = None, -1.0
    for k in range(2, 6):
        model = KMedoids(n_clusters=k, metric="manhattan").fit(X)
        sil = model.silhouette_score()
        print(f"{k:<4} | {model.inertia_:<18.2f} | {sil:<18.4f}")
        if sil > best_sil:
            best_sil, best_k = sil, k

    print(f"\nOptimal K by Silhouette Score: K={best_k} (score: {best_sil:.4f})")

    print(f"\n--- 2. Final K-Medoids Model (K={best_k}) ---")
    final_model = KMedoids(n_clusters=best_k, metric="manhattan").fit(X)

    for c_idx, med_idx in enumerate(final_model.medoid_indices_):
        members = [i for i, lab in enumerate(final_model.labels_) if lab == c_idx]
        exemplar = X[med_idx]
        print(f"Cluster {c_idx}:")
        print(f"  Exemplar Medoid ID  : Index {med_idx} -> coordinates {exemplar}")
        print(f"  Assigned Members    : {len(members)} points")

    print("\n--- 3. Robustness Inspection (Outlier Handling) ---")
    print("Outlier points and their cluster assignments:")
    for out_idx in range(len(X) - 4, len(X)):
        c_assigned = final_model.labels_[out_idx]
        med_coord = X[final_model.medoid_indices_[c_assigned]]
        print(f"  Point {out_idx} {X[out_idx]} -> assigned to Cluster {c_assigned} (medoid {med_coord})")
    print("Notice: Unlike K-Means means, medoids remain exact, unaffected data points.")


if __name__ == "__main__":
    main()
