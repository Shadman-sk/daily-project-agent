"""Affinity Propagation Clustering from Scratch.

Discovers clusters and representative exemplar points via real-valued message
passing (responsibilities and availabilities) between data points.
"""

import math
import random
from typing import List, Tuple, Optional, Dict


def euclidean_distance_sq(p1: List[float], p2: List[float]) -> float:
    """Compute squared Euclidean distance between two vectors."""
    return sum((x - y) ** 2 for x, y in zip(p1, p2))


class AffinityPropagation:
    """Affinity Propagation clustering by message passing (Frey & Dueck, 2007)."""

    def __init__(
        self,
        damping: float = 0.75,
        max_iter: int = 200,
        convergence_iter: int = 15,
        preference: Optional[float] = None,
    ):
        if not 0.5 <= damping < 1.0:
            raise ValueError("Damping factor must be in [0.5, 1.0).")
        self.damping = damping
        self.max_iter = max_iter
        self.convergence_iter = convergence_iter
        self.preference = preference
        self.exemplar_indices_: List[int] = []
        self.cluster_centers_: List[List[float]] = []
        self.labels_: List[int] = []
        self.n_iter_: int = 0

    def fit(self, X: List[List[float]]) -> "AffinityPropagation":
        n = len(X)
        if n == 0:
            raise ValueError("Cannot fit on empty dataset.")

        # 1. Compute pairwise similarity matrix S(i, k) = -||x_i - x_k||^2
        S = [[-euclidean_distance_sq(X[i], X[k]) for k in range(n)] for i in range(n)]

        # Determine preference (diagonal values)
        if self.preference is None:
            all_sims = [S[i][k] for i in range(n) for k in range(n) if i != k]
            sorted_sims = sorted(all_sims)
            m = len(sorted_sims)
            pref = (
                sorted_sims[m // 2]
                if m % 2 == 1
                else 0.5 * (sorted_sims[m // 2 - 1] + sorted_sims[m // 2])
            )
        else:
            pref = self.preference

        for i in range(n):
            S[i][i] = pref

        # Initialize message matrices
        R = [[0.0] * n for _ in range(n)]  # Responsibility r(i, k)
        A = [[0.0] * n for _ in range(n)]  # Availability a(i, k)

        prev_exemplars: Optional[Tuple[int, ...]] = None
        unchanged_count = 0
        damping = self.damping

        for it in range(1, self.max_iter + 1):
            self.n_iter_ = it

            # 2. Update Responsibilities: r(i, k) <- S(i, k) - max_{k' != k} [a(i, k') + s(i, k')]
            for i in range(n):
                as_row = [A[i][k] + S[i][k] for k in range(n)]
                best_idx, second_idx = (0, 1) if as_row[0] >= as_row[1] else (1, 0)
                for k in range(2, n):
                    if as_row[k] > as_row[best_idx]:
                        second_idx = best_idx
                        best_idx = k
                    elif as_row[k] > as_row[second_idx]:
                        second_idx = k

                best_val = as_row[best_idx]
                second_val = as_row[second_idx]

                for k in range(n):
                    max_other = second_val if k == best_idx else best_val
                    new_r = S[i][k] - max_other
                    R[i][k] = damping * R[i][k] + (1.0 - damping) * new_r

            # 3. Update Availabilities: a(i, k)
            for k in range(n):
                pos_sum = sum(max(0.0, R[i_prime][k]) for i_prime in range(n) if i_prime != k)
                r_kk = R[k][k]
                for i in range(n):
                    if i == k:
                        new_a = pos_sum
                    else:
                        pos_excl = pos_sum - max(0.0, R[i][k])
                        new_a = min(0.0, r_kk + pos_excl)
                    A[i][k] = damping * A[i][k] + (1.0 - damping) * new_a

            # 4. Check convergence on exemplar assignments
            current_exemplars = tuple(
                max(range(n), key=lambda k: A[i][k] + R[i][k]) for i in range(n)
            )
            if current_exemplars == prev_exemplars and len(set(current_exemplars)) > 0:
                unchanged_count += 1
                if unchanged_count >= self.convergence_iter:
                    break
            else:
                unchanged_count = 0
                prev_exemplars = current_exemplars

        # Extract final exemplars and build clean labels
        active_exemplars = sorted(list(set(prev_exemplars)))
        exemplar_to_label: Dict[int, int] = {ex: idx for idx, ex in enumerate(active_exemplars)}

        self.exemplar_indices_ = active_exemplars
        self.cluster_centers_ = [X[idx] for idx in active_exemplars]
        self.labels_ = [exemplar_to_label[ex] for ex in prev_exemplars]
        return self

    def predict(self, X_new: List[List[float]]) -> List[int]:
        """Assign new samples to the closest exemplar center."""
        if not self.cluster_centers_:
            raise RuntimeError("Model must be fitted before predict.")
        predictions = []
        for point in X_new:
            closest_cluster = min(
                range(len(self.cluster_centers_)),
                key=lambda c: euclidean_distance_sq(point, self.cluster_centers_[c]),
            )
            predictions.append(closest_cluster)
        return predictions


def main():
    # Generate synthetic 2D data: 3 well-separated clusters
    random.seed(42)
    centers = [[2.0, 2.0], [8.0, 2.0], [5.0, 8.0]]
    dataset = []
    ground_truth = []

    for c_id, center in enumerate(centers):
        for _ in range(6):
            px = center[0] + random.gauss(0.0, 0.45)
            py = center[1] + random.gauss(0.0, 0.45)
            dataset.append([round(px, 3), round(py, 3)])
            ground_truth.append(c_id)

    print(f"Dataset size: {len(dataset)} samples across 3 true groupings.")
    print("Fitting Affinity Propagation (damping=0.75)...")

    ap = AffinityPropagation(damping=0.75, max_iter=200, convergence_iter=15)
    ap.fit(dataset)

    print(f"\nConverged in {ap.n_iter_} iterations.")
    print(f"Identified {len(ap.exemplar_indices_)} clusters automatically (no k specified).")
    print("Exemplar Data Points (Representative Samples):")
    for cid, (ex_idx, center) in enumerate(zip(ap.exemplar_indices_, ap.cluster_centers_)):
        members = sum(1 for lab in ap.labels_ if lab == cid)
        print(f"  Cluster {cid}: Index {ex_idx:2d} -> {center} ({members} members)")

    # Test inference on new unseen queries
    test_queries = [[2.2, 2.1], [7.9, 1.8], [5.1, 7.9]]
    preds = ap.predict(test_queries)
    print("\nInference on new query points:")
    for pt, pred_c in zip(test_queries, preds):
        print(f"  Query {pt} -> Assigned to Cluster {pred_c} (Exemplar: {ap.cluster_centers_[pred_c]})")


if __name__ == "__main__":
    main()
