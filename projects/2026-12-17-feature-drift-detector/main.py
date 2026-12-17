from __future__ import annotations
import math
import random
from collections import Counter
from typing import Any, Dict, List, Tuple

EPSILON = 1e-4


def quantile_bins(values: List[float], num_bins: int = 5) -> List[float]:
    """Compute quantile-based bin edges from a reference sample."""
    sorted_v = sorted(values)
    n = len(sorted_v)
    edges = []
    for i in range(1, num_bins):
        idx = int(i * n / num_bins)
        edges.append(sorted_v[idx])
    return sorted(list(set(edges)))


def assign_bin(val: float, edges: List[float]) -> int:
    """Assign a scalar value to a bin index based on monotonic edges."""
    for i, edge in enumerate(edges):
        if val <= edge:
            return i
    return len(edges)


def calculate_psi(expected_counts: List[int], actual_counts: List[int]) -> float:
    """Compute Population Stability Index given expected and actual bucket counts."""
    total_exp = sum(expected_counts) or 1
    total_act = sum(actual_counts) or 1
    psi = 0.0
    for exp_c, act_c in zip(expected_counts, actual_counts):
        p = (exp_c / total_exp) if exp_c > 0 else EPSILON
        q = (act_c / total_act) if act_c > 0 else EPSILON
        psi += (q - p) * math.log(q / p)
    return max(0.0, psi)


class DriftDetector:
    """Profiles baseline feature distributions and detects distribution drift."""

    def __init__(self, num_bins: int = 5):
        self.num_bins = num_bins
        self.num_edges: Dict[str, List[float]] = {}
        self.ref_dist: Dict[str, Dict[Any, float]] = {}
        self.feature_types: Dict[str, str] = {}

    def fit(self, reference_data: List[Dict[str, Any]]) -> DriftDetector:
        for key in reference_data[0].keys():
            sample_val = next(row[key] for row in reference_data if row[key] is not None)
            if isinstance(sample_val, (int, float)) and not isinstance(sample_val, bool):
                self.feature_types[key] = "numerical"
                vals = [float(row[key]) for row in reference_data if row[key] is not None]
                edges = quantile_bins(vals, self.num_bins)
                self.num_edges[key] = edges
                bin_counts = [0] * (len(edges) + 1)
                for v in vals:
                    bin_counts[assign_bin(v, edges)] += 1
                total = len(vals) or 1
                self.ref_dist[key] = {b: cnt / total for b, cnt in enumerate(bin_counts)}
            else:
                self.feature_types[key] = "categorical"
                vals = [str(row[key]) for row in reference_data if row[key] is not None]
                counts = Counter(vals)
                total = len(vals) or 1
                self.ref_dist[key] = {cat: cnt / total for cat, cnt in counts.items()}
        return self

    def evaluate(self, current_data: List[Dict[str, Any]]) -> Dict[str, Tuple[float, str]]:
        """Evaluate incoming batch and return PSI score + drift status per feature."""
        report: Dict[str, Tuple[float, str]] = {}
        total_rows = len(current_data)

        for feat, f_type in self.feature_types.items():
            vals = [row[feat] for row in current_data if row.get(feat) is not None]
            if f_type == "numerical":
                edges = self.num_edges[feat]
                act_counts = [0] * (len(edges) + 1)
                for v in vals:
                    act_counts[assign_bin(float(v), edges)] += 1
                exp_counts = [
                    int(self.ref_dist[feat].get(b, 0.0) * total_rows)
                    for b in range(len(edges) + 1)
                ]
                psi = calculate_psi(exp_counts, act_counts)
            else:
                categories = list(self.ref_dist[feat].keys()) + ["__OTHER__"]
                cat_counts = Counter(str(v) for v in vals)
                act_counts = [
                    cat_counts[cat] if cat != "__OTHER__"
                    else sum(cnt for c, cnt in cat_counts.items() if c not in self.ref_dist[feat])
                    for cat in categories
                ]
                exp_counts = [
                    int(self.ref_dist[feat].get(cat, 0.0) * total_rows)
                    for cat in categories
                ]
                psi = calculate_psi(exp_counts, act_counts)

            status = "NO DRIFT" if psi < 0.1 else ("MODERATE" if psi < 0.25 else "SIGNIFICANT")
            report[feat] = (round(psi, 4), status)
        return report


def main() -> None:
    random.seed(42)

    # Generate baseline data (e.g. user loan applications)
    baseline = [
        {
            "age": random.gauss(38, 8),
            "income": random.lognormvariate(10.5, 0.4),
            "employment": random.choices(["full_time", "part_time", "self"], weights=[0.7, 0.2, 0.1])[0],
        }
        for _ in range(2000)
    ]

    detector = DriftDetector(num_bins=5).fit(baseline)

    # Batch 1: In-distribution sample (similar to baseline)
    prod_normal = [
        {
            "age": random.gauss(38.2, 7.9),
            "income": random.lognormvariate(10.52, 0.41),
            "employment": random.choices(["full_time", "part_time", "self"], weights=[0.69, 0.21, 0.1])[0],
        }
        for _ in range(500)
    ]

    # Batch 2: Shifted sample (younger cohort, lower income, gig work surge)
    prod_drifted = [
        {
            "age": random.gauss(26, 5),
            "income": random.lognormvariate(9.8, 0.5),
            "employment": random.choices(["full_time", "part_time", "self"], weights=[0.3, 0.4, 0.3])[0],
        }
        for _ in range(500)
    ]

    print("=" * 50)
    print("Batch 1: Stable Production Traffic")
    print("=" * 50)
    for feat, (psi, status) in detector.evaluate(prod_normal).items():
        print(f"{feat:<15} | PSI: {psi:6.4f} | Status: {status}")

    print("\n" + "=" * 50)
    print("Batch 2: Covariate Shift Traffic")
    print("=" * 50)
    for feat, (psi, status) in detector.evaluate(prod_drifted).items():
        print(f"{feat:<15} | PSI: {psi:6.4f} | Status: {status}")


if __name__ == "__main__":
    main()
