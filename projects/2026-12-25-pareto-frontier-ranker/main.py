from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class Candidate:
    """Represents a candidate solution with multi-objective metrics."""
    name: str
    objectives: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)
    rank: int = -1
    crowding_distance: float = 0.0


def dominates(a: Candidate, b: Candidate, directions: Dict[str, str]) -> bool:
    """Return True if candidate `a` Pareto-dominates candidate `b`.

    `directions` specifies whether each objective is 'min' or 'max'.
    """
    at_least_as_good = True
    strictly_better = False

    for obj, sense in directions.items():
        val_a, val_b = a.objectives[obj], b.objectives[obj]
        if sense == "min":
            if val_a > val_b:
                at_least_as_good = False
                break
            elif val_a < val_b:
                strictly_better = True
        elif sense == "max":
            if val_a < val_b:
                at_least_as_good = False
                break
            elif val_a > val_b:
                strictly_better = True
        else:
            raise ValueError(f"Unknown direction '{sense}', must be 'min' or 'max'")

    return at_least_as_good and strictly_better


def fast_non_dominated_sort(
    candidates: Sequence[Candidate], directions: Dict[str, str]
) -> List[List[Candidate]]:
    """Perform Deb's fast non-dominated sorting (NSGA-II core).

    Returns a list of fronts, where front[0] is the non-dominated Pareto frontier.
    """
    domination_sets: Dict[int, List[int]] = {i: [] for i in range(len(candidates))}
    dominated_counts = [0] * len(candidates)
    fronts: List[List[int]] = [[]]

    for p_idx, p in enumerate(candidates):
        for q_idx, q in enumerate(candidates):
            if p_idx == q_idx:
                continue
            if dominates(p, q, directions):
                domination_sets[p_idx].append(q_idx)
            elif dominates(q, p, directions):
                dominated_counts[p_idx] += 1

        if dominated_counts[p_idx] == 0:
            fronts[0].append(p_idx)

    i = 0
    while fronts[i]:
        next_front: List[int] = []
        for p_idx in fronts[i]:
            for q_idx in domination_sets[p_idx]:
                dominated_counts[q_idx] -= 1
                if dominated_counts[q_idx] == 0:
                    next_front.append(q_idx)
        i += 1
        if next_front:
            fronts.append(next_front)
        else:
            break

    result: List[List[Candidate]] = []
    for rank, front_indices in enumerate(fronts):
        front: List[Candidate] = []
        for idx in front_indices:
            cand = candidates[idx]
            cand.rank = rank
            front.append(cand)
        result.append(front)

    return result


def compute_crowding_distances(
    front: List[Candidate], directions: Dict[str, str]
) -> None:
    """Compute crowding distance for each solution within a front to favor diversity."""
    n = len(front)
    if n == 0:
        return
    if n <= 2:
        for c in front:
            c.crowding_distance = float("inf")
        return

    for c in front:
        c.crowding_distance = 0.0

    for obj in directions:
        sorted_front = sorted(front, key=lambda c: c.objectives[obj])
        sorted_front[0].crowding_distance = float("inf")
        sorted_front[-1].crowding_distance = float("inf")

        val_min = sorted_front[0].objectives[obj]
        val_max = sorted_front[-1].objectives[obj]
        spread = val_max - val_min
        if spread == 0.0:
            continue

        for i in range(1, n - 1):
            if sorted_front[i].crowding_distance != float("inf"):
                dist = (sorted_front[i + 1].objectives[obj] - sorted_front[i - 1].objectives[obj]) / spread
                sorted_front[i].crowding_distance += dist


def select_top_k(
    candidates: Sequence[Candidate], directions: Dict[str, str], k: int
) -> List[Candidate]:
    """Select top-k candidates balancing Pareto rank and solution diversity."""
    fronts = fast_non_dominated_sort(candidates, directions)
    selected: List[Candidate] = []

    for front in fronts:
        compute_crowding_distances(front, directions)
        if len(selected) + len(front) <= k:
            selected.extend(front)
        else:
            needed = k - len(selected)
            # Sort descending by crowding distance for maximum diversity
            front_sorted = sorted(front, key=lambda c: c.crowding_distance, reverse=True)
            selected.extend(front_sorted[:needed])
            break

    return selected


def main() -> None:
    # Example: Multi-objective selection of ML edge model candidates
    # Objectives: latency_ms (min), params_m (min), top1_accuracy (max)
    directions = {
        "latency_ms": "min",
        "params_m": "min",
        "top1_accuracy": "max",
    }

    models = [
        Candidate("ResNet-18", {"latency_ms": 12.4, "params_m": 11.7, "top1_accuracy": 69.8}),
        Candidate("MobileNetV3-S", {"latency_ms": 4.2, "params_m": 2.5, "top1_accuracy": 67.4}),
        Candidate("MobileNetV3-L", {"latency_ms": 7.5, "params_m": 5.4, "top1_accuracy": 75.2}),
        Candidate("EfficientNet-B0", {"latency_ms": 8.9, "params_m": 5.3, "top1_accuracy": 77.1}),
        Candidate("EfficientNet-B2", {"latency_ms": 15.3, "params_m": 9.1, "top1_accuracy": 80.1}),
        Candidate("TinyConv-A", {"latency_ms": 2.1, "params_m": 1.1, "top1_accuracy": 61.5}),
        Candidate("TinyConv-B", {"latency_ms": 3.5, "params_m": 1.8, "top1_accuracy": 60.2}),  # Dominated
        Candidate("HeavyNet-101", {"latency_ms": 45.0, "params_m": 44.5, "top1_accuracy": 81.3}),
        Candidate("DenseNet-121", {"latency_ms": 24.0, "params_m": 8.0, "top1_accuracy": 74.4}),  # Suboptimal
    ]

    print("=== Pareto Non-Dominated Sorting ===\n")
    fronts = fast_non_dominated_sort(models, directions)

    for rank, front in enumerate(fronts):
        compute_crowding_distances(front, directions)
        print(f"Front {rank} ({'Pareto Optimal' if rank == 0 else f'Sub-tier {rank}'}) - {len(front)} models:")
        for c in front:
            dist_str = "inf" if c.crowding_distance == float("inf") else f"{c.crowding_distance:.3f}"
            print(
                f"  - {c.name:<16} | "
                f"Latency: {c.objectives['latency_ms']:5.1f}ms | "
                f"Params: {c.objectives['params_m']:4.1f}M | "
                f"Acc: {c.objectives['top1_accuracy']:4.1f}% | "
                f"Crowding Dist: {dist_str}"
            )
        print()

    top_k = 4
    print(f"=== Top-{top_k} Diverse Solutions Selection ===")
    selected = select_top_k(models, directions, k=top_k)
    for idx, c in enumerate(selected, 1):
        print(f"{idx}. {c.name:<16} (Rank {c.rank}, Crowding: {c.crowding_distance:.3f})")


if __name__ == "__main__":
    main()
