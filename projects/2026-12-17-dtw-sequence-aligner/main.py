"""Dynamic Time Warping (DTW) Aligner and Subsequence Search."""

import math
from typing import List, Tuple


def euclidean_dist(a: float, b: float) -> float:
    """Compute standard Euclidean distance between two scalar points."""
    return abs(a - b)


def dtw_align(
    s1: List[float],
    s2: List[float],
    window: int = None
) -> Tuple[float, List[Tuple[int, int]]]:
    """Compute DTW distance and optimal alignment path with optional Sakoe-Chiba band."""
    n, m = len(s1), len(s2)
    w = max(window if window is not None else max(n, m), abs(n - m))

    # Cost matrix initialized to infinity
    cost = [[math.inf] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0

    for i in range(1, n + 1):
        low = max(1, i - w)
        high = min(m + 1, i + w + 1)
        for j in range(low, high):
            d = euclidean_dist(s1[i - 1], s2[j - 1])
            cost[i][j] = d + min(
                cost[i - 1][j],      # insertion
                cost[i][j - 1],      # deletion
                cost[i - 1][j - 1]   # match
            )

    # Reconstruct optimal warping path
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        candidates = [
            (cost[i - 1][j - 1] if i > 0 and j > 0 else math.inf, i - 1, j - 1),
            (cost[i - 1][j] if i > 0 else math.inf, i - 1, j),
            (cost[i][j - 1] if j > 0 else math.inf, i, j - 1),
        ]
        _, i, j = min(candidates, key=lambda x: x[0])

    path.reverse()
    return cost[n][m], path


def subsequence_dtw(
    query: List[float],
    series: List[float]
) -> Tuple[float, int, int]:
    """Find best matching sub-segment of series for a given query profile."""
    n, m = len(query), len(series)
    cost = [[math.inf] * (m + 1) for _ in range(n + 1)]

    # Base case: free start anywhere in target series
    for j in range(m + 1):
        cost[0][j] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = euclidean_dist(query[i - 1], series[j - 1])
            cost[i][j] = d + min(cost[i - 1][j], cost[i][j - 1], cost[i - 1][j - 1])

    # Best endpoint has minimum accumulated cost at query end
    best_end = min(range(1, m + 1), key=lambda j: cost[n][j])
    min_dist = cost[n][best_end]

    # Backtrack to identify start position
    i, j = n, best_end
    while i > 0:
        step = min(
            (cost[i - 1][j - 1], i - 1, j - 1),
            (cost[i - 1][j], i - 1, j),
            (cost[i][j - 1], i, j - 1),
            key=lambda x: x[0]
        )
        i, j = step[1], step[2]
    best_start = j

    return min_dist, best_start, best_end


def render_alignment(s1: List[float], s2: List[float], path: List[Tuple[int, int]]) -> str:
    """Create compact text visualization of alignment couplings."""
    lines = ["Warping Link Sample (Index S1 <-> Index S2, S1_val ~ S2_val):"]
    step = max(1, len(path) // 8)
    for idx in range(0, len(path), step):
        i, j = path[idx]
        lines.append(f"  [{i:2d}] {s1[i]:5.2f}  <--->  [{j:2d}] {s2[j]:5.2f}")
    return "\n".join(lines)


def main():
    print("=== Dynamic Time Warping (DTW) Demonstration ===\n")

    # 1. Full Sequence Alignment (Phase-shifted & time-dilated waves)
    t1 = [0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.14]
    wave1 = [round(math.sin(t), 2) for t in t1]

    # wave2 is compressed in time and slightly noisy
    t2 = [0.0, 0.2, 0.5, 0.9, 1.3, 1.8, 2.3, 2.7, 3.0, 3.14]
    wave2 = [round(math.sin(t * 0.95) + 0.05, 2) for t in t2]

    print(f"Sequence 1 (len={len(wave1)}): {wave1}")
    print(f"Sequence 2 (len={len(wave2)}): {wave2}\n")

    dist, path = dtw_align(wave1, wave2, window=4)
    print(f"DTW Cumulative Distance: {dist:.4f}")
    print(f"Warping Path Steps    : {len(path)}")
    print(render_alignment(wave1, wave2, path))

    # 2. Subsequence DTW: Finding a signature pulse inside noisy telemetry
    pulse_query = [0.1, 0.8, 1.0, 0.7, 0.1]  # recognizable heartbeat/pulse
    stream = [
        0.05, 0.02, 0.08,                     # baseline noise
        0.12, 0.79, 1.02, 0.71, 0.09,         # target occurrence
        0.04, 0.01, 0.03, 0.06                # baseline noise
    ]

    print("\n--- Subsequence Search ---")
    print(f"Query Signature : {pulse_query}")
    print(f"Telemetry Stream: {stream}")

    sub_dist, start_idx, end_idx = subsequence_dtw(pulse_query, stream)
    matched_segment = stream[start_idx:end_idx]
    print(f"Found match at indices [{start_idx}:{end_idx}] -> {matched_segment}")
    print(f"Match Cost: {sub_dist:.4f}")


if __name__ == "__main__":
    main()
