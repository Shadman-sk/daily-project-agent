import hashlib
import heapq
import math
import random
from collections import Counter


class CountMinHeavyHitters:
    """Count-Min Sketch streaming frequency estimator with bounded-memory Top-K tracking."""

    def __init__(self, epsilon: float = 0.005, delta: float = 0.01, k: int = 10):
        # Sketch dimensions based on theoretical guarantees: err <= epsilon * N with prob 1 - delta
        self.width = int(math.ceil(math.e / epsilon))
        self.depth = int(math.ceil(math.log(1.0 / delta)))
        self.k = k
        self.total_count = 0

        # 2D table: depth rows x width columns
        self.table = [[0] * self.width for _ in range(self.depth)]

        # Heavy hitters tracking: min-heap of (estimated_count, item) and item->count map
        self.top_heap = []  # entries: [count, item]
        self.top_map = {}   # item -> entry in heap

    def _hash(self, item: str, row: int) -> int:
        # Deterministic row-specific hash using blake2b
        digest = hashlib.blake2b(item.encode("utf-8"), salt=row.to_bytes(4, "little"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.width

    def add(self, item: str, count: int = 1) -> None:
        """Ingest an item and update frequency sketch and top-k heap."""
        self.total_count += count

        # Update Count-Min table
        for row in range(self.depth):
            col = self._hash(item, row)
            self.table[row][col] += count

        est = self.estimate(item)
        self._update_top_k(item, est)

    def estimate(self, item: str) -> int:
        """Query the point frequency estimate (guaranteed to be >= exact frequency)."""
        return min(self.table[row][self._hash(item, row)] for row in range(self.depth))

    def _update_top_k(self, item: str, est_count: int) -> None:
        if item in self.top_map:
            # Existing heavy hitter: update count and restore heap invariant
            entry = self.top_map[item]
            entry[0] = est_count
            heapq.heapify(self.top_heap)
        elif len(self.top_heap) < self.k:
            entry = [est_count, item]
            heapq.heappush(self.top_heap, entry)
            self.top_map[item] = entry
        elif est_count > self.top_heap[0][0]:
            evicted = heapq.heappop(self.top_heap)
            del self.top_map[evicted[1]]
            entry = [est_count, item]
            heapq.heappush(self.top_heap, entry)
            self.top_map[item] = entry

    def get_top_k(self) -> list[tuple[str, int]]:
        """Return the top-k heavy hitters ordered by estimated count descending."""
        return sorted([(item, count) for count, item in self.top_heap], key=lambda x: x[1], reverse=True)


def generate_zipf_stream(num_samples: int = 50_000, num_distinct: int = 1_000, alpha: float = 1.25) -> list[str]:
    """Simulate heavy-tailed real-world data (e.g. web requests, IP addresses)."""
    weights = [1.0 / (i ** alpha) for i in range(1, num_distinct + 1)]
    total_weight = sum(weights)
    probabilities = [w / total_weight for w in weights]
    items = [f"endpoint:/api/v1/resource_{i:04d}" for i in range(1, num_distinct + 1)]
    return random.choices(items, weights=probabilities, k=num_samples)


def main():
    random.seed(42)
    num_samples = 60_000
    k = 8

    print("=" * 75)
    print(" Count-Min Sketch & Heavy Hitters Streaming Frequency Tracker")
    print("=" * 75)

    # Generate skewed streaming data
    print(f"[*] Generating synthetic stream of {num_samples:,} events (Zipf-like distribution)...")
    stream = generate_zipf_stream(num_samples=num_samples, num_distinct=2_500, alpha=1.3)

    # Initialize sketch with target epsilon=0.004, delta=0.01
    cms = CountMinHeavyHitters(epsilon=0.004, delta=0.01, k=k)
    exact_counts = Counter()

    print(f"[*] Sketch dimensions: {cms.depth} rows x {cms.width} columns "
          f"({cms.depth * cms.width} counters ~ {(cms.depth * cms.width * 4) / 1024:.2f} KB memory)")
    print("[*] Processing stream...")

    for item in stream:
        cms.add(item)
        exact_counts[item] += 1

    print("[+] Stream processing complete.\n")

    # Compare Heavy Hitters with ground truth
    exact_top_k = exact_counts.most_common(k)
    estimated_top_k = cms.get_top_k()

    print(f"--- Top-{k} Heavy Hitters Comparison ---")
    print(f"{'Rank':<5} {'Item':<35} {'Exact Count':<13} {'CMS Estimate':<14} {'Error (%)':<10}")
    print("-" * 75)

    for rank, (est_item, est_cnt) in enumerate(estimated_top_k, 1):
        true_cnt = exact_counts[est_item]
        err_pct = ((est_cnt - true_cnt) / true_cnt) * 100
        print(f"{rank:<5} {est_item:<35} {true_cnt:<13} {est_cnt:<14} {err_pct:+.2f}%")

    # Sample random tail elements to evaluate conservative overestimation
    print("\n--- Tail Item Point-Query Verification ---")
    print(f"{'Item':<35} {'Exact Count':<13} {'CMS Estimate':<14} {'Overestimate Delta':<18}")
    print("-" * 75)

    tail_samples = list(exact_counts.keys())[-5:]
    for item in tail_samples:
        true_cnt = exact_counts[item]
        est_cnt = cms.estimate(item)
        diff = est_cnt - true_cnt
        print(f"{item:<35} {true_cnt:<13} {est_cnt:<14} +{diff} (guaranteed >= 0)")

    print("\n[i] Notice: Count-Min guarantees zero underestimation and bounded error under small footprint.")


if __name__ == "__main__":
    main()
