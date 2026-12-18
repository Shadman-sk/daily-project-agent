import math
import random
import heapq
from typing import List, Tuple, Any, Optional


class UniformReservoir:
    """Algorithm R: Maintains a uniform random sample of size k over a stream of unknown length."""

    def __init__(self, k: int, seed: Optional[int] = None):
        self.k = k
        self.rng = random.Random(seed)
        self.sample: List[Any] = []
        self.total_seen = 0

    def feed(self, item: Any) -> None:
        self.total_seen += 1
        if len(self.sample) < self.k:
            self.sample.append(item)
        else:
            # Pick an index uniformly from [0, total_seen - 1]
            j = self.rng.randint(0, self.total_seen - 1)
            if j < self.k:
                self.sample[j] = item

    def get_sample(self) -> List[Any]:
        return list(self.sample)


class DecayedPriorityReservoir:
    """
    Time-decayed reservoir sampling (adapted from Efraimidis-Spirakis / Algorithm A-Res).
    Keys are generated as u^(1 / w), where w = exp(lambda * timestamp).
    More recent items have higher weights and thus higher retention probability,
    providing a recency-biased sample of bounded size k.
    """

    def __init__(self, k: int, decay_rate: float = 0.05, seed: Optional[int] = None):
        self.k = k
        self.decay_rate = decay_rate
        self.rng = random.Random(seed)
        # Min-heap storing tuples of (priority_key, item)
        self.heap: List[Tuple[float, Any]] = []
        self.total_seen = 0

    def feed(self, item: Any, timestamp: float) -> None:
        self.total_seen += 1
        # Weight grows exponentially with timestamp: w = exp(decay * timestamp)
        weight = math.exp(self.decay_rate * timestamp)
        u = self.rng.random()
        # Key drawn from u^(1/w); equivalent to -log(u)/w for standard exponential priority
        # Here we use key = u ** (1.0 / weight)
        key = u ** (1.0 / max(weight, 1e-9))

        if len(self.heap) < self.k:
            heapq.heappush(self.heap, (key, item))
        elif key > self.heap[0][0]:
            heapq.heapreplace(self.heap, (key, item))

    def get_sample(self) -> List[Any]:
        # Return items sorted by entry order or priority
        return [item for _, item in sorted(self.heap, key=lambda x: x[0], reverse=True)]


def main():
    print("=" * 60)
    print(" Reservoir Stream Sampler Demo ")
    print("=" * 60)

    stream_size = 10_000
    k = 5

    # 1. Uniform Reservoir (Algorithm R)
    uniform_res = UniformReservoir(k=k, seed=42)
    for i in range(stream_size):
        uniform_res.feed(f"item_{i}")

    print(f"\n[Uniform Reservoir (Algorithm R)]")
    print(f"Processed: {uniform_res.total_seen} items | Capacity: {k}")
    print(f"Retained Sample: {uniform_res.get_sample()}")

    # Statistical verification: distribution across quartiles
    trials = 2_000
    quartile_counts = [0, 0, 0, 0]
    q_size = stream_size // 4

    for trial in range(trials):
        sampler = UniformReservoir(k=1, seed=trial)
        for item_idx in range(stream_size):
            sampler.feed(item_idx)
        sampled_item = sampler.get_sample()[0]
        quartile_counts[sampled_item // q_size] += 1

    print("\nEmpirical Quartile Selection Frequencies (2000 trials, k=1):")
    for q_idx, count in enumerate(quartile_counts):
        pct = (count / trials) * 100
        bar = "#" * int(pct // 2)
        print(f"  Q{q_idx + 1} [Items {q_idx*2500:>4}-{(q_idx+1)*2500-1:>4}]: {count:>4} ({pct:5.1f}%) | {bar}")

    # 2. Decayed Priority Reservoir (Algorithm A-Res)
    # Simulating a stream arriving over 100 time ticks
    decayed_res = DecayedPriorityReservoir(k=8, decay_rate=0.08, seed=42)
    timestamps = list(range(100))
    for t in timestamps:
        event = f"log_t{t}"
        decayed_res.feed(event, timestamp=t)

    print(f"\n[Time-Decayed Priority Reservoir (A-Res)]")
    print(f"Processed: {decayed_res.total_seen} events | Capacity: 8 | Decay rate: 0.08")
    print("Retained Sample (ordered by priority):")
    for rank, item in enumerate(decayed_res.get_sample(), start=1):
        print(f"  Rank {rank}: {item}")

    print("\nNotice: Recent events (higher t) heavily dominate the sample while")
    print("still maintaining non-zero probability for historical tail events.")


if __name__ == "__main__":
    main()
