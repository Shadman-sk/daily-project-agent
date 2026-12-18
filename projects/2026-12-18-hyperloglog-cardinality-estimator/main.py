import hashlib
import math
import random
from typing import Iterable, List


class HyperLogLog:
    """Probabilistic cardinality estimator using the HyperLogLog algorithm.

    Maintains m = 2^p registers using 64-bit hashes, providing low-memory
    distinct-element estimation with small-cardinality linear counting bias correction.
    """

    def __init__(self, p: int = 10):
        if not (4 <= p <= 16):
            raise ValueError("Precision p must be between 4 and 16.")
        self.p = p
        self.m = 1 << p
        self.registers: List[int] = [0] * self.m
        self.alpha = self._compute_alpha(self.m)

    @staticmethod
    def _compute_alpha(m: int) -> float:
        if m == 16:
            return 0.673
        elif m == 32:
            return 0.697
        elif m == 64:
            return 0.709
        else:
            return 0.7213 / (1.0 + 1.079 / m)

    @staticmethod
    def _hash(item: str) -> int:
        # 64-bit unsigned integer derived from SHA-256
        digest = hashlib.sha256(item.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big")

    def _leading_zeros(self, value: int, max_bits: int) -> int:
        if value == 0:
            return max_bits + 1
        # Number of leading zeros in the lower max_bits
        binary = bin(value)[2:].zfill(max_bits)
        return len(binary) - len(binary.lstrip("0")) + 1

    def add(self, item: str) -> None:
        """Insert an element into the HyperLogLog sketch."""
        h = self._hash(str(item))
        # First p bits determine register index
        idx = h >> (64 - self.p)
        # Remaining (64 - p) bits determine rank (leading zeros + 1)
        w = h & ((1 << (64 - self.p)) - 1)
        rank = self._leading_zeros(w, 64 - self.p)
        if rank > self.registers[idx]:
            self.registers[idx] = rank

    def count(self) -> int:
        """Estimate the number of distinct elements seen so far."""
        # Harmonic mean of 2^(-register)
        sum_inv = sum(2.0 ** (-reg) for reg in self.registers)
        raw_estimate = self.alpha * (self.m**2) / sum_inv

        # Small cardinality correction via Linear Counting
        if raw_estimate <= 2.5 * self.m:
            zeros = self.registers.count(0)
            if zeros != 0:
                return round(self.m * math.log(self.m / zeros))
        return round(raw_estimate)

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        """Return a new HyperLogLog sketch representing the union of two sketches."""
        if self.p != other.p:
            raise ValueError("Cannot merge HyperLogLog sketches with different precisions.")
        merged = HyperLogLog(self.p)
        merged.registers = [max(a, b) for a, b in zip(self.registers, other.registers)]
        return merged

    def standard_error(self) -> float:
        """Theoretical standard error (1.04 / sqrt(m))."""
        return 1.04 / math.sqrt(self.m)


def run_demo():
    print("=" * 62)
    print("       HyperLogLog Stream Cardinality Estimator Demo       ")
    print("=" * 62)

    p = 10  # 1024 registers (~1 KB memory footprint)
    hll_a = HyperLogLog(p=p)
    hll_b = HyperLogLog(p=p)

    print(f"Registers (m): {hll_a.m} (p={p})")
    print(f"Theoretical relative error: {hll_a.standard_error() * 100:.2f}%")
    print(f"Memory usage per sketch: ~{hll_a.m} bytes (6-bit ints packed or byte array)\n")

    # Generate partition A: 25,000 distinct items (with duplicates, total 60,000 events)
    random.seed(42)
    pool_a = [f"user_a_{i}" for i in range(25_000)]
    stream_a = [random.choice(pool_a) for _ in range(60_000)]

    # Generate partition B: 20,000 distinct items, with 5,000 overlapping with partition A
    pool_b = pool_a[-5_000:] + [f"user_b_{i}" for i in range(15_000)]
    stream_b = [random.choice(pool_b) for _ in range(50_000)]

    # Ingest Partition A
    for item in stream_a:
        hll_a.add(item)

    # Ingest Partition B
    for item in stream_b:
        hll_b.add(item)

    # Merge Partitions (Union)
    hll_union = hll_a.merge(hll_b)

    # Ground truth calculations
    exact_a = len(set(stream_a))
    exact_b = len(set(stream_b))
    exact_union = len(set(stream_a) | set(stream_b))

    results = [
        ("Partition A (e.g. Day 1)", exact_a, hll_a.count()),
        ("Partition B (e.g. Day 2)", exact_b, hll_b.count()),
        ("Union (Day 1 + Day 2)", exact_union, hll_union.count()),
    ]

    print(f"{'Dataset':<26} | {'Exact':>8} | {'HLL Estimate':>13} | {'Rel Error':>10}")
    print("-" * 65)
    for name, exact, est in results:
        rel_error = abs(est - exact) / exact * 100.0
        print(f"{name:<26} | {exact:>8,d} | {est:>13,d} | {rel_error:>9.2f}%")
    print("-" * 65)

    print("\nKey observation: Merging sketches produces an accurate union count")
    print("without storing raw items or replaying individual event streams.")


if __name__ == "__main__":
    run_demo()
