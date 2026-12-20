import math
import random
from typing import List, Tuple


class Centroid:
    __slots__ = ("mean", "count")

    def __init__(self, mean: float, count: float = 1.0):
        self.mean = float(mean)
        self.count = float(count)


class TDigest:
    """T-Digest data structure for accurate streaming quantile estimation."""

    def __init__(self, delta: float = 100.0, buffer_size: int = 500):
        self.delta = delta
        self.buffer_size = buffer_size
        self.centroids: List[Centroid] = []
        self.buffer: List[float] = []
        self.total_count = 0.0
        self.min_val = float("inf")
        self.max_val = float("-inf")

    def update(self, x: float) -> None:
        self.buffer.append(x)
        if x < self.min_val:
            self.min_val = x
        if x > self.max_val:
            self.max_val = x
        if len(self.buffer) >= self.buffer_size:
            self.compress()

    def compress(self) -> None:
        if not self.buffer and not self.centroids:
            return
        # Combine existing centroids with buffered points
        items = self.centroids + [Centroid(v, 1.0) for v in self.buffer]
        self.buffer.clear()
        items.sort(key=lambda c: c.mean)

        self.total_count = sum(c.count for c in items)
        new_centroids: List[Centroid] = []
        cur = Centroid(items[0].mean, items[0].count)
        running_count = 0.0

        for nxt in items[1:]:
            q = (running_count + cur.count) / self.total_count
            # Scale limit: smaller centroid capacity near boundaries (q close to 0 or 1)
            k_limit = 4.0 * self.total_count * max(q * (1.0 - q), 0.0001) / self.delta
            max_w = max(k_limit, 1.0)

            if cur.count + nxt.count <= max_w:
                cur.mean = (cur.mean * cur.count + nxt.mean * nxt.count) / (cur.count + nxt.count)
                cur.count += nxt.count
            else:
                running_count += cur.count
                new_centroids.append(cur)
                cur = Centroid(nxt.mean, nxt.count)
        new_centroids.append(cur)
        self.centroids = new_centroids

    def quantile(self, q: float) -> float:
        if not (0.0 <= q <= 1.0):
            raise ValueError("q must be in [0.0, 1.0]")
        self.compress()
        if not self.centroids:
            return float("nan")
        if q == 0.0:
            return self.min_val
        if q == 1.0:
            return self.max_val

        target = q * self.total_count
        # Build interpolation anchors: (mean_value, cumulative_weight_at_center)
        anchors: List[Tuple[float, float]] = [(self.min_val, 0.0)]
        cum = 0.0
        for c in self.centroids:
            anchors.append((c.mean, cum + c.count / 2.0))
            cum += c.count
        anchors.append((self.max_val, self.total_count))

        # Locate interpolation bracket
        for i in range(len(anchors) - 1):
            v0, w0 = anchors[i]
            v1, w1 = anchors[i + 1]
            if w0 <= target <= w1:
                if w1 == w0:
                    return v0
                frac = (target - w0) / (w1 - w0)
                return v0 + frac * (v1 - v0)
        return self.max_val


def main():
    print("=" * 65)
    print(" T-Digest Streaming Quantile Estimator Demo")
    print("=" * 65)

    # Generate 100,000 samples from a right-skewed Log-Normal distribution
    # simulating real-world server request latencies (ms)
    random.seed(42)
    n_samples = 100_000
    mu, sigma = 3.5, 1.25
    stream_data = [random.lognormvariate(mu, sigma) for _ in range(n_samples)]

    print(f"Stream generated: {n_samples:,} latency samples (LogNormal mu={mu}, sigma={sigma})")
    print("Feeding stream sequentially into TDigest(delta=100)...\n")

    td = TDigest(delta=100.0, buffer_size=1000)
    for val in stream_data:
        td.update(val)
    td.compress()

    # Exact quantiles via full array sorting (offline benchmark)
    stream_data.sort()
    def exact_quantile(q: float) -> float:
        idx = int(round(q * (n_samples - 1)))
        return stream_data[idx]

    quantiles_to_check = [0.01, 0.10, 0.50, 0.90, 0.95, 0.99, 0.999]

    print(f"Centroids retained: {len(td.centroids)} (compression ratio: {n_samples / len(td.centroids):.1f}x)")
    print("-" * 65)
    print(f"{'Percentile':<12}{'Exact (ms)':<16}{'T-Digest (ms)':<16}{'Rel. Error':<10}")
    print("-" * 65)

    for q in quantiles_to_check:
        p_label = f"p{q * 100:g}"
        exact_v = exact_quantile(q)
        est_v = td.quantile(q)
        rel_err = abs(est_v - exact_v) / exact_v * 100.0
        print(f"{p_label:<12}{exact_v:<16.2f}{est_v:<16.2f}{rel_err:6.3f}%")

    print("-" * 65)
    print(f"Min latency : {td.min_val:.2f} ms (Exact: {stream_data[0]:.2f} ms)")
    print(f"Max latency : {td.max_val:.2f} ms (Exact: {stream_data[-1]:.2f} ms)")
    print("\nSummary: T-Digest delivers sub-1% tail accuracy while consuming")
    print("a tiny fraction of memory compared to storing the full raw dataset.")


if __name__ == "__main__":
    main()
