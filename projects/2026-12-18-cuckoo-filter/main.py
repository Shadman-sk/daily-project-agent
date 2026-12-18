import hashlib
import math
import random
import sys


class CuckooFilter:
    """Space-efficient probabilistic set supporting insert, lookup, and delete."""

    def __init__(self, capacity: int = 1000, bucket_size: int = 4, max_kicks: int = 500, fp_bytes: int = 1):
        target_buckets = max(1, capacity // bucket_size)
        # Round up to next power of 2 to preserve XOR invertibility with bitmask
        self.num_buckets = 1 << math.ceil(math.log2(target_buckets))
        self.mask = self.num_buckets - 1
        self.bucket_size = bucket_size
        self.max_kicks = max_kicks
        self.fp_bytes = fp_bytes
        self.buckets = [[] for _ in range(self.num_buckets)]
        self.count = 0

    def _hash(self, item: str) -> int:
        digest = hashlib.sha256(item.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def _fingerprint(self, item: str) -> int:
        digest = hashlib.md5(item.encode("utf-8")).digest()
        fp = int.from_bytes(digest[:self.fp_bytes], "big")
        return fp if fp != 0 else 1  # 0 reserved as empty indicator

    def _alt_index(self, index: int, fp: int) -> int:
        fp_bytes = fp.to_bytes(self.fp_bytes, "big")
        fp_hash = int.from_bytes(hashlib.sha256(fp_bytes).digest()[:8], "big")
        return (index ^ fp_hash) & self.mask

    def insert(self, item: str) -> bool:
        """Insert item into filter. Returns True on success, False if full."""
        fp = self._fingerprint(item)
        i1 = self._hash(item) & self.mask
        i2 = self._alt_index(i1, fp)

        for bucket_idx in (i1, i2):
            if len(self.buckets[bucket_idx]) < self.bucket_size:
                self.buckets[bucket_idx].append(fp)
                self.count += 1
                return True

        # Both candidate buckets full: kick out random items along alternating paths
        curr_idx = random.choice([i1, i2])
        curr_fp = fp
        for _ in range(self.max_kicks):
            slot = random.randrange(self.bucket_size)
            curr_fp, self.buckets[curr_idx][slot] = self.buckets[curr_idx][slot], curr_fp
            curr_idx = self._alt_index(curr_idx, curr_fp)
            if len(self.buckets[curr_idx]) < self.bucket_size:
                self.buckets[curr_idx].append(curr_fp)
                self.count += 1
                return True
        return False  # Filter capacity exhausted

    def contains(self, item: str) -> bool:
        """Check if item is probably in the filter (no false negatives)."""
        fp = self._fingerprint(item)
        i1 = self._hash(item) & self.mask
        if fp in self.buckets[i1]:
            return True
        i2 = self._alt_index(i1, fp)
        return fp in self.buckets[i2]

    def delete(self, item: str) -> bool:
        """Remove an item fingerprint from the filter."""
        fp = self._fingerprint(item)
        i1 = self._hash(item) & self.mask
        if fp in self.buckets[i1]:
            self.buckets[i1].remove(fp)
            self.count -= 1
            return True
        i2 = self._alt_index(i1, fp)
        if fp in self.buckets[i2]:
            self.buckets[i2].remove(fp)
            self.count -= 1
            return True
        return False

    @property
    def load_factor(self) -> float:
        return self.count / (self.num_buckets * self.bucket_size)


def main():
    random.seed(42)
    print("=== Cuckoo Filter Demonstration ===\n")

    # 1. Initialize filter for network IP blocklist
    cf = CuckooFilter(capacity=1000, bucket_size=4, fp_bytes=1)
    print(f"Config: {cf.num_buckets} buckets x {cf.bucket_size} slots = {cf.num_buckets * cf.bucket_size} capacity")
    print(f"Fingerprint size: {cf.fp_bytes * 8} bits (theoretical max false positive rate ~ {2 * cf.bucket_size / 256:.2%})\n")

    # 2. Populate blocklist
    blocked_ips = [f"192.168.{i // 250}.{i % 250}" for i in range(600)]
    inserted = sum(cf.insert(ip) for ip in blocked_ips)
    print(f"Inserted {inserted}/{len(blocked_ips)} IPs. Current load factor: {cf.load_factor:.2%}")

    # 3. Test True Positives
    tp = sum(cf.contains(ip) for ip in blocked_ips)
    print(f"True Positive Rate: {tp / len(blocked_ips):.1%} ({tp}/{len(blocked_ips)})")

    # 4. Test False Positives on unseen traffic
    clean_ips = [f"10.0.{i // 250}.{i % 250}" for i in range(10000)]
    fp_count = sum(cf.contains(ip) for ip in clean_ips)
    empirical_fpr = fp_count / len(clean_ips)
    print(f"Empirical False Positive Rate: {empirical_fpr:.2%} ({fp_count}/{len(clean_ips)} clean IPs flagged)")

    # 5. Demonstrate Dynamic Deletions (Bloom filters cannot do this!)
    ips_to_remove = blocked_ips[:50]
    for ip in ips_to_remove:
        cf.delete(ip)
    print(f"\nDeleted {len(ips_to_remove)} entries from blocklist. New load factor: {cf.load_factor:.2%}")

    removed_still_present = sum(cf.contains(ip) for ip in ips_to_remove)
    remaining_still_present = sum(cf.contains(ip) for ip in blocked_ips[50:])
    print(f"Lookups on deleted IPs: {removed_still_present}/{len(ips_to_remove)} flagged (expected 0 or FPR residual)")
    print(f"Lookups on remaining IPs: {remaining_still_present}/{len(blocked_ips) - 50} retained ({remaining_still_present / (len(blocked_ips) - 50):.1%})")

    # 6. Memory comparison
    filter_bytes = cf.num_buckets * cf.bucket_size * cf.fp_bytes
    set_bytes = sys.getsizeof(set(blocked_ips))
    print(f"\nRaw filter fingerprint storage: ~{filter_bytes} bytes")
    print(f"Python set storage for same entries: ~{set_bytes} bytes (approx {set_bytes / filter_bytes:.1f}x larger)")


if __name__ == "__main__":
    main()
