import hashlib
import random
from collections import defaultdict
from itertools import combinations


class MinHashLSH:
    """Locality Sensitive Hashing (LSH) using MinHash signatures for fast
    sub-quadratic near-duplicate text detection."""

    PRIME = 2147483647  # 2^31 - 1

    def __init__(self, num_perm: int = 64, bands: int = 16, seed: int = 42):
        assert num_perm % bands == 0, "num_perm must be divisible by bands"
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands

        # Generate universal hash family coefficients: (a * x + b) % PRIME
        rng = random.Random(seed)
        self.hash_a = [rng.randint(1, self.PRIME - 1) for _ in range(num_perm)]
        self.hash_b = [rng.randint(0, self.PRIME - 1) for _ in range(num_perm)]

        self.buckets = defaultdict(list)
        self.signatures = {}
        self.documents = {}

    def _shingle(self, text: str, k: int = 3) -> set[int]:
        words = [w.strip(".,!?;:'\"()[]").lower() for w in text.split()]
        words = [w for w in words if w]
        if len(words) < k:
            return {int.from_bytes(hashlib.md5(" ".join(words).encode()).digest()[:4], "big")}
        shingles = set()
        for i in range(len(words) - k + 1):
            token = " ".join(words[i : i + k])
            # Map token string to a 31-bit integer hash
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big") & 0x7FFFFFFF
            shingles.add(h)
        return shingles

    def _minhash(self, shingles: set[int]) -> list[int]:
        if not shingles:
            return [0] * self.num_perm
        sig = []
        for a, b in zip(self.hash_a, self.hash_b):
            min_val = min((a * h + b) % self.PRIME for h in shingles)
            sig.append(min_val)
        return sig

    def index(self, doc_id: str, text: str):
        """Index a document by computing its signature and populating LSH bands."""
        shingles = self._shingle(text)
        sig = self._minhash(shingles)
        self.signatures[doc_id] = sig
        self.documents[doc_id] = (text, shingles)

        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            band_subsig = tuple(sig[start : start + self.rows_per_band])
            bucket_key = (band_idx, band_subsig)
            self.buckets[bucket_key].append(doc_id)

    def find_candidates(self) -> set[tuple[str, str]]:
        """Retrieve candidate duplicate pairs that collide in at least one band."""
        candidates = set()
        for doc_ids in self.buckets.values():
            if len(doc_ids) > 1:
                for d1, d2 in combinations(sorted(doc_ids), 2):
                    candidates.add((d1, d2))
        return candidates

    @staticmethod
    def jaccard(set1: set, set2: set) -> float:
        if not set1 or not set2:
            return 0.0
        return len(set1 & set2) / len(set1 | set2)

    def estimate_similarity(self, sig1: list[int], sig2: list[int]) -> float:
        matches = sum(1 for a, b in zip(sig1, sig2) if a == b)
        return matches / self.num_perm

    def cluster_duplicates(self, threshold: float = 0.5) -> list[set[str]]:
        """Find near-duplicate clusters using candidate collision and similarity threshold."""
        candidates = self.find_candidates()
        adj = defaultdict(set)
        for d1, d2 in candidates:
            shingles1 = self.documents[d1][1]
            shingles2 = self.documents[d2][1]
            exact_jaccard = self.jaccard(shingles1, shingles2)
            if exact_jaccard >= threshold:
                adj[d1].add(d2)
                adj[d2].add(d1)

        visited = set()
        clusters = []
        for doc_id in self.documents:
            if doc_id not in visited:
                cluster = set()
                stack = [doc_id]
                while stack:
                    curr = stack.pop()
                    if curr not in cluster:
                        cluster.add(curr)
                        visited.add(curr)
                        stack.extend(adj[curr] - cluster)
                if len(cluster) > 1:
                    clusters.append(cluster)
        return clusters


def main():
    corpus = {
        "doc_1": "Machine learning models require substantial high quality training data for generalization.",
        "doc_2": "Machine learning models require substantial high quality training data for generalization!",
        "doc_3": "Deep learning models require substantial high quality training data for fast generalization.",
        "doc_4": "The quick brown fox jumps gracefully over the lazy sleeping dog near the riverbank.",
        "doc_5": "The quick brown fox jumps quickly over the lazy sleeping dog near the sunny riverbank.",
        "doc_6": "Standard numerical optimization methods include gradient descent and conjugate gradient algorithms.",
    }

    # Theoretical threshold = (1 / bands) ** (1 / rows_per_band) = (1/16)**(1/4) ~= 0.50
    lsh = MinHashLSH(num_perm=64, bands=16, seed=2026)

    print("Indexing corpus...")
    for doc_id, text in corpus.items():
        lsh.index(doc_id, text)

    print(f"Total documents indexed: {len(corpus)}")
    print("\n--- Candidate Duplicate Pair Analysis ---")
    candidates = sorted(lsh.find_candidates())

    for d1, d2 in candidates:
        s1, s2 = lsh.documents[d1][1], lsh.documents[d2][1]
        exact_sim = lsh.jaccard(s1, s2)
        est_sim = lsh.estimate_similarity(lsh.signatures[d1], lsh.signatures[d2])
        print(f"{d1} <-> {d2}:")
        print(f"  Exact Jaccard : {exact_sim:.3f}")
        print(f"  MinHash Est.  : {est_sim:.3f}")
        print(f"  Match verdict : {'NEAR-DUPLICATE' if exact_sim >= 0.45 else 'DISTINCT'}")

    print("\n--- Duplicate Clusters (Threshold >= 0.45) ---")
    clusters = lsh.cluster_duplicates(threshold=0.45)
    for i, cluster in enumerate(clusters, 1):
        print(f"Cluster {i}: {sorted(cluster)}")
        for doc_id in sorted(cluster):
            print(f"  - [{doc_id}]: {corpus[doc_id]}")


if __name__ == "__main__":
    main()
