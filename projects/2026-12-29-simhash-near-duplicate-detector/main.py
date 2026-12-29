import hashlib
import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def tokenize(text: str, ngram: int = 3) -> List[str]:
    """Extract character n-grams and normalized word tokens as features."""
    words = re.findall(r"\b\w+\b", text.lower())
    tokens = list(words)
    # Character n-grams capture local phrasing and typos robustly
    condensed = " ".join(words)
    tokens.extend(condensed[i : i + ngram] for i in range(max(0, len(condensed) - ngram + 1)))
    return tokens


def compute_simhash(text: str, bits: int = 64) -> int:
    """Generate a 64-bit SimHash fingerprint for text using feature hashing."""
    tokens = tokenize(text)
    if not tokens:
        return 0

    # Count token frequencies for weighting
    weights: Dict[str, int] = defaultdict(int)
    for t in tokens:
        weights[t] += 1

    v = [0] * bits
    for token, weight in weights.items():
        # Hash token to a 64-bit integer via sha256
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        h = int.from_bytes(digest[:8], byteorder="big")
        for i in range(bits):
            bit = (h >> i) & 1
            v[i] += weight if bit == 1 else -weight

    fingerprint = 0
    for i in range(bits):
        if v[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """Count differing bits between two 64-bit integers."""
    return (a ^ b).bit_count()


class SimHashIndex:
    """Multi-index hash table for sublinear Hamming ball neighbor search."""

    def __init__(self, max_distance: int = 3, bits: int = 64):
        self.k = max_distance
        self.bits = bits
        self.num_blocks = self.k + 1
        self.block_len = self.bits // self.num_blocks
        self.mask = (1 << self.block_len) - 1
        # One table per block partition
        self.tables: List[Dict[int, Set[str]]] = [defaultdict(set) for _ in range(self.num_blocks)]
        self.fingerprints: Dict[str, int] = {}

    def _block_key(self, fingerprint: int, block_idx: int) -> int:
        shift = block_idx * self.block_len
        return (fingerprint >> shift) & self.mask

    def add(self, doc_id: str, text: str) -> int:
        fp = compute_simhash(text, self.bits)
        self.fingerprints[doc_id] = fp
        for i in range(self.num_blocks):
            key = self._block_key(fp, i)
            self.tables[i][key].add(doc_id)
        return fp

    def query(self, text_or_fp, max_distance: int = None) -> List[Tuple[str, int]]:
        """Retrieve candidate doc_ids matching within max_distance bits."""
        if max_distance is None:
            max_distance = self.k
        fp = compute_simhash(text_or_fp, self.bits) if isinstance(text_or_fp, str) else text_or_fp

        # Candidate gathering via pigeonhole principle across blocks
        candidates: Set[str] = set()
        for i in range(self.num_blocks):
            key = self._block_key(fp, i)
            candidates.update(self.tables[i].get(key, set()))

        # Verification phase: exact Hamming distance calculation
        matches = []
        for doc_id in candidates:
            dist = hamming_distance(fp, self.fingerprints[doc_id])
            if dist <= max_distance:
                matches.append((doc_id, dist))

        matches.sort(key=lambda x: x[1])
        return matches


def main():
    corpus = {
        "doc1_orig": (
            "Distributed database systems replicate data across multiple cluster nodes "
            "to achieve high availability and fault tolerance in the presence of network partitions."
        ),
        "doc1_minor_edit": (
            "Distributed database systems replicate data across several cluster nodes "
            "to achieve high availability and fault tolerance during network partition events."
        ),
        "doc1_typo_edit": (
            "Distrbuted datbase systems replicate data across multiple cluster nodes "
            "to acheive high availability and fault tolerence in presence of net partitions."
        ),
        "doc2_article": (
            "Convolutional neural networks leverage spatial parameter sharing and pooling layers "
            "to effectively extract translation-invariant visual features from input images."
        ),
        "doc2_summary": (
            "Convolutional networks use spatial parameter sharing and pooling "
            "to extract translation-invariant visual representations from training images."
        ),
        "doc3_unrelated": (
            "French pastry chefs emphasize cold butter lamination to produce distinct flaky layers "
            "in authentic morning croissants and puff pastries."
        ),
    }

    print("=== Indexing Documents into SimHash Multi-Index (k=4) ===\n")
    index = SimHashIndex(max_distance=4)
    for doc_id, text in corpus.items():
        fp = index.add(doc_id, text)
        print(f"[{doc_id:16s}] FP: 0x{fp:016x} | Tokens: {len(tokenize(text))}")

    print("\n=== Query 1: Variant of Distributed Systems (Expected matches: doc1_*) ===")
    q1 = (
        "Distributed database systems replicate data across nodes to preserve "
        "high availability and fault tolerance during sudden network partitions."
    )
    matches_q1 = index.query(q1, max_distance=4)
    for match_id, dist in matches_q1:
        print(f"  -> Match: {match_id:16s} (Hamming Distance = {dist})")

    print("\n=== Query 2: Minor Variant of CNN Article (Expected matches: doc2_*) ===")
    q2 = "Convolutional neural networks use spatial parameter sharing to extract visual features from images."
    matches_q2 = index.query(q2, max_distance=4)
    for match_id, dist in matches_q2:
        print(f"  -> Match: {match_id:16s} (Hamming Distance = {dist})")

    print("\n=== Direct Distance Matrix (k=64 bits) ===")
    ids = list(corpus.keys())
    header = " ".join(f"{i[:6]:>7}" for i in ids)
    print(f"{'':16s} {header}")
    for id_a in ids:
        row = [f"{hamming_distance(index.fingerprints[id_a], index.fingerprints[id_b]):>7d}" for id_b in ids]
        print(f"{id_a:16s} {' '.join(row)}")


if __name__ == "__main__":
    main()
