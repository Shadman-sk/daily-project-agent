import math
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple


class BM25SearchEngine:
    """In-memory Okapi BM25 information retrieval engine."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: Dict[str, Dict[str, Any]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.inverted_index: Dict[str, Dict[str, int]] = defaultdict(dict)
        self.doc_freqs: Dict[str, int] = defaultdict(int)
        self.avg_doc_len: float = 0.0

    @staticmethod
    def tokenize(text: str) -> List[str]:
        """Basic alphanumeric word tokenization and lowercasing."""
        return re.findall(r"\b[a-z0-9_]+\b", text.lower())

    def add_document(self, doc_id: str, title: str, content: str) -> None:
        """Index a document with title and body text."""
        tokens = self.tokenize(f"{title} {content}")
        term_counts = Counter(tokens)
        doc_len = len(tokens)

        self.docs[doc_id] = {"title": title, "content": content, "length": doc_len}
        self.doc_lengths[doc_id] = doc_len

        for term, freq in term_counts.items():
            self.inverted_index[term][doc_id] = freq
            self.doc_freqs[term] += 1

        self.avg_doc_len = sum(self.doc_lengths.values()) / max(len(self.docs), 1)

    def _idf(self, term: str) -> float:
        """Calculate smoothed Inverse Document Frequency."""
        doc_count = len(self.docs)
        df = self.doc_freqs.get(term, 0)
        return math.log(((doc_count - df + 0.5) / (df + 0.5)) + 1.0)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Rank indexed documents against query terms using BM25 formula."""
        query_tokens = self.tokenize(query)
        if not query_tokens or not self.docs:
            return []

        scores: Dict[str, float] = defaultdict(float)
        for term in set(query_tokens):
            if term not in self.inverted_index:
                continue
            idf = self._idf(term)
            for doc_id, tf in self.inverted_index[term].items():
                doc_len = self.doc_lengths[doc_id]
                denom = tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_len))
                numerator = tf * (self.k1 + 1)
                scores[doc_id] += idf * (numerator / denom)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [
            {
                "doc_id": doc_id,
                "title": self.docs[doc_id]["title"],
                "score": round(score, 4),
                "snippet": self._generate_snippet(self.docs[doc_id]["content"], query_tokens),
            }
            for doc_id, score in ranked
        ]

    def _generate_snippet(self, content: str, query_tokens: List[str]) -> str:
        """Find and highlight the most query-dense sentence in content."""
        sentences = re.split(r"(?<=[.!?])\s+", content.strip())
        if not sentences:
            return ""

        target_terms = set(query_tokens)

        def sentence_score(s: str) -> int:
            s_tokens = set(self.tokenize(s))
            return len(s_tokens.intersection(target_terms))

        best_sentence = max(sentences, key=sentence_score)

        # Highlight matched words in bold/brackets
        def highlight(match: re.Match) -> str:
            return f"[{match.group(0)}]"

        pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in target_terms) + r")\b", re.IGNORECASE)
        return pattern.sub(highlight, best_sentence)


def main() -> None:
    engine = BM25SearchEngine()

    documents: List[Tuple[str, str, str]] = [
        (
            "doc1",
            "Attention and Transformers",
            "The transformer model relies on multi-head self-attention mechanisms to capture dependencies "
            "between tokens without recurring sequence steps. Self-attention dynamically computes weights across inputs.",
        ),
        (
            "doc2",
            "Gradient Descent Optimization",
            "Stochastic gradient descent updates model parameters using mini-batches. Optimizers like Adam combine "
            "momentum and adaptive learning rates to escape saddle points.",
        ),
        (
            "doc3",
            "Database Indexing Strategies",
            "B-tree and LSM-tree indexes accelerate search queries in relational and key-value databases. "
            "An efficient index minimizes disk I/O operations and lookup latencies.",
        ),
        (
            "doc4",
            "Cache Eviction Algorithms",
            "Least Recently Used and Adaptive Replacement Cache ensure memory efficiency. When cache hits increase, "
            "overall database query throughput rises substantially.",
        ),
        (
            "doc5",
            "Python Generators and Coroutines",
            "Generators produce values lazily using the yield statement, conserving memory. Coroutines extend this "
            "model to allow asynchronous cooperative multitasking.",
        ),
    ]

    print("Indexing 5 documents...")
    for doc_id, title, content in documents:
        engine.add_document(doc_id, title, content)

    queries = [
        "transformer self-attention mechanism",
        "database cache lookup queries",
        "adaptive learning rate gradient",
    ]

    print("\n--- Running BM25 Search Queries ---\n")
    for q in queries:
        print(f"Query: '{q}'")
        results = engine.search(q, top_k=2)
        if not results:
            print("  No results found.")
        for rank, res in enumerate(results, 1):
            print(f"  {rank}. [{res['score']}] {res['title']} (ID: {res['doc_id']})")
            print(f"     Snippet: \"{res['snippet']}\"")
        print()


if __name__ == "__main__":
    main()
