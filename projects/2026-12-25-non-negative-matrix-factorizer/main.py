"""Non-negative Matrix Factorization (NMF) via Lee-Seung Multiplicative Updates.

Decomposes a non-negative data matrix V (n x m) into two low-rank non-negative
matrices W (n x k) and H (k x m) such that V ~ W * H, minimizing Frobenius error.
Useful for unsupervised topic modeling, feature extraction, and dimensionality reduction.
"""

import math
import random
from typing import List, Tuple


def transpose(A: List[List[float]]) -> List[List[float]]:
    """Return matrix transpose."""
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    """Multiply matrix A (n x p) by matrix B (p x m)."""
    n, p, m = len(A), len(A[0]), len(B[0])
    result = [[0.0] * m for _ in range(n)]
    for i in range(n):
        for k in range(p):
            aik = A[i][k]
            if aik != 0.0:
                for j in range(m):
                    result[i][j] += aik * B[k][j]
    return result


def frobenius_distance(A: List[List[float]], B: List[List[float]]) -> float:
    """Compute Frobenius norm ||A - B||_F."""
    total = 0.0
    for i in range(len(A)):
        for j in range(len(A[0])):
            diff = A[i][j] - B[i][j]
            total += diff * diff
    return math.sqrt(total)


class NMF:
    """Non-negative Matrix Factorization using Frobenius multiplicative updates."""

    def __init__(self, n_components: int = 2, max_iter: int = 200, tol: float = 1e-4, seed: int = 42):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.W: List[List[float]] = []
        self.H: List[List[float]] = []
        self.reconstruction_err_: float = 0.0

    def fit_transform(self, V: List[List[float]]) -> List[List[float]]:
        """Factorize matrix V into W and H, returning W (document-topic representations)."""
        n = len(V)
        m = len(V[0])
        k = self.n_components
        eps = 1e-9

        rng = random.Random(self.seed)
        # Initialize W and H with small positive random values
        self.W = [[rng.uniform(0.1, 1.0) for _ in range(k)] for _ in range(n)]
        self.H = [[rng.uniform(0.1, 1.0) for _ in range(m)] for _ in range(k)]

        prev_err = float("inf")

        for _ in range(self.max_iter):
            # Update H: H <- H * (W^T * V) / (W^T * W * H + eps)
            Wt = transpose(self.W)
            WtV = matmul(Wt, V)
            WtWH = matmul(matmul(Wt, self.W), self.H)
            for i in range(k):
                for j in range(m):
                    self.H[i][j] *= WtV[i][j] / (WtWH[i][j] + eps)

            # Update W: W <- W * (V * H^T) / (W * H * H^T + eps)
            Ht = transpose(self.H)
            VHt = matmul(V, Ht)
            WHHt = matmul(matmul(self.W, self.H), Ht)
            for i in range(n):
                for j in range(k):
                    self.W[i][j] *= VHt[i][j] / (WHHt[i][j] + eps)

            # Convergence check
            approx = matmul(self.W, self.H)
            err = frobenius_distance(V, approx)
            if abs(prev_err - err) < self.tol:
                prev_err = err
                break
            prev_err = err

        self.reconstruction_err_ = prev_err
        return self.W


def build_bow_matrix(docs: List[str]) -> Tuple[List[List[float]], List[str]]:
    """Extract Bag-of-Words document-term matrix and sorted vocabulary."""
    tokenized = [doc.lower().replace(".", "").replace(",", "").split() for doc in docs]
    vocab = sorted(list({w for tokens in tokenized for w in tokens}))
    word_idx = {w: i for i, w in enumerate(vocab)}

    matrix = []
    for tokens in tokenized:
        row = [0.0] * len(vocab)
        for w in tokens:
            row[word_idx[w]] += 1.0
        matrix.append(row)
    return matrix, vocab


def main():
    documents = [
        "telescope observatory stars orbit galaxy planet telescope",
        "galaxy galaxy stars orbit telescope astronomy telescope",
        "baking flour bread oven dough pastry yeast",
        "bread yeast dough flour recipe kitchen baking",
        "planet orbit astronomy stars observatory space telescope",
        "pastry recipe oven kitchen flour butter dough",
    ]

    v_mat, vocab = build_bow_matrix(documents)
    n_topics = 2

    print(f"Dataset: {len(documents)} documents across {len(vocab)} distinct vocabulary terms.")
    nmf = NMF(n_components=n_topics, max_iter=300, tol=1e-5, seed=7)
    w_weights = nmf.fit_transform(v_mat)

    print(f"Converged with Frobenius Reconstruction Error: {nmf.reconstruction_err_:.4f}\n")

    print("--- Top Keywords Discovered Per Topic ---")
    for topic_idx in range(n_topics):
        topic_vector = nmf.H[topic_idx]
        indexed_weights = list(enumerate(topic_vector))
        indexed_weights.sort(key=lambda item: item[1], reverse=True)
        top_terms = [f"{vocab[i]} ({weight:.2f})" for i, weight in indexed_weights[:5]]
        print(f"Topic #{topic_idx + 1}: {', '.join(top_terms)}")

    print("\n--- Document Topic Proportions (W matrix) ---")
    for i, doc in enumerate(documents):
        w_row = w_weights[i]
        norm = sum(w_row) + 1e-9
        p1, p2 = w_row[0] / norm, w_row[1] / norm
        preview = doc[:38] + ("..." if len(doc) > 38 else "")
        print(f"Doc {i+1} [{preview:<41}] -> Topic 1: {p1:5.1%}, Topic 2: {p2:5.1%}")


if __name__ == "__main__":
    main()
