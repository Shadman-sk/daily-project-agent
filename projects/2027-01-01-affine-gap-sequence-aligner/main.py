import math
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class AlignmentResult:
    score: float
    aligned_seq1: str
    aligned_seq2: str
    matches: int
    mismatches: int
    gaps: int

    @property
    def identity_pct(self) -> float:
        total = len(self.aligned_seq1)
        return (self.matches / total * 100.0) if total > 0 else 0.0


class AffineGapAligner:
    """Gotoh's dynamic programming global aligner with affine gap penalties."""

    def __init__(
        self,
        match_score: float = 2.0,
        mismatch_score: float = -1.0,
        gap_open: float = 3.0,
        gap_extend: float = 0.5,
    ):
        self.match_score = match_score
        self.mismatch_score = mismatch_score
        self.gap_open = gap_open
        self.gap_extend = gap_extend

    def align(self, seq1: str, seq2: str) -> AlignmentResult:
        m, n = len(seq1), len(seq2)
        neg_inf = -1e9

        # M[i][j]: optimal alignment ending in match/mismatch
        # X[i][j]: optimal alignment ending in deletion (gap in seq2)
        # Y[i][j]: optimal alignment ending in insertion (gap in seq1)
        M = [[neg_inf] * (n + 1) for _ in range(m + 1)]
        X = [[neg_inf] * (n + 1) for _ in range(m + 1)]
        Y = [[neg_inf] * (n + 1) for _ in range(m + 1)]

        M[0][0] = 0.0
        for i in range(1, m + 1):
            X[i][0] = -(self.gap_open + i * self.gap_extend)
        for j in range(1, n + 1):
            Y[0][j] = -(self.gap_open + j * self.gap_extend)

        cost_open = self.gap_open + self.gap_extend
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                sub = self.match_score if seq1[i - 1] == seq2[j - 1] else self.mismatch_score
                M[i][j] = sub + max(M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1])

                X[i][j] = max(
                    M[i - 1][j] - cost_open,
                    X[i - 1][j] - self.gap_extend,
                    Y[i - 1][j] - cost_open,
                )
                Y[i][j] = max(
                    M[i][j - 1] - cost_open,
                    Y[i][j - 1] - self.gap_extend,
                    X[i][j - 1] - cost_open,
                )

        # Traceback
        scores = [M[m][n], X[m][n], Y[m][n]]
        best_score = max(scores)
        state = scores.index(best_score)  # 0: M, 1: X, 2: Y

        aln1, aln2 = [], []
        i, j = m, n

        while i > 0 or j > 0:
            if state == 0:  # From M
                aln1.append(seq1[i - 1])
                aln2.append(seq2[j - 1])
                prevs = [M[i - 1][j - 1], X[i - 1][j - 1], Y[i - 1][j - 1]]
                state = prevs.index(max(prevs))
                i -= 1
                j -= 1
            elif state == 1:  # From X (seq1 consumed, seq2 has gap)
                aln1.append(seq1[i - 1])
                aln2.append("-")
                if i > 1 and math.isclose(X[i][j], X[i - 1][j] - self.gap_extend, abs_tol=1e-6):
                    state = 1
                elif math.isclose(X[i][j], M[i - 1][j] - cost_open, abs_tol=1e-6):
                    state = 0
                else:
                    state = 2
                i -= 1
            else:  # From Y (seq2 consumed, seq1 has gap)
                aln1.append("-")
                aln2.append(seq2[j - 1])
                if j > 1 and math.isclose(Y[i][j], Y[i][j - 1] - self.gap_extend, abs_tol=1e-6):
                    state = 2
                elif math.isclose(Y[i][j], M[i][j - 1] - cost_open, abs_tol=1e-6):
                    state = 0
                else:
                    state = 1
                j -= 1

        aligned1 = "".join(reversed(aln1))
        aligned2 = "".join(reversed(aln2))
        matches = sum(1 for a, b in zip(aligned1, aligned2) if a == b and a != "-")
        gaps = sum(1 for a, b in zip(aligned1, aligned2) if a == "-" or b == "-")
        mismatches = len(aligned1) - matches - gaps

        return AlignmentResult(best_score, aligned1, aligned2, matches, mismatches, gaps)

    @staticmethod
    def format_alignment(result: AlignmentResult) -> str:
        symbols = []
        for a, b in zip(result.aligned_seq1, result.aligned_seq2):
            if a == b and a != "-":
                symbols.append("|")
            elif a == "-" or b == "-":
                symbols.append(" ")
            else:
                symbols.append(".")
        middle = "".join(symbols)

        lines = [
            f"Seq 1:  {result.aligned_seq1}",
            f"        {middle}",
            f"Seq 2:  {result.aligned_seq2}",
            f"Score: {result.score:.2f} | Identity: {result.identity_pct:.1f}% "
            f"(Matches: {result.matches}, Mismatches: {result.mismatches}, Gaps: {result.gaps})",
        ]
        return "\n".join(lines)


if __name__ == "__main__":
    print("=== Affine Gap Sequence Aligner (Gotoh 1982) ===\n")

    # Demo 1: DNA sequence with a long contiguous deletion
    aligner_affine = AffineGapAligner(match_score=2.0, mismatch_score=-1.0, gap_open=4.0, gap_extend=0.5)
    seq_a = "GATTACAGATTAGACACTTAGA"
    seq_b = "GATTACAACACTTAGA"  # contiguous deletion of 'GATTAG'

    print("Test 1: Affine Gap Model (Favors single cohesive block deletions)")
    res_affine = aligner_affine.align(seq_a, seq_b)
    print(AffineGapAligner.format_alignment(res_affine))

    print("\n" + "-" * 55 + "\n")

    # Demo 2: Protein fragment alignment
    aligner_protein = AffineGapAligner(match_score=3.0, mismatch_score=-1.0, gap_open=5.0, gap_extend=1.0)
    prot1 = "HEAGAWGHEE"
    prot2 = "P-AWHEAE".replace("-", "")  # PAWHEAE

    print("Test 2: Protein Peptide Homology Alignment")
    res_prot = aligner_protein.align(prot1, prot2)
    print(AffineGapAligner.format_alignment(res_prot))
