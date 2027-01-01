# Affine Gap Sequence Aligner

An implementation of **Gotoh's algorithm (1982)** for pairwise sequence alignment with affine gap penalties. In biological and textual sequences, contiguous insertions/deletions (indels) are common evolutionary events. Standard linear gap penalties scatter indels unnaturally, whereas an affine gap penalty differentiates between **gap opening** ($d$) and **gap extension** ($e$):

$$\text{Cost}(k) = \text{gap\_open} + k \times \text{gap\_extend}$$

Gotoh decomposes the dynamic programming search into three coupled state matrices ($M, X, Y$) to achieve exact optimal alignment in $O(NM)$ time instead of naive $O(NM^2)$.

## Features

- Exact global alignment with three-matrix state decomposition ($M$ match, $X$ deletion, $Y$ insertion).
- Configurable scoring parameters (match reward, mismatch cost, gap opening, gap extension).
- Backtracking reconstruction with alignment match visualization (`|` match, `.` substitution, ` ` gap).
- Summary statistics: identity percentage, match/mismatch tally, and total gap elements.
- Pure Python with standard library only.

## Running the Demo

```bash
python main.py
```

## Example Output

```text
=== Affine Gap Sequence Aligner (Gotoh 1982) ===

Test 1: Affine Gap Model (Favors single cohesive block deletions)
Seq 1:  GATTACAGATTAGACACTTAGA
        |||||||      |||||||||
Seq 2:  GATTACA------ACACTTAGA
Score: 25.00 | Identity: 72.7% (Matches: 16, Mismatches: 0, Gaps: 6)

-------------------------------------------------------

Test 2: Protein Peptide Homology Alignment
Seq 1:  HEAGAWGHE-E
        .   || || .
Seq 2:  P---AW-HEAE
Score: 4.00 | Identity: 36.4% (Matches: 4, Mismatches: 2, Gaps: 5)
```
