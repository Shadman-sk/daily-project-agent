# Probabilistic CYK Syntactic Chart Parser

An implementation of the classic **Cocke-Younger-Kasami (CYK)** dynamic programming algorithm for **Probabilistic Context-Free Grammars (PCFG)** in Chomsky Normal Form (CNF).

When parsing ambiguous natural language sentences (such as prepositional phrase attachment), multiple valid syntactic trees exist. The CYK algorithm uses bottom-up dynamic programming in log-probability space to efficiently find the exact maximum-likelihood parse tree in $O(n^3 \cdot |G|)$ time.

## Features

- **Exact Viterbi CYK Search**: Evaluates all constituent spans bottom-up, keeping track of the optimal sub-derivation and backpointers.
- **Log-Probability Arithmetic**: Prevents floating-point underflow for deep syntax trees.
- **PP-Attachment Disambiguation**: Demonstrates solving the classic *"saw the star with a telescope"* ambiguity.
- **Dual Visualizations**: Formats the optimal tree as an indented ASCII diagram and standard Lisp S-expression.
- **Pure Python**: Zero external dependencies, standard library only.

## How to Run

```bash
python main.py
```

## Example Output

```text
Input Sentence:
  "the astronomer saw the star with a telescope"

Viterbi Best Parse Tree (ASCII):
└─ [S]
   ├─ [NP]
   │  ├─ [Det] -> 'the'
   │  └─ [N] -> 'astronomer'
   └─ [VP]
      ├─ [VP]
      │  ├─ [V] -> 'saw'
      │  └─ [NP]
      │     ├─ [Det] -> 'the'
      │     └─ [N] -> 'star'
      └─ [PP]
         ├─ [P] -> 'with'
         └─ [NP]
            ├─ [Det] -> 'a'
            └─ [N] -> 'telescope'

S-Expression Notation:
  (S (NP (Det the) (N astronomer)) (VP (VP (V saw) (NP (Det the) (N star))) (PP (P with) (NP (Det a) (N telescope)))))

Log Probability : -8.5448
Joint Prob (e^logp): 1.94553000e-04

Resolution:
  The grammar selected VP-attachment (saw [the star] [with a telescope])
  as the statistically favored semantic interpretation.
```
