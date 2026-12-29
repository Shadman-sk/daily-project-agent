# SimHash Near-Duplicate Detector

A lightweight, self-contained implementation of Moses Charikar's 64-bit **SimHash** algorithm combined with a **Hamming Multi-Index table** for near-duplicate text detection.

## How It Works

1. **Feature Extraction & Weighting**: Text is parsed into word tokens and overlapping character 3-grams to remain robust against typos, word reordering, and light paraphrasing.
2. **64-bit SimHash**: Each feature hash projects weights onto a 64-dimensional accumulator vector. The resulting bit is `1` if the accumulated weight is positive, `0` otherwise. Cosine distance between text documents maps directly to Hamming distance between their fingerprints.
3. **Pigeonhole Multi-Index**: To find documents within Hamming distance $k$ without scanning the entire corpus, the 64-bit key is partitioned into $k + 1$ blocks. Two fingerprints differing by at most $k$ bits must share at least one identical block, allowing sublinear candidate lookup.

## Running the Project

No external packages are required (uses Python standard library exclusively):

```bash
python main.py
```

## Example Output

```text
=== Indexing Documents into SimHash Multi-Index (k=4) ===

[doc1_orig       ] FP: 0x9e3f699042a969db | Tokens: 139
[doc1_minor_edit ] FP: 0x9e3f699042a969db | Tokens: 139
[doc1_typo_edit  ] FP: 0x9e3f699242a949db | Tokens: 131
[doc2_article    ] FP: 0x5a18d184cf43d22e | Tokens: 132
[doc2_summary    ] FP: 0x5a18d1a4cf43d22e | Tokens: 114
[doc3_unrelated  ] FP: 0x3344607b314995f5 | Tokens: 132

=== Query 1: Variant of Distributed Systems (Expected matches: doc1_*) ===
  -> Match: doc1_orig        (Hamming Distance = 2)
  -> Match: doc1_minor_edit  (Hamming Distance = 2)
  -> Match: doc1_typo_edit   (Hamming Distance = 4)

=== Query 2: Minor Variant of CNN Article (Expected matches: doc2_*) ===
  -> Match: doc2_summary     (Hamming Distance = 1)
  -> Match: doc2_article     (Hamming Distance = 2)
```
