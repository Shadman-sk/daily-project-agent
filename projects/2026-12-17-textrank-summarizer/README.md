# TextRank Extractive Summarizer & Keyword Extractor

A lightweight, zero-dependency Python implementation of the **TextRank** algorithm (Mihalcea & Tarau, 2004) for unsupervised extractive text summarization and keyword identification.

## How It Works

1. **Sentence Summarization**:
   - Splits the document into sentences and tokenizes words.
   - Builds a fully connected sentence graph where edge weights reflect lexical overlap normalized by sentence lengths: $Sim(S_i, S_j) = \frac{|S_i \cap S_j|}{\log(|S_i|) + \log(|S_j|)}$.
   - Applies the PageRank power iteration algorithm with damping factor $\alpha = 0.85$.
   - Selects the top $N$ highest-ranked sentences and displays them in original discourse order to preserve chronological narrative flow.

2. **Keyword Extraction**:
   - Filters out stopwords and connects words appearing within a sliding co-occurrence window ($W=3$).
   - Runs PageRank on the word graph to score vocabulary importance.

## Quick Start

Runs on Python 3.9+ standard library without external dependencies.

```bash
python main.py
```

## Example Output

```text
============================================================
ORIGINAL TEXT (8 sentences, Jezero Crater mission)
============================================================
[1] NASA's Perseverance rover landed on Mars in February 2021 with an ambitious scientific mandate.
[2] The primary objective is to seek signs of ancient microbial life and collect rock core samples.
...

============================================================
TEXTRANK EXTRACTIVE SUMMARY (Top 3 Sentences in Flow Order)
============================================================
* [Sentence #2] (Score: 1.2589)
  "The primary objective is to seek signs of ancient microbial life and collect rock core samples."
* [Sentence #5] (Score: 1.1347)
  "In addition to astrobiology, Perseverance tests technologies essential for future human exploration of Mars."
* [Sentence #7] (Score: 1.2825)
  "The collected core samples are carefully sealed inside sterile titanium tubes for eventual retrieval by a return mission."

============================================================
TOP 6 EXTRACTED KEYWORDS (Co-occurrence Window = 3)
============================================================
1. samples         (PageRank: 0.1084)
2. mars            (PageRank: 0.0891)
3. perseverance    (PageRank: 0.0762)
4. ancient         (PageRank: 0.0655)
5. core            (PageRank: 0.0632)
6. exploration     (PageRank: 0.0544)
```
