# Viterbi HMM Sequence Tagger

A lightweight, dependency-free Hidden Markov Model (HMM) sequence tagger implemented in pure Python. It utilizes the dynamic programming Viterbi algorithm operating in log-probability space with add-k (Laplace) smoothing to handle unknown tokens and resolve lexical ambiguities.

## Features

- **Pure Standard Library**: No NumPy, NLTK, or external packages required.
- **Log-space Trellis**: Prevents numerical underflow when decoding long sentences.
- **Laplace Smoothing**: Gracefully handles unseen transitions and out-of-vocabulary words.
- **Disambiguation**: Demonstrates POS ambiguity resolution (e.g. "flies" as noun vs. verb, "book" as noun vs. verb).

## How It Works

1. **Transition Probabilities**: `P(Tag_t | Tag_{t-1})` computed with Laplace smoothing.
2. **Emission Probabilities**: `P(Word_t | Tag_t)` with an unknown word fallback.
3. **Viterbi Trellis**: Dynamic programming finds $\arg\max_T P(W, T)$ in $O(T \cdot |S|^2)$ time, followed by path back-tracking.

## Running the Project

```bash
python main.py
```

## Example Output

```text
============================================================
       Viterbi HMM Part-of-Speech Tagger Demo
============================================================

Input : Time flies like an arrow
Tagged: Time/NOUN flies/VERB like/ADP an/DET arrow/NOUN

Input : Fruit flies like a banana
Tagged: Fruit/NOUN flies/NOUN like/VERB a/DET banana/NOUN

Input : They book a fast car
Tagged: They/PRON book/VERB a/DET fast/ADJ car/NOUN

Input : She will run fast
Tagged: She/PRON will/VERB run/VERB fast/ADV
============================================================
```
