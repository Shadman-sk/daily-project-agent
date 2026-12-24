# Autoregressive Beam Search Decoder

A standalone, pure Python implementation of **Beam Search Decoding** for sequence and language models. It includes production-grade search controls: **Google-NMT length normalization** and **n-gram repetition blocking**.

## What It Does

Autoregressive sequence models (e.g., Transformers, seq2seq, speech-to-text) predict text one token at a time. Decoding approaches differ in optimality and robustness:
1. **Greedy Decoding (`beam_width=1`)**: Readily falls into local maxima or degenerative repeating loops.
2. **Beam Search (`beam_width=K`)**: Keeps the top-$K$ partial hypotheses at each time step, discovering sequences that start with lower immediate probability but yield significantly higher cumulative likelihood.
3. **Length Normalization**: Offsets beam search's inherent bias toward shorter sequences by applying polynomial length penalties: $\text{Score} = \frac{\log P}{(\frac{5 + L}{6})^\alpha}$.
4. **N-gram Blocking**: Prevents phrase loops by forbidding hypotheses from generating repetitive n-grams.

## How to Run

Requires Python 3.8+ and no third-party libraries.

```bash
python main.py
```

## Example Output

```text
======================================================================
 AUTOREGRESSIVE BEAM SEARCH DECODER DEMO
======================================================================
Prompt: the

--- Mode: Greedy Search (width=1) ---
  [Rank 1] Score: -3.818 | LogP:  -5.18 | P: 0.0056 | the fast and then and then and then and

--- Mode: Beam Search (width=3, no constraints) ---
  [Rank 1] Score: -0.669 | LogP:  -0.70 | P: 0.4950 | the quick brown fox jumps <eos>
  [Rank 2] Score: -2.310 | LogP:  -2.09 | P: 0.1235 | the fast car <eos>
  [Rank 3] Score: -3.818 | LogP:  -5.18 | P: 0.0056 | the fast and then and then and then and

--- Mode: Beam Search (width=3, 2-gram blocking) ---
  [Rank 1] Score: -0.669 | LogP:  -0.70 | P: 0.4950 | the quick brown fox jumps <eos>
  [Rank 2] Score: -2.310 | LogP:  -2.09 | P: 0.1235 | the fast car <eos>
  [Rank 3] Score: -3.428 | LogP:  -3.89 | P: 0.0205 | the fast and then <eos>

Summary Observation:
 - Greedy search chose 'fast' (p=0.65) and fell into an infinite 'and then and then' loop.
 - Standard beam search explored 'quick' (p=0.35) and discovered the globally superior sequence.
 - N-gram blocking severed cyclic transitions and enforced forward termination.
```
