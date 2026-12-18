# Reservoir Stream Sampler

A lightweight Python implementation of streaming reservoir sampling algorithms without external dependencies.

## Features

- **Algorithm R (Uniform Reservoir)**: Selects an unbiased random sample of size $k$ from a stream of unknown or infinite length in single-pass $O(N)$ time and $O(k)$ auxiliary space.
- **Algorithm A-Res with Exponential Decay**: A weighted priority reservoir algorithm that applies exponential time decay. More recent events receive exponentially higher retention probabilities while still guaranteeing representation across the stream.
- Zero external dependencies; uses Python's standard library (`math`, `random`, `heapq`).

## How to Run

```bash
python main.py
```

## Example Output

```text
============================================================
 Reservoir Stream Sampler Demo 
============================================================

[Uniform Reservoir (Algorithm R)]
Processed: 10000 items | Capacity: 5
Retained Sample: ['item_6243', 'item_8172', 'item_6672', 'item_1985', 'item_3716']

Empirical Quartile Selection Frequencies (2000 trials, k=1):
  Q1 [Items    0-2499]:  512 ( 25.6%) | ############
  Q2 [Items 2500-4999]:  491 ( 24.5%) | ############
  Q3 [Items 5000-7499]:  503 ( 25.1%) | ############
  Q4 [Items 7500-9999]:  494 ( 24.7%) | ############

[Time-Decayed Priority Reservoir (A-Res)]
Processed: 100 events | Capacity: 8 | Decay rate: 0.08
Retained Sample (ordered by priority):
  Rank 1: log_t99
  Rank 2: log_t98
  Rank 3: log_t97
  Rank 4: log_t95
  Rank 5: log_t94
  Rank 6: log_t93
  Rank 7: log_t91
  Rank 8: log_t86

Notice: Recent events (higher t) heavily dominate the sample while
still maintaining non-zero probability for historical tail events.
```
