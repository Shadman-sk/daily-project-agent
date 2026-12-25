# PrefixSpan Sequential Pattern Miner

A lightweight, pure Python implementation of the **PrefixSpan** (Prefix-projected Sequential Pattern Mining) algorithm for extracting frequent ordered subsequences and computing transition rules from sequential data.

## What It Does

Unlike traditional market-basket algorithms (e.g. Apriori) which operate on unordered itemsets, PrefixSpan discovers patterns where the order of actions matters (e.g., clickstreams, patient health trajectories, system log events, or financial transactions).

Key features:
- **Prefix-Projected Search**: Recursively grows patterns by examining suffixes after each frequent item, avoiding candidate generation.
- **Support Filtering**: Discovers frequent subsequences meeting a user-defined minimum occurrence count.
- **Sequential Transition Rules**: Derives high-confidence next-step predictions of the form `event_1 -> ... -> event_k => event_next` with exact conditional probabilities.
- **Zero External Dependencies**: Implemented using Python 3 standard library.

## How to Run

```bash
python main.py
```

## Example Output

```text
Dataset: 8 user sessions. Mining patterns with min_support >= 4 (50%):

=== Top Frequent Sequential Patterns ===
Pattern                                                 | Support  | Frequency
------------------------------------------------------------------------------
home -> search -> product_view -> add_to_cart -> checkout | 4        |  50.0%
search -> product_view -> add_to_cart -> checkout       | 5        |  62.5%
home -> product_view -> add_to_cart -> checkout        | 5        |  62.5%
search -> product_view -> add_to_cart -> purchase       | 4        |  50.0%
home -> product_view -> add_to_cart -> purchase        | 4        |  50.0%
product_view -> add_to_cart -> checkout -> purchase    | 5        |  62.5%
home -> search -> product_view -> add_to_cart          | 5        |  62.5%
home -> search -> product_view -> checkout             | 4        |  50.0%
home -> search -> add_to_cart -> checkout              | 4        |  50.0%
search -> product_view -> checkout -> purchase         | 4        |  50.0%
home -> product_view -> checkout -> purchase           | 4        |  50.0%
product_view -> add_to_cart -> checkout                | 6        |  75.0%

=== Sequential Transition Rules (min_confidence >= 70%) ===
Antecedent                                 -> Next         | Conf   | Supp
------------------------------------------------------------------------------
search -> product_view                     -> add_to_cart  |  83.3% | 5/6
product_view -> add_to_cart                -> checkout     |  85.7% | 6/7
product_view -> add_to_cart -> checkout    -> purchase     |  83.3% | 5/6
add_to_cart -> checkout                    -> purchase     |  83.3% | 5/6
home -> search                             -> product_view | 100.0% | 6/6
```
