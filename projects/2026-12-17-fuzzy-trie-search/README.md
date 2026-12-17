# Fuzzy Trie Search Engine

A lightweight, zero-dependency prefix Trie implementing dynamic-programming Levenshtein distance for approximate string matching, typo correction, and autocomplete ranking.

## Features

- **O(k * V) Pruned Traversal**: Reuses parent row DP vectors down Trie branches, avoiding full matrix recomputations.
- **Frequency-Aware Ranking**: Orders results by minimal edit distance, breaking ties using word frequency weights.
- **Configurable Distance Threshold**: Configurable `max_distance` pruning to eliminate subtrees that cannot yield valid matches.
- **Standard Library Only**: Pure Python 3.9+ with no external dependencies.

## Quick Start

Run the demo:

```bash
python main.py
```

## Example Output

```text
Indexed 16 vocabulary terms into FuzzyTrie.

Query          | Match            | Edit Dist  | Frequency 
----------------------------------------------------------
pythn          | python           | 1          | 100       
               | pytest           | 2          | 45        
..........................................................
dokcer         | docker           | 2          | 95        
..........................................................
kubernets      | kubernetes       | 1          | 85        
..........................................................
postgre        | postgresql       | 2          | 90        
..........................................................
typscript      | typescript       | 1          | 90        
..........................................................
```
