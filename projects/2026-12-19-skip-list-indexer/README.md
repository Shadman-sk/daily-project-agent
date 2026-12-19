# Skip List Ordered Indexer

A lightweight, self-contained Python implementation of an in-memory **Skip List**, a probabilistic alternative to self-balancing binary search trees (such as AVL or Red-Black trees). Skip lists are widely used in databases (e.g., Redis sorted sets, LevelDB/RocksDB memtables) due to their simplicity and natural support for ordered range queries.

## Features

- **O(log n) Expected Operations**: Efficient search, insert, and delete using geometric coin flipping (`p = 0.5`).
- **Ordered Range Scans**: Fast sequential scans (`range_scan(start, end)`) utilizing level-0 pointers.
- **ASCII Structure Visualizer**: Inspect the generated skip levels and cross-level shortcuts.
- **Zero Dependencies**: Implemented entirely with Python's standard library.

## How to Run

```bash
python main.py
```

## Example Output

```text
=== Skip List Ordered Indexer Demo ===

Inserting 8 key-value records...

--- Skip List Multi-Level Structure ---
[L4] HEAD -> (40) -> NIL
[L3] HEAD -> (15) -> (20) -> (40) -> NIL
[L2] HEAD -> (15) -> (20) -> (25) -> (40) -> (50) -> NIL
[L1] HEAD -> (10) -> (15) -> (20) -> (25) -> (30) -> (40) -> (50) -> (55) -> NIL

--- Point Lookups ---
  Search key 30: FOUND (value: txn_epsilon)
  Search key 42: NOT FOUND
  Search key 10: FOUND (value: txn_alpha)

--- Range Scan [15, 40] ---
  Key 15 => txn_gamma
  Key 20 => txn_eta
  Key 25 => txn_beta
  Key 30 => txn_epsilon
  Key 40 => txn_delta

--- Deletions ---
  Delete key 30: Success
  Delete key 99: Key not found

--- Structure After Deleting Key 30 ---
[L4] HEAD -> (40) -> NIL
[L3] HEAD -> (15) -> (20) -> (40) -> NIL
[L2] HEAD -> (15) -> (20) -> (25) -> (40) -> (50) -> NIL
[L1] HEAD -> (10) -> (15) -> (20) -> (25) -> (40) -> (50) -> (55) -> NIL

--- Range Scan [15, 40] After Deletion ---
  Remaining matches: [(15, 'txn_gamma'), (20, 'txn_eta'), (25, 'txn_beta'), (40, 'txn_delta')]
```
