# Cuckoo Filter Approximate Set Membership

A zero-dependency, self-contained Python implementation of a **Cuckoo Filter** for fast, space-efficient membership queries with support for dynamic deletion.

## What is a Cuckoo Filter?

Like Bloom filters, Cuckoo filters test whether an element is part of a set with zero false negatives and a bounded false positive rate. However, Cuckoo filters offer distinct advantages:

1. **Dynamic Deletion**: Entries can be deleted without rebuilding the filter (unlike standard Bloom filters).
2. **High Space Efficiency**: Achieves higher load factors (typically > 95% of theoretical capacity) under multi-slot bucket arrangements.
3. **Cache Locality**: Lookups inspect at most two candidate buckets, improving hardware cache performance over multi-hash Bloom filters.

## How it Works

- Each entry computes a compact $f$-bit fingerprint.
- Two candidate bucket indices are calculated via partial-key cuckoo hashing:
  - $i_1 = \text{hash}(x) \pmod m$
  - $i_2 = (i_1 \oplus \text{hash}(\text{fingerprint})) \pmod m$
- Because $i_1 = (i_2 \oplus \text{hash}(\text{fingerprint})) \pmod m$, items can be relocated across their two positions during collisions without ever re-hashing original keys.

## How to Run

```bash
python main.py
```

Requires Python 3.8+ and no third-party libraries.

## Example Output

```text
=== Cuckoo Filter Demonstration ===

Config: 256 buckets x 4 slots = 1024 capacity
Fingerprint size: 8 bits (theoretical max false positive rate ~ 3.12%)

Inserted 600/600 IPs. Current load factor: 58.59%
True Positive Rate: 100.0% (600/600)
Empirical False Positive Rate: 2.19% (219/10000 clean IPs flagged)

Deleted 50 entries from blocklist. New load factor: 53.71%
Lookups on deleted IPs: 0/50 flagged (expected 0 or FPR residual)
Lookups on remaining IPs: 550/550 retained (100.0%)

Raw filter fingerprint storage: ~1024 bytes
Python set storage for same entries: ~32984 bytes (approx 32.2x larger)
```
