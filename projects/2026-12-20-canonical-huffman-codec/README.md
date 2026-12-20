# Canonical Huffman Compression & Entropy Codec

A lightweight, self-contained Python implementation of **Canonical Huffman Coding** with standalone bitstream serialization and Shannon entropy diagnostics.

## What It Does

Standard Huffman coding requires storing the entire binary tree structure to reconstruct prefix codes. **Canonical Huffman Coding** (used in real-world standards like DEFLATE, gzip, and PNG) resolves this by enforcing two invariant rules:
1. Shorter codes have numerically lower values than longer codes.
2. Codes of the same length are assigned in increasing numerical order matching symbol values.

Because of these rules, only the **bit length** of each symbol needs to be stored in the file header, drastically reducing metadata overhead while enabling linear-time bitwise decoding.

## Features

- **Zero External Dependencies**: Implemented strictly with Python's standard library (`heapq`, `math`, `collections.Counter`).
- **Self-Describing Bitstream**: Emits a compact header recording alphabet lengths and sub-byte padding, allowing decoding without any sideband channel.
- **Theoretical Entropy Analysis**: Computes Shannon Entropy $H(X)$ and expected codeword length $L(X)$ to measure coding efficiency against optimal theoretical bounds.
- **Exact Lossless Integrity**: Validates bit-for-bit round-trip equality.

## How to Run

```bash
python main.py
```

## Example Output

```
=== Canonical Huffman Compression Demo ===
Original size:   324 bytes
Compressed size: 247 bytes (incl. self-describing header)
Compression:     23.77% space reduction
Shannon Entropy: 4.316 bits/symbol
Avg Code Length: 4.364 bits/symbol (efficiency: 98.9%)
Integrity check: PASS (round-trip matched 324 bytes)

--- Top 8 Most Frequent Symbols in Canonical Codebook ---
Symbol     ASCII    Bits   Canonical Code  
           32       3      000             
e          101      3      001             
t          116      4      0100            
o          111      4      0101            
i          105      4      0110            
n          110      4      0111            
s          115      4      1000            
r          114      4      1001            
```
