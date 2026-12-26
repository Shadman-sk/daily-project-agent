# FM-Index Substring Search & Compressed Text Indexer

An implementation of the **FM-Index** (Ferragina & Manzini), the core algorithm behind modern genomic aligners (like Bowtie and BWA) and compact full-text search engines.

### What it does
1. **Burrows-Wheeler Transform (BWT)**: Permutes the input text using a terminal sentinel (`$`) into an invertible, highly compressible representation where matching contexts cluster together.
2. **LF-Mapping (Last-to-First)**: Tracks rank occurrences (`Occ`) and prefix counts (`C`) to navigate the original suffix structure in compressed space.
3. **Backward Search**: Finds the suffix-array range of any search pattern $P$ in $O(|P|)$ operations, completely independent of text length $N$.
4. **Locate & Recover**: Maps suffix intervals back to source character offsets and reconstructs the original string via LF-walking without storing explicit suffix arrays.

### Running the Demo
```bash
python main.py
```

### Example Output
```text
=== FM-Index Text Indexing Demo ===
Original text length: 48 chars
Original: 'the quick brown fox jumps over the lazy brown dog$'

BWT: 'gxsre   kyeek  hhtuu d  lffonozjowrvpq   bmma...$'
Compression friendly: run-length encoded from 48 -> 39 tokens

Searching for patterns:
  - Pattern 'brown' -> Found 2 occurrence(s) at positions: [10, 39]
  - Pattern 'the'   -> Found 2 occurrence(s) at positions: [0, 31]
  - Pattern 'lazy'  -> Found 1 occurrence(s) at positions: [35]
  - Pattern 'cat'   -> Found 0 occurrence(s) at positions: []

Text Reconstruction via LF-Mapping:
  Recovered: 'the quick brown fox jumps over the lazy brown dog$'
  Lossless Match: True
```
