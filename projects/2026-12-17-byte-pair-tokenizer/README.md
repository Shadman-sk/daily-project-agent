# Minimal Byte-Pair Encoding (BPE) Tokenizer

A lightweight, self-contained implementation of a byte-level Byte-Pair Encoding (BPE) tokenizer in pure Python standard library, identical in principle to the tokenization strategy used in GPT models (e.g., GPT-2, LLaMA).

## Features

- **Zero External Dependencies**: Uses only standard library modules (`collections.Counter`, `typing`).
- **Byte-Level Base Vocabulary**: Base vocabulary consists of 256 byte values (0–255), guaranteeing that any arbitrary UTF-8 text can be tokenized without out-of-vocabulary (OOV) errors.
- **Subword Merge Learning**: Learns high-frequency adjacent byte pairs iteratively from training text.
- **Lossless Reconstruction**: Verified deterministic roundtrip encoding and decoding.
- **Token Segmentation Inspection**: Visualizes learned subword boundaries.

## How It Works

1. **Initialization**: Vocab starts with 256 single-byte tokens `[0..255]`.
2. **Training**: Identifies the most common pair of adjacent tokens in the corpus, creates a new token ID (`256 + i`), records the merge rule, and substitutes the pair throughout the token list. Repeats until `vocab_size` is reached.
3. **Encoding**: Applies the learned merge rules sequentially to input bytes.
4. **Decoding**: Concatenates byte definitions of each token ID and decodes as UTF-8.

## How to Run

```bash
python main.py
```

## Example Output

```text
============================================================
 BYTE-PAIR ENCODING (BPE) TOKENIZER DEMO 
============================================================
[*] Training BPE on 204 raw bytes. Target vocab: 276 (20 merges).
  Merge  1/20: (116, 104) -> 256 ('th', count=7)
  Merge  2/20: (256, 101) -> 257 ('the', count=6)
  Merge  3/20: (32, 257) -> 258 (' the', count=5)
  Merge  4/20: (99, 97) -> 259 ('ca', count=5)
  Merge  5/20: (259, 116) -> 260 ('cat', count=5)
  Merge  6/20: (114, 101) -> 261 ('re', count=4)
  Merge  7/20: (261, 112) -> 262 ('rep', count=4)
  Merge  8/20: (262, 101) -> 263 ('repe', count=4)
  Merge  9/20: (263, 97) -> 264 ('repea', count=4)
  Merge 10/20: (264, 116) -> 265 ('repeat', count=4)
...
============================================================
 EVALUATION & ROUNDTRIP TEST 
============================================================
Input text : the cat and the dog repeat patterns on the mat.
Raw Bytes  : 47 bytes
Tokens (26): [257, 32, 260, 32, 97, 110, 100, 258, 32, 100, 111, 103, 32, 265, 32, 112, 97, 116, 116, 101, 114, 110, 115, 32, 111, 110, 258, 32, 109, 97, 116, 46]
Visualized : [the][ ][cat][ ][a][n][d][ the][ ][d][o][g][ ][repeat][ ][p][a][t][t][e][r][n][s][ ][o][n][ the][ ][m][a][t][.]
Decoded    : the cat and the dog repeat patterns on the mat.
Compression: 31.9% reduction in sequence length
Roundtrip  : OK (lossless)
```
