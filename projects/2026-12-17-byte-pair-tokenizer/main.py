"""
Minimal Byte-Pair Encoding (BPE) Tokenizer from scratch.
Implements byte-level BPE training, text encoding, and lossless decoding.
"""

from collections import Counter
from typing import Dict, List, Tuple


class BytePairTokenizer:
    def __init__(self):
        # Maps (token_id1, token_id2) -> new_token_id
        self.merges: Dict[Tuple[int, int], int] = {}
        # Maps token_id -> raw bytes
        self.vocab: Dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = True) -> None:
        """Train BPE merges on input text until vocab_size is reached."""
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (base UTF-8 byte vocab).")

        num_merges = vocab_size - 256
        tokens = list(text.encode("utf-8"))

        if verbose:
            print(f"[*] Training BPE on {len(tokens)} raw bytes. Target vocab: {vocab_size} ({num_merges} merges).")

        for i in range(num_merges):
            if len(tokens) < 2:
                break

            # Count adjacent token pairs
            pair_counts = Counter(zip(tokens[:-1], tokens[1:]))
            if not pair_counts:
                break

            best_pair, count = pair_counts.most_common(1)[0]
            if count < 2:
                # No pairs appear at least twice; stop early
                if verbose:
                    print(f"[*] Early stop at merge {i}: no frequent pairs remaining.")
                break

            new_token_id = 256 + i
            self.merges[best_pair] = new_token_id
            self.vocab[new_token_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Substitute the merged pair across current tokens
            new_tokens: List[int] = []
            idx = 0
            while idx < len(tokens):
                if idx < len(tokens) - 1 and (tokens[idx], tokens[idx + 1]) == best_pair:
                    new_tokens.append(new_token_id)
                    idx += 2
                else:
                    new_tokens.append(tokens[idx])
                    idx += 1
            tokens = new_tokens

            if verbose:
                token_repr = self.vocab[new_token_id].decode("utf-8", errors="replace")
                print(f"  Merge {i + 1:2d}/{num_merges}: {best_pair} -> {new_token_id} ({token_repr!r}, count={count})")

    def encode(self, text: str) -> List[int]:
        """Encode arbitrary text into token IDs using learned merge rules."""
        tokens = list(text.encode("utf-8"))
        for pair, new_id in self.merges.items():
            if len(tokens) < 2:
                break
            new_tokens: List[int] = []
            idx = 0
            while idx < len(tokens):
                if idx < len(tokens) - 1 and (tokens[idx], tokens[idx + 1]) == pair:
                    new_tokens.append(new_id)
                    idx += 2
                else:
                    new_tokens.append(tokens[idx])
                    idx += 1
            tokens = new_tokens
        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Decode a sequence of token IDs back into a UTF-8 string."""
        raw_bytes = b"".join(self.vocab[t_id] for t_id in token_ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def inspect_tokens(self, token_ids: List[int]) -> str:
        """Visual representation of tokens enclosed in brackets."""
        parts = [f"[{self.vocab[t].decode('utf-8', errors='replace')}]" for t in token_ids]
        return "".join(parts)


def main():
    corpus = (
        "the cat sat on the mat. the cat saw another cat on the big mat. "
        "a cat and a dog sat together. the dog barked at the cat. "
        "patterns in language repeat constantly; repeat, repeat, repeat!"
    )

    print("=" * 60)
    print(" BYTE-PAIR ENCODING (BPE) TOKENIZER DEMO ")
    print("=" * 60)

    tokenizer = BytePairTokenizer()
    tokenizer.train(corpus, vocab_size=276, verbose=True)

    test_text = "the cat and the dog repeat patterns on the mat."
    raw_bytes_len = len(test_text.encode("utf-8"))
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    assert decoded == test_text, "Roundtrip verification failed!"

    print("\n" + "=" * 60)
    print(" EVALUATION & ROUNDTRIP TEST ")
    print("=" * 60)
    print(f"Input text : {test_text}")
    print(f"Raw Bytes  : {raw_bytes_len} bytes")
    print(f"Tokens ({len(encoded)}): {encoded}")
    print(f"Visualized : {tokenizer.inspect_tokens(encoded)}")
    print(f"Decoded    : {decoded}")
    compression = (1.0 - (len(encoded) / raw_bytes_len)) * 100
    print(f"Compression: {compression:.1f}% reduction in sequence length")
    print("Roundtrip  : OK (lossless)")


if __name__ == "__main__":
    main()
