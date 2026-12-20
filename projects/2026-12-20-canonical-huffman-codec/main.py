import heapq
import math
from collections import Counter
from typing import Dict, Tuple


class CanonicalHuffman:
    """Lossless entropy coder using Canonical Huffman prefix codes."""

    def __init__(self):
        self.symbol_lengths: Dict[int, int] = {}
        self.sym_to_code: Dict[int, Tuple[int, int]] = {}  # byte -> (code_int, bit_length)
        self.code_to_sym: Dict[Tuple[int, int], int] = {}  # (bit_length, code_int) -> byte

    def fit(self, data: bytes) -> "CanonicalHuffman":
        """Derive optimal canonical code lengths and bit patterns from symbol frequencies."""
        if not data:
            return self
        counts = Counter(data)
        if len(counts) == 1:
            sym = next(iter(counts))
            self.symbol_lengths = {sym: 1}
            self.sym_to_code = {sym: (0, 1)}
            self.code_to_sym = {(1, 0): sym}
            return self

        # Build binary tree via min-heap: (frequency, tiebreaker_id, node)
        heap = []
        uid = 0
        for sym, freq in counts.items():
            heapq.heappush(heap, (freq, uid, sym))
            uid += 1

        while len(heap) > 1:
            w1, _, n1 = heapq.heappop(heap)
            w2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (w1 + w2, uid, (n1, n2)))
            uid += 1

        # Determine codeword bit-lengths by traversing tree
        lengths = {}

        def _traverse(node, depth):
            if isinstance(node, int):
                lengths[node] = depth
            else:
                _traverse(node[0], depth + 1)
                _traverse(node[1], depth + 1)

        _traverse(heap[0][2], 0)
        self.symbol_lengths = lengths

        # Construct Canonical Huffman codes: sort primarily by length, then by byte value
        sorted_syms = sorted(lengths.items(), key=lambda item: (item[1], item[0]))
        code = 0
        prev_len = sorted_syms[0][1]
        self.sym_to_code = {}
        self.code_to_sym = {}

        for sym, length in sorted_syms:
            code <<= length - prev_len
            self.sym_to_code[sym] = (code, length)
            self.code_to_sym[(length, code)] = sym
            code += 1
            prev_len = length

        return self

    def encode(self, data: bytes) -> bytes:
        """Encode raw bytes into a self-describing canonical bitstream payload."""
        if not data:
            return b""
        body = bytearray()
        current_byte = 0
        bits_in_byte = 0

        for b in data:
            code, length = self.sym_to_code[b]
            for i in range(length - 1, -1, -1):
                bit = (code >> i) & 1
                current_byte = (current_byte << 1) | bit
                bits_in_byte += 1
                if bits_in_byte == 8:
                    body.append(current_byte)
                    current_byte = 0
                    bits_in_byte = 0

        pad_bits = 0
        if bits_in_byte > 0:
            pad_bits = 8 - bits_in_byte
            current_byte <<= pad_bits
            body.append(current_byte)

        # Header: [num_syms - 1, (sym, len)*, pad_bits]
        header = bytearray()
        header.append(len(self.symbol_lengths) - 1)
        for sym, length in sorted(self.symbol_lengths.items()):
            header.append(sym)
            header.append(length)
        header.append(pad_bits)
        return bytes(header + body)

    @classmethod
    def decode(cls, payload: bytes) -> bytes:
        """Reconstruct canonical table from header and decode bitstream back to raw bytes."""
        if not payload:
            return b""
        num_syms = payload[0] + 1
        offset = 1
        lengths = {}
        for _ in range(num_syms):
            sym = payload[offset]
            length = payload[offset + 1]
            lengths[sym] = length
            offset += 2
        pad_bits = payload[offset]
        offset += 1

        sorted_syms = sorted(lengths.items(), key=lambda item: (item[1], item[0]))
        code = 0
        prev_len = sorted_syms[0][1]
        code_to_sym = {}
        for sym, length in sorted_syms:
            code <<= length - prev_len
            code_to_sym[(length, code)] = sym
            code += 1
            prev_len = length

        data_bytes = payload[offset:]
        total_bits = len(data_bytes) * 8 - pad_bits
        out = bytearray()
        cur_code, cur_len, bit_idx = 0, 0, 0

        for byte_val in data_bytes:
            for bit_pos in range(7, -1, -1):
                if bit_idx >= total_bits:
                    break
                bit = (byte_val >> bit_pos) & 1
                cur_code = (cur_code << 1) | bit
                cur_len += 1
                bit_idx += 1
                if (cur_len, cur_code) in code_to_sym:
                    out.append(code_to_sym[(cur_len, cur_code)])
                    cur_code, cur_len = 0, 0

        return bytes(out)


def analyze_entropy(data: bytes, codec: CanonicalHuffman) -> Tuple[float, float]:
    """Compute Shannon entropy (H) and expected code length (L) in bits/symbol."""
    counts = Counter(data)
    total = len(data)
    h = -sum((cnt / total) * math.log2(cnt / total) for cnt in counts.values())
    l = sum((cnt / total) * codec.sym_to_code[sym][1] for sym, cnt in counts.items())
    return h, l


def main():
    sample_text = (
        b"Canonical Huffman coding guarantees identical prefix codes without storing "
        b"arbitrary tree topologies. In DEFLATE (gzip, PNG), only symbol code lengths "
        b"are transmitted. Shorter bit codes represent frequently occurring symbols, "
        b"approaching theoretical Shannon entropy limits for memory-efficient storage."
    )

    print("=== Canonical Huffman Compression Demo ===")
    print(f"Original size:   {len(sample_text)} bytes")

    codec = CanonicalHuffman().fit(sample_text)
    compressed = codec.encode(sample_text)
    decompressed = CanonicalHuffman.decode(compressed)

    assert decompressed == sample_text, "Decompression mismatch!"

    entropy, avg_len = analyze_entropy(sample_text, codec)
    ratio = (1.0 - (len(compressed) / len(sample_text))) * 100.0

    print(f"Compressed size: {len(compressed)} bytes (incl. self-describing header)")
    print(f"Compression:     {ratio:.2f}% space reduction")
    print(f"Shannon Entropy: {entropy:.3f} bits/symbol")
    print(f"Avg Code Length: {avg_len:.3f} bits/symbol (efficiency: {(entropy / avg_len) * 100:.1f}%)")
    print(f"Integrity check: PASS (round-trip matched {len(decompressed)} bytes)\n")

    print("--- Top 8 Most Frequent Symbols in Canonical Codebook ---")
    print(f"{'Symbol':<10} {'ASCII':<8} {'Bits':<6} {'Canonical Code':<16}")
    top_syms = sorted(Counter(sample_text).items(), key=lambda x: -x[1])[:8]
    for sym, count in top_syms:
        code_int, bit_len = codec.sym_to_code[sym]
        char_rep = repr(chr(sym))[1:-1] if 32 <= sym <= 126 else f"0x{sym:02x}"
        bin_code = format(code_int, f"0{bit_len}b")
        print(f"{char_rep:<10} {sym:<8} {bit_len:<6} {bin_code:<16}")


if __name__ == "__main__":
    main()
