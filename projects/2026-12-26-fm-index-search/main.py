from collections import Counter


class FMIndex:
    """FM-Index with Burrows-Wheeler Transform and backward search."""

    def __init__(self, text: str, sentinel: str = "$"):
        if sentinel in text:
            raise ValueError(f"Text contains sentinel char '{sentinel}'.")
        self.sentinel = sentinel
        self.text = text + sentinel
        self.n = len(self.text)
        self.suffix_array = self._build_suffix_array()
        self.bwt = "".join(self.text[sa - 1] for sa in self.suffix_array)
        self.c_table, self.occ_table = self._build_rank_tables()

    def _build_suffix_array(self) -> list[int]:
        """Build suffix array by lexicographically sorting all suffix offsets."""
        return sorted(range(self.n), key=lambda i: self.text[i:])

    def _build_rank_tables(self) -> tuple[dict[str, int], list[dict[str, int]]]:
        """C-table: count of chars lexicographically smaller than c.
        Occ-table: occurrences of each char in bwt[0:i]."""
        alphabet = sorted(set(self.bwt))
        counts = Counter(self.bwt)

        # C[c] = total characters strictly smaller than c
        c_table = {}
        total = 0
        for ch in alphabet:
            c_table[ch] = total
            total += counts[ch]

        # Occ table: tally occurrences up to each position i
        curr = Counter()
        occ_table = [curr.copy()]
        for ch in self.bwt:
            curr[ch] += 1
            occ_table.append(curr.copy())

        return c_table, occ_table

    def count(self, pattern: str) -> tuple[int, int]:
        """Perform backward search. Returns [low, high) range in Suffix Array."""
        if not pattern:
            return 0, 0
        low = 0
        high = self.n

        for ch in reversed(pattern):
            if ch not in self.c_table:
                return 0, 0
            low = self.c_table[ch] + self.occ_table[low].get(ch, 0)
            high = self.c_table[ch] + self.occ_table[high].get(ch, 0)
            if low >= high:
                return 0, 0
        return low, high

    def locate(self, pattern: str) -> list[int]:
        """Return sorted list of starting offsets where pattern occurs in text."""
        low, high = self.count(pattern)
        return sorted(self.suffix_array[i] for i in range(low, high))

    def reconstruct_text(self) -> str:
        """Invert BWT using LF-mapping walk from sentinel backwards."""
        # Find the row containing the sentinel character
        row = self.bwt.index(self.sentinel)
        recovered = [self.sentinel]

        for _ in range(self.n - 1):
            char_in_f = self._first_column_char(row)
            recovered.append(char_in_f)
            # LF-step: row in first column corresponds to C[c] + Occ(c, row)
            ch = self.bwt[row]
            row = self.c_table[ch] + self.occ_table[row].get(ch, 0)

        return "".join(reversed(recovered))

    def _first_column_char(self, row: int) -> str:
        """Identify which character occupies row index in the sorted first column."""
        for ch, start_idx in sorted(self.c_table.items(), key=lambda x: x[1], reverse=True):
            if row >= start_idx:
                return ch
        return self.sentinel


def main():
    text = "the quick brown fox jumps over the lazy brown dog"
    print("=== FM-Index Text Indexing Demo ===")
    print(f"Original text length: {len(text)} chars")
    print(f"Original: '{text}$'\n")

    index = FMIndex(text)
    print(f"BWT: '{index.bwt[:30]}...'")
    
    # Run backward search tests
    test_patterns = ["brown", "the", "lazy", "fox", "cat", "o"]
    print("\nSearching for patterns:")
    for pat in test_patterns:
        matches = index.locate(pat)
        print(f"  - Pattern '{pat:<5}' -> Found {len(matches)} occurrence(s) at positions: {matches}")
        for pos in matches:
            # Verify match correctness in original string
            snippet = index.text[pos : pos + len(pat)]
            assert snippet == pat, f"Mismatch at {pos}: expected {pat}, got {snippet}"

    # Inversion / Reconstruction check
    recovered = index.reconstruct_text()
    print("\nText Reconstruction via LF-Mapping:")
    print(f"  Recovered: '{recovered}'")
    print(f"  Lossless Match: {recovered == index.text}")


if __name__ == "__main__":
    main()
