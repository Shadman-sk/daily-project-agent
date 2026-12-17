from __future__ import annotations
from typing import Dict, List, Optional, Tuple


class TrieNode:
    """Node in a prefix trie storing child transitions and terminal word info."""

    def __init__(self) -> None:
        self.children: Dict[str, TrieNode] = {}
        self.word: Optional[str] = None
        self.frequency: int = 0


class FuzzyTrie:
    """Prefix Trie with bounded Levenshtein dynamic programming search."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self._size = 0

    def insert(self, word: str, frequency: int = 1) -> None:
        """Insert a word with an associated usage frequency for ranking."""
        node = self.root
        for char in word.lower():
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        if node.word is None:
            self._size += 1
        node.word = word.lower()
        node.frequency += frequency

    def search_exact(self, word: str) -> bool:
        """Check if an exact match exists in the trie."""
        node = self.root
        for char in word.lower():
            if char not in node.children:
                return False
            node = node.children[char]
        return node.word is not None

    def search_fuzzy(
        self, target: str, max_distance: int = 2, limit: int = 5
    ) -> List[Tuple[str, int, int]]:
        """
        Find candidate words within max_distance Levenshtein edits.
        Returns a list of tuples: (matched_word, edit_distance, frequency),
        sorted by distance ascending, then frequency descending.
        """
        target = target.lower()
        current_row = list(range(len(target) + 1))
        results: List[Tuple[str, int, int]] = []

        for char, child_node in self.root.children.items():
            self._search_recursive(
                child_node, char, target, current_row, max_distance, results
            )

        # Rank by lowest distance first, then highest word frequency
        results.sort(key=lambda item: (item[1], -item[2], item[0]))
        return results[:limit]

    def _search_recursive(
        self,
        node: TrieNode,
        char: str,
        target: str,
        previous_row: List[int],
        max_distance: int,
        results: List[Tuple[str, int, int]],
    ) -> None:
        columns = len(target) + 1
        current_row = [previous_row[0] + 1] * columns

        for col in range(1, columns):
            insert_cost = current_row[col - 1] + 1
            delete_cost = previous_row[col] + 1
            replace_cost = previous_row[col - 1] + (0 if target[col - 1] == char else 1)
            current_row[col] = min(insert_cost, delete_cost, replace_cost)

        # If this node represents a complete word and distance is within threshold
        if current_row[-1] <= max_distance and node.word is not None:
            results.append((node.word, current_row[-1], node.frequency))

        # Prune search branch if all values in current_row exceed max_distance
        if min(current_row) <= max_distance:
            for next_char, child_node in node.children.items():
                self._search_recursive(
                    child_node, next_char, target, current_row, max_distance, results
                )

    def __len__(self) -> int:
        return self._size


def main() -> None:
    # Sample vocabulary with popularity weights
    dictionary = [
        ("python", 100), ("pytorch", 80), ("pytest", 45), ("pydantic", 60),
        ("docker", 95), ("kubernetes", 85), ("postgresql", 90), ("redis", 70),
        ("elasticsearch", 65), ("graphql", 55), ("fastapi", 75), ("django", 80),
        ("javascript", 95), ("typescript", 90), ("terraform", 70), ("rust", 85)
    ]

    trie = FuzzyTrie()
    for word, freq in dictionary:
        trie.insert(word, freq)

    print(f"Indexed {len(trie)} vocabulary terms into FuzzyTrie.\n")

    # Test queries with common typos / misspellings
    test_queries = ["pythn", "dokcer", "kubernets", "postgre", "typscript"]

    header = f"{'Query':<14} | {'Match':<16} | {'Edit Dist':<10} | {'Frequency':<10}"
    print(header)
    print("-" * len(header))

    for query in test_queries:
        matches = trie.search_fuzzy(query, max_distance=2, limit=3)
        if matches:
            for i, (word, dist, freq) in enumerate(matches):
                query_label = query if i == 0 else ""
                print(f"{query_label:<14} | {word:<16} | {dist:<10} | {freq:<10}")
        else:
            print(f"{query:<14} | (no matches found)")
        print("." * len(header))


if __name__ == "__main__":
    main()
