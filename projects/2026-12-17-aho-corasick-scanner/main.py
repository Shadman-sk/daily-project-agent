from collections import deque
from typing import Any, Dict, Generator, List, NamedTuple, Optional


class Match(NamedTuple):
    start: int
    end: int
    keyword: str
    tag: Any


class _TrieNode:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self) -> None:
        self.children: Dict[str, "_TrieNode"] = {}
        self.fail: Optional["_TrieNode"] = None
        self.outputs: List[tuple[str, Any]] = []


class AhoCorasick:
    """Multi-pattern string search automaton using the Aho-Corasick algorithm."""

    def __init__(self) -> None:
        self.root = _TrieNode()
        self._built = False

    def add_keyword(self, keyword: str, tag: Any = None) -> None:
        """Insert a keyword and optional associated tag into the trie."""
        if self._built:
            raise RuntimeError("Cannot add keywords after automaton is built.")
        if not keyword:
            return
        node = self.root
        for char in keyword:
            node = node.children.setdefault(char, _TrieNode())
        node.outputs.append((keyword, tag))

    def build(self) -> None:
        """Construct failure transitions via BFS across trie levels."""
        queue: deque[_TrieNode] = deque()

        # First level transitions fail back to root
        for child in self.root.children.values():
            child.fail = self.root
            queue.append(child)

        while queue:
            curr = queue.popleft()
            for char, next_node in curr.children.items():
                fail_target = curr.fail
                while fail_target and char not in fail_target.children:
                    fail_target = fail_target.fail
                next_node.fail = fail_target.children[char] if fail_target else self.root
                # Merge match outputs from the failure link
                next_node.outputs.extend(next_node.fail.outputs)
                queue.append(next_node)

        self._built = True

    def search(self, text: str) -> Generator[Match, None, None]:
        """Find all matching occurrences in input text in linear O(N) time."""
        if not self._built:
            self.build()

        curr = self.root
        for idx, char in enumerate(text):
            while curr and char not in curr.children:
                curr = curr.fail
            curr = curr.children[char] if curr else self.root

            for word, tag in curr.outputs:
                start_idx = idx - len(word) + 1
                yield Match(start=start_idx, end=idx + 1, keyword=word, tag=tag)

    def mask(self, text: str, placeholder: str = "[REDACTED]") -> str:
        """Replace all non-overlapping matches with a replacement string."""
        matches = sorted(self.search(text), key=lambda m: (m.start, -m.end))
        if not matches:
            return text

        chunks: List[str] = []
        cursor = 0
        for m in matches:
            if m.start < cursor:
                continue  # Skip overlapping matches
            chunks.append(text[cursor : m.start])
            label = f"[{m.tag}]" if m.tag else placeholder
            chunks.append(label)
            cursor = m.end
        chunks.append(text[cursor:])
        return "".join(chunks)


def main() -> None:
    scanner = AhoCorasick()

    # Register dictionary patterns with semantic tags (e.g., PII & security keywords)
    rules = [
        ("password", "SECRET"),
        ("api_key", "SECRET"),
        ("ssn", "PII"),
        ("credit card", "FINANCIAL"),
        ("john.doe@example.com", "EMAIL"),
        ("admin", "ROLE"),
        ("root", "ROLE"),
        ("he", "PRONOUN"),
        ("she", "PRONOUN"),
        ("her", "PRONOUN"),
        ("hers", "PRONOUN"),
    ]

    for term, tag in rules:
        scanner.add_keyword(term, tag)
    scanner.build()

    sample_text = (
        "The admin notified root that her credit card and api_key "
        "were exposed alongside user john.doe@example.com in the logs."
    )

    print("=== Aho-Corasick Multi-Pattern Scanner ===\n")
    print(f"Target Text:\n\"{sample_text}\"\n")
    print(f"Loaded {len(rules)} keyword rules into automaton.\n")

    print("Exact matches detected (O(N) single-pass):")
    print(f"{'Keyword':<22} | {'Tag':<10} | {'Span':<10}")
    print("-" * 48)

    match_count = 0
    for m in scanner.search(sample_text):
        match_count += 1
        span_str = f"{m.start}..{m.end}"
        print(f"{m.keyword:<22} | {m.tag:<10} | {span_str:<10}")

    print(f"\nTotal match occurrences: {match_count}")

    # Mask sensitive entities
    masked_text = scanner.mask(sample_text)
    print("\nSanitized Text Output:")
    print(f"\"{masked_text}\"")


if __name__ == "__main__":
    main()
