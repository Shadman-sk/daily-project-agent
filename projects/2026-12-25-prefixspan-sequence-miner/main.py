from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class SequentialRule:
    antecedent: tuple[Any, ...]
    consequent: Any
    antecedent_support: int
    rule_support: int
    confidence: float


class PrefixSpanMiner:
    """Discovers frequent sequential patterns and sequential prediction rules
    using the PrefixSpan (Prefix-projected Sequential Pattern Mining) algorithm.
    """

    def __init__(self, min_support: int = 2, max_pattern_length: int | None = None):
        if min_support < 1:
            raise ValueError("min_support must be at least 1")
        self.min_support = min_support
        self.max_pattern_length = max_pattern_length

    def _prefix_span(
        self,
        projected_database: list[Sequence[Any]],
        current_prefix: tuple[Any, ...],
    ) -> list[tuple[tuple[Any, ...], int]]:
        """Recursively projects the database and grows sequential patterns."""
        if self.max_pattern_length and len(current_prefix) >= self.max_pattern_length:
            return []

        # Count distinct occurrences of each item across projected sequences
        item_counts: dict[Any, int] = defaultdict(int)
        for seq in projected_database:
            seen_in_seq = set()
            for item in seq:
                if item not in seen_in_seq:
                    seen_in_seq.add(item)
                    item_counts[item] += 1

        patterns: list[tuple[tuple[Any, ...], int]] = []

        for item, count in item_counts.items():
            if count >= self.min_support:
                new_prefix = current_prefix + (item,)
                patterns.append((new_prefix, count))

                # Construct projected database: suffixes after first occurrence of item
                next_projected: list[Sequence[Any]] = []
                for seq in projected_database:
                    try:
                        idx = seq.index(item)
                        suffix = seq[idx + 1 :]
                        if suffix:
                            next_projected.append(suffix)
                    except ValueError:
                        continue

                if next_projected:
                    patterns.extend(self._prefix_span(next_projected, new_prefix))

        return patterns

    def fit(self, sequences: list[Sequence[Any]]) -> dict[tuple[Any, ...], int]:
        """Extract all frequent sequential patterns from the input database."""
        raw_patterns = self._prefix_span(sequences, current_prefix=())
        return dict(raw_patterns)

    def generate_rules(
        self,
        patterns: dict[tuple[Any, ...], int],
        min_confidence: float = 0.5,
    ) -> list[SequentialRule]:
        """Generate sequential rules A -> b (where pattern is A followed by b)
        with confidence = support(A + (b,)) / support(A).
        """
        rules: list[SequentialRule] = []
        for pattern, pattern_sup in patterns.items():
            if len(pattern) >= 2:
                antecedent = pattern[:-1]
                consequent = pattern[-1]
                ant_sup = patterns.get(antecedent, 0)
                if ant_sup > 0:
                    conf = pattern_sup / ant_sup
                    if conf >= min_confidence:
                        rules.append(
                            SequentialRule(
                                antecedent=antecedent,
                                consequent=consequent,
                                antecedent_support=ant_sup,
                                rule_support=pattern_sup,
                                confidence=conf,
                            )
                        )

        rules.sort(key=lambda r: (r.confidence, r.rule_support), reverse=True)
        return rules


def main() -> None:
    # Simulated user web journeys across e-commerce sessions
    user_journeys = [
        ["home", "search", "product_view", "add_to_cart", "checkout", "purchase"],
        ["home", "search", "product_view", "add_to_cart", "product_view", "add_to_cart", "checkout", "purchase"],
        ["home", "product_view", "add_to_cart", "checkout", "purchase"],
        ["home", "search", "product_view", "search", "product_view"],
        ["home", "search", "product_view", "add_to_cart", "checkout"],
        ["home", "search", "category_view", "product_view", "add_to_cart", "purchase"],
        ["category_view", "product_view", "add_to_cart", "checkout", "purchase"],
        ["home", "search", "product_view", "add_to_cart", "checkout", "purchase"],
    ]

    min_support_count = 4
    n_users = len(user_journeys)
    print(f"Dataset: {n_users} user sessions. Mining patterns with min_support >= {min_support_count} ({min_support_count/n_users:.0%}):\n")

    miner = PrefixSpanMiner(min_support=min_support_count, max_pattern_length=5)
    patterns = miner.fit(user_journeys)

    # Display frequent patterns sorted by length and support
    sorted_patterns = sorted(patterns.items(), key=lambda kv: (len(kv[0]), kv[1]), reverse=True)

    print("=== Top Frequent Sequential Patterns ===")
    print(f"{'Pattern':<55} | {'Support':<8} | {'Frequency'}")
    print("-" * 78)
    for pat, sup in sorted_patterns[:12]:
        pat_str = " -> ".join(pat)
        print(f"{pat_str:<55} | {sup:<8} | {sup / n_users:>6.1%}")

    print("\n=== Sequential Transition Rules (min_confidence >= 70%) ===")
    rules = miner.generate_rules(patterns, min_confidence=0.70)
    print(f"{'Antecedent':<42} -> {'Next':<12} | {'Conf':<6} | {'Supp'}")
    print("-" * 78)
    for r in rules[:10]:
        ant_str = " -> ".join(r.antecedent)
        print(f"{ant_str:<42} -> {r.consequent:<12} | {r.confidence:>5.1%} | {r.rule_support}/{r.antecedent_support}")


if __name__ == "__main__":
    main()
