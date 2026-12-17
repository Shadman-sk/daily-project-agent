"""
Apriori Association Rule Miner
Pure standard library implementation of frequent itemset mining and rule discovery.
"""

from collections import defaultdict
from itertools import combinations
from typing import Any, Dict, FrozenSet, List, Set, Tuple


class AprioriMiner:
    def __init__(self, min_support: float = 0.25, min_confidence: float = 0.6):
        if not (0 < min_support <= 1.0) or not (0 < min_confidence <= 1.0):
            raise ValueError("Support and confidence thresholds must be in (0, 1].")
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.itemset_counts: Dict[FrozenSet[str], int] = {}
        self.num_transactions = 0
        self.frequent_itemsets: Dict[int, Set[FrozenSet[str]]] = defaultdict(set)
        self.rules: List[Dict[str, Any]] = []

    def fit(self, transactions: List[List[str]]) -> "AprioriMiner":
        self.num_transactions = len(transactions)
        if self.num_transactions == 0:
            return self

        tx_sets = [frozenset(t) for t in transactions]
        min_count = self.min_support * self.num_transactions

        # Step 1: Frequent 1-itemsets
        c1: Dict[FrozenSet[str], int] = defaultdict(int)
        for tx in tx_sets:
            for item in tx:
                c1[frozenset([item])] += 1

        l1 = {itemset for itemset, count in c1.items() if count >= min_count}
        for itemset in l1:
            self.itemset_counts[itemset] = c1[itemset]
        self.frequent_itemsets[1] = l1

        # Step 2: Iteratively find k-itemsets
        k = 2
        while self.frequent_itemsets[k - 1]:
            prev_l = list(self.frequent_itemsets[k - 1])
            # Generate candidates by joining L_{k-1} pairs
            candidates: Set[FrozenSet[str]] = set()
            for i in range(len(prev_l)):
                for j in range(i + 1, len(prev_l)):
                    union = prev_l[i] | prev_l[j]
                    if len(union) == k:
                        # Prune candidate if any (k-1)-subset is not frequent
                        subsets = combinations(union, k - 1)
                        if all(frozenset(s) in self.frequent_itemsets[k - 1] for s in subsets):
                            candidates.add(union)

            # Count candidates in transactions
            ck: Dict[FrozenSet[str], int] = defaultdict(int)
            for tx in tx_sets:
                for cand in candidates:
                    if cand.issubset(tx):
                        ck[cand] += 1

            lk = {cand for cand, count in ck.items() if count >= min_count}
            for itemset in lk:
                self.itemset_counts[itemset] = ck[itemset]

            if lk:
                self.frequent_itemsets[k] = lk
                k += 1
            else:
                break

        # Step 3: Generate association rules
        self._generate_rules()
        return self

    def _generate_rules(self) -> None:
        self.rules = []
        for k, itemsets in self.frequent_itemsets.items():
            if k < 2:
                continue
            for itemset in itemsets:
                itemset_count = self.itemset_counts[itemset]
                # Generate all non-empty proper subsets as antecedents
                items = list(itemset)
                for r in range(1, len(items)):
                    for ant_tuple in combinations(items, r):
                        ant = frozenset(ant_tuple)
                        conseq = itemset - ant
                        ant_count = self.itemset_counts[ant]
                        conseq_count = self.itemset_counts[conseq]

                        confidence = itemset_count / ant_count
                        if confidence >= self.min_confidence:
                            support = itemset_count / self.num_transactions
                            conseq_support = conseq_count / self.num_transactions
                            lift = confidence / conseq_support if conseq_support > 0 else 0.0
                            self.rules.append({
                                "antecedent": sorted(list(ant)),
                                "consequent": sorted(list(conseq)),
                                "support": round(support, 4),
                                "confidence": round(confidence, 4),
                                "lift": round(lift, 4)
                            })

        # Sort rules by lift descending, then confidence descending
        self.rules.sort(key=lambda r: (r["lift"], r["confidence"]), reverse=True)

    def display_results(self) -> None:
        print("=" * 72)
        print(f"APRIORI MINING RESULTS (min_support={self.min_support}, min_confidence={self.min_confidence})")
        print("=" * 72)

        total_itemsets = sum(len(items) for items in self.frequent_itemsets.values())
        print(f"Transactions Processed: {self.num_transactions}")
        print(f"Frequent Itemsets Found: {total_itemsets}")
        for k, items in sorted(self.frequent_itemsets.items()):
            print(f"  - Size {k}: {len(items)} itemsets")

        print("\nTop Discovered Association Rules:")
        print(f"{'Rule':<38} | {'Support':<8} | {'Confidence':<10} | {'Lift':<6}")
        print("-" * 72)
        if not self.rules:
            print("No rules found meeting the minimum thresholds.")
        for rule in self.rules:
            ant = "{" + ", ".join(rule["antecedent"]) + "}"
            conseq = "{" + ", ".join(rule["consequent"]) + "}"
            rule_str = f"{ant} => {conseq}"
            print(f"{rule_str:<38} | {rule['support']:<8.2f} | {rule['confidence']:<10.2f} | {rule['lift']:<6.2f}")
        print("=" * 72)


def main():
    # Demo 1: Retail market basket data
    market_baskets = [
        ["milk", "bread", "butter"],
        ["bread", "butter"],
        ["milk", "bread", "eggs"],
        ["bread", "eggs"],
        ["milk", "bread", "butter", "eggs"],
        ["beer", "chips"],
        ["beer", "chips", "bread"],
        ["milk", "butter", "bread"],
        ["beer", "chips"],
        ["bread", "butter", "jam"]
    ]

    miner = AprioriMiner(min_support=0.3, min_confidence=0.6)
    miner.fit(market_baskets)
    miner.display_results()

    # Demo 2: System service incident co-occurrence
    print("\n--- Incident Co-Occurrence Demo ---")
    incident_logs = [
        ["auth-service", "redis-cache", "api-gateway"],
        ["database", "payment-service"],
        ["auth-service", "api-gateway"],
        ["database", "payment-service", "order-service"],
        ["auth-service", "redis-cache", "api-gateway"],
        ["database", "order-service"],
        ["auth-service", "redis-cache"],
        ["database", "payment-service", "order-service"],
    ]
    log_miner = AprioriMiner(min_support=0.25, min_confidence=0.7)
    log_miner.fit(incident_logs)
    log_miner.display_results()


if __name__ == "__main__":
    main()
