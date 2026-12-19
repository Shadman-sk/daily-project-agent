import random
from typing import Any, List, Optional, Tuple


class SkipNode:
    """Node in a skip list containing a key, payload, and level pointers."""

    def __init__(self, key: Any, value: Any, level: int):
        self.key = key
        self.value = value
        self.forward: List[Optional["SkipNode"]] = [None] * level


class SkipList:
    """Probabilistic ordered map with expected O(log n) search, insert, and delete."""

    def __init__(self, max_level: int = 4, p: float = 0.5):
        self.max_level = max_level
        self.p = p
        self.level = 1
        self.header = SkipNode(None, None, self.max_level)

    def _random_level(self) -> int:
        lvl = 1
        while random.random() < self.p and lvl < self.max_level:
            lvl += 1
        return lvl

    def insert(self, key: Any, value: Any) -> None:
        """Insert or update a key-value pair."""
        update = [None] * self.max_level
        curr = self.header

        for i in range(self.level - 1, -1, -1):
            while curr.forward[i] and curr.forward[i].key < key:
                curr = curr.forward[i]
            update[i] = curr

        target = curr.forward[0]
        if target and target.key == key:
            target.value = value
            return

        new_level = self._random_level()
        if new_level > self.level:
            for i in range(self.level, new_level):
                update[i] = self.header
            self.level = new_level

        new_node = SkipNode(key, value, new_level)
        for i in range(new_level):
            new_node.forward[i] = update[i].forward[i]
            update[i].forward[i] = new_node

    def search(self, key: Any) -> Optional[Any]:
        """Look up a key and return its associated value, or None if not found."""
        curr = self.header
        for i in range(self.level - 1, -1, -1):
            while curr.forward[i] and curr.forward[i].key < key:
                curr = curr.forward[i]
        curr = curr.forward[0]
        return curr.value if curr and curr.key == key else None

    def delete(self, key: Any) -> bool:
        """Remove a key from the skip list. Returns True if removed, False otherwise."""
        update = [None] * self.max_level
        curr = self.header
        for i in range(self.level - 1, -1, -1):
            while curr.forward[i] and curr.forward[i].key < key:
                curr = curr.forward[i]
            update[i] = curr

        target = curr.forward[0]
        if not target or target.key != key:
            return False

        for i in range(self.level):
            if update[i].forward[i] != target:
                break
            update[i].forward[i] = target.forward[i]

        while self.level > 1 and self.header.forward[self.level - 1] is None:
            self.level -= 1
        return True

    def range_scan(self, start_key: Any, end_key: Any) -> List[Tuple[Any, Any]]:
        """Return all (key, value) pairs within [start_key, end_key] in sorted order."""
        results = []
        curr = self.header
        for i in range(self.level - 1, -1, -1):
            while curr.forward[i] and curr.forward[i].key < start_key:
                curr = curr.forward[i]
        curr = curr.forward[0]
        while curr and curr.key <= end_key:
            results.append((curr.key, curr.value))
            curr = curr.forward[0]
        return results

    def visualize(self) -> str:
        """Render an ASCII visualization of skip list forward pointers."""
        lines = []
        for lvl in range(self.level - 1, -1, -1):
            row = [f"[L{lvl + 1}] HEAD"]
            curr = self.header.forward[lvl]
            while curr:
                row.append(f"-> ({curr.key})")
                curr = curr.forward[lvl]
            row.append("-> NIL")
            lines.append(" ".join(row))
        return "\n".join(lines)


def main() -> None:
    # Seed for deterministic structural visualization
    random.seed(42)

    print("=== Skip List Ordered Indexer Demo ===\n")
    index = SkipList(max_level=4, p=0.5)

    dataset = [
        (10, "txn_alpha"),
        (25, "txn_beta"),
        (15, "txn_gamma"),
        (40, "txn_delta"),
        (30, "txn_epsilon"),
        (55, "txn_zeta"),
        (20, "txn_eta"),
        (50, "txn_theta"),
    ]

    print(f"Inserting {len(dataset)} key-value records...")
    for k, v in dataset:
        index.insert(k, v)

    print("\n--- Skip List Multi-Level Structure ---")
    print(index.visualize())

    print("\n--- Point Lookups ---")
    for query in [30, 42, 10]:
        val = index.search(query)
        status = f"FOUND (value: {val})" if val else "NOT FOUND"
        print(f"  Search key {query:2d}: {status}")

    print("\n--- Range Scan [15, 40] ---")
    matches = index.range_scan(15, 40)
    for k, v in matches:
        print(f"  Key {k:2d} => {v}")

    print("\n--- Deletions ---")
    for del_key in [30, 99]:
        deleted = index.delete(del_key)
        print(f"  Delete key {del_key:2d}: {'Success' if deleted else 'Key not found'}")

    print("\n--- Structure After Deleting Key 30 ---")
    print(index.visualize())

    print("\n--- Range Scan [15, 40] After Deletion ---")
    print(f"  Remaining matches: {index.range_scan(15, 40)}")


if __name__ == "__main__":
    main()
