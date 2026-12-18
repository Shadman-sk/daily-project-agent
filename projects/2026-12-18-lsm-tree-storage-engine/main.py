"""
Log-Structured Merge-Tree (LSM-Tree) Storage Engine

Implements core primitives behind write-optimized storage engines (e.g. RocksDB,
LevelDB, Cassandra):
- In-memory sorted Memtable with automatic SSTable disk flushes.
- Immutable Sorted String Tables (SSTables) with sparse indexing.
- Tombstone-based deletions.
- K-way compaction to reclaim space and purge overwritten/tombstone records.
"""

import os
import json
import heapq
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional, Dict, List, Tuple

TOMBSTONE = "__TOMBSTONE_DELETED__"


class SSTable:
    """Represents an immutable Sorted String Table on disk."""

    def __init__(self, filepath: Path):
        self.filepath = filepath
        # Sparse index: key -> byte offset in file (sampled every N records)
        self.index: Dict[str, int] = {}
        self._build_index()

    def _build_index(self, sample_interval: int = 2) -> None:
        if not self.filepath.exists():
            return
        with open(self.filepath, "r", encoding="utf-8") as f:
            count = 0
            offset = f.tell()
            line = f.readline()
            while line:
                if count % sample_interval == 0:
                    key = json.loads(line)[0]
                    self.index[key] = offset
                count += 1
                offset = f.tell()
                line = f.readline()

    def get(self, key: str) -> Tuple[bool, Any]:
        """Search for key in this SSTable. Returns (found, value)."""
        if not self.filepath.exists():
            return False, None

        # Locate nearest preceding offset via sparse index
        start_offset = 0
        for indexed_key, offset in sorted(self.index.items()):
            if indexed_key <= key:
                start_offset = offset
            else:
                break

        with open(self.filepath, "r", encoding="utf-8") as f:
            f.seek(start_offset)
            for line in f:
                k, v = json.loads(line)
                if k == key:
                    return True, v
                if k > key:
                    # SSTable keys are strictly sorted; safe to stop early
                    break
        return False, None

    def scan_all(self) -> List[Tuple[str, Any]]:
        """Return all (key, val) records in sorted order."""
        records = []
        with open(self.filepath, "r", encoding="utf-8") as f:
            for line in f:
                records.append(tuple(json.loads(line)))
        return records


class LSMTree:
    """Micro LSM-Tree key-value store with memtable flushing and compaction."""

    def __init__(self, data_dir: str, memtable_limit: int = 4):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.memtable_limit = memtable_limit
        self.memtable: Dict[str, Any] = {}
        self.sstables: List[SSTable] = []
        self.sstable_counter = 0

    def put(self, key: str, value: Any) -> None:
        self.memtable[key] = value
        if len(self.memtable) >= self.memtable_limit:
            self.flush()

    def delete(self, key: str) -> None:
        """Soft-delete using a tombstone entry."""
        self.put(key, TOMBSTONE)

    def flush(self) -> Optional[Path]:
        """Flush in-memory memtable to a new SSTable on disk."""
        if not self.memtable:
            return None
        self.sstable_counter += 1
        filename = f"sstable_{self.sstable_counter:04d}.db"
        filepath = self.data_dir / filename

        # Sort entries lexicographically by key before writing
        sorted_entries = sorted(self.memtable.items(), key=lambda x: x[0])
        with open(filepath, "w", encoding="utf-8") as f:
            for k, v in sorted_entries:
                f.write(json.dumps([k, v]) + "\n")

        # Prepend new SSTable (newest tables searched first)
        self.sstables.insert(0, SSTable(filepath))
        self.memtable.clear()
        return filepath

    def get(self, key: str) -> Optional[Any]:
        """Query memtable first, then search SSTables newest to oldest."""
        if key in self.memtable:
            val = self.memtable[key]
            return None if val == TOMBSTONE else val

        for sstable in self.sstables:
            found, val = sstable.get(key)
            if found:
                return None if val == TOMBSTONE else val
        return None

    def compact(self) -> None:
        """Merge all SSTables via K-way merge; eliminate dead keys & tombstones."""
        if len(self.sstables) <= 1:
            return

        # Iterator entries: (key, priority_index, val)
        # Lower priority_index = newer table (takes precedence)
        all_streams = []
        for priority, sst in enumerate(self.sstables):
            all_streams.append(((k, priority, v) for k, v in sst.scan_all()))

        merged = heapq.merge(*all_streams, key=lambda x: (x[0], x[1]))

        # Deduplicate keys, taking only the newest version per key
        compacted_records = []
        current_key = None
        for k, _, v in merged:
            if k != current_key:
                current_key = k
                if v != TOMBSTONE:  # drop tombstones during full compaction
                    compacted_records.append((k, v))

        # Write compacted result into a consolidated SSTable
        self.sstable_counter += 1
        compacted_file = self.data_dir / f"sstable_{self.sstable_counter:04d}_compacted.db"
        with open(compacted_file, "w", encoding="utf-8") as f:
            for k, v in compacted_records:
                f.write(json.dumps([k, v]) + "\n")

        # Remove old files and replace sstable list
        for sst in self.sstables:
            if sst.filepath.exists():
                os.remove(sst.filepath)
        self.sstables = [SSTable(compacted_file)]


def demo() -> None:
    print("=== LSM-Tree Storage Engine Demo ===\n")
    temp_dir = tempfile.mkdtemp(prefix="lsm_tree_demo_")
    try:
        # Initialise LSM-tree with small threshold to demonstrate flushes
        tree = LSMTree(data_dir=temp_dir, memtable_limit=3)

        print("1. Inserting initial key-value pairs (threshold = 3 items):")
        operations = [
            ("user:101", {"name": "Alice", "role": "admin"}),
            ("user:102", {"name": "Bob", "role": "engineer"}),
            ("config:mode", "production"),  # Triggers 1st flush
            ("user:103", {"name": "Charlie", "role": "analyst"}),
            ("metric:cpu", 42.5),
            ("metric:ram", 78.1),          # Triggers 2nd flush
        ]
        for k, v in operations:
            tree.put(k, v)
            print(f"   Put -> {k}")

        print(f"\n   Active SSTables on disk: {len(tree.sstables)}")
        for s in tree.sstables:
            print(f"     - {s.filepath.name} ({len(s.scan_all())} items)")

        print("\n2. Point Lookups before compaction:")
        for query_key in ["user:101", "metric:cpu", "user:999"]:
            res = tree.get(query_key)
            print(f"   Get('{query_key}') => {res}")

        print("\n3. Overwrites and Deletions (Tombstones):")
        print("   Updating 'user:101' role to 'staff'...")
        tree.put("user:101", {"name": "Alice", "role": "staff"})
        print("   Deleting 'config:mode'...")
        tree.delete("config:mode")
        tree.flush()  # Manually flush pending changes

        print(f"   Get('user:101')  => {tree.get('user:101')}")
        print(f"   Get('config:mode') => {tree.get('config:mode')} (deleted)")

        print(f"\n4. Compacting {len(tree.sstables)} SSTables into a single file...")
        tree.compact()
        print(f"   SSTables after compaction: {len(tree.sstables)}")
        compacted_file = tree.sstables[0].filepath
        print(f"   Active file: {compacted_file.name}")

        print("\n   Final contents of consolidated SSTable:")
        for k, v in tree.sstables[0].scan_all():
            print(f"     {k:15s} -> {v}")

        print("\n5. Consistency Verification:")
        assert tree.get("config:mode") is None, "Deleted key must not return data"
        assert tree.get("user:101")["role"] == "staff", "Updated key must reflect newest value"
        print("   All assertions passed successfully.")

    finally:
        shutil.rmtree(temp_dir)


if __name__ == "__main__":
    demo()
