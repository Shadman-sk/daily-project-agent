# Log-Structured Merge-Tree (LSM-Tree) Storage Engine

A zero-dependency, readable implementation of an **LSM-Tree** key-value storage engine in pure Python. LSM-Trees power modern write-heavy databases including RocksDB, LevelDB, Bigtable, and Apache Cassandra.

## Features

- **In-Memory Memtable**: Writes buffer in memory in sorted order for $O(1)$ fast appends.
- **Immutable SSTables**: Automated disk flush converts memtables into lexicographically ordered text files on disk.
- **Sparse Indexing**: Maintains in-memory index offsets to accelerate binary/range disk seeks.
- **Tombstones & Deletions**: Deletions are represented by tombstones that mask older records without rewriting the whole database.
- **K-Way Compaction**: Multiway merge sort (`heapq.merge`) reconciles duplicates, applies the latest updates, drops tombstones, and frees disk space.

## Architecture

```
Write Request (put/delete)
         │
         ▼
    ┌──────────┐  flush threshold exceeded
    │ Memtable │ ──────────────────────────┐
    └──────────┘                           ▼
                                   ┌───────────────┐
Read Request (get)                 │ SSTable 0002  │ (newest)
         │                         ├───────────────┤
         ├──► 1. Check Memtable    │ SSTable 0001  │
         └──► 2. Scan SSTables     └───────┬───────┘
                 (newest to oldest)        │
                                    Compaction (k-way merge)
                                           ▼
                                   ┌───────────────┐
                                   │ SSTable_Merged│ (deduplicated)
                                   └───────────────┘
```

## Running

No external dependencies are required. Run directly with Python 3.8+:

```bash
python main.py
```

## Example Output

```text
=== LSM-Tree Storage Engine Demo ===

1. Inserting initial key-value pairs (threshold = 3 items):
   Put -> user:101
   Put -> user:102
   Put -> config:mode
   Put -> user:103
   Put -> metric:cpu
   Put -> metric:ram

   Active SSTables on disk: 2
     - sstable_0002.db (3 items)
     - sstable_0001.db (3 items)

2. Point Lookups before compaction:
   Get('user:101') => {'name': 'Alice', 'role': 'admin'}
   Get('metric:cpu') => 42.5
   Get('user:999') => None

3. Overwrites and Deletions (Tombstones):
   Updating 'user:101' role to 'staff'...
   Deleting 'config:mode'...
   Get('user:101')  => {'name': 'Alice', 'role': 'staff'}
   Get('config:mode') => None (deleted)

4. Compacting 3 SSTables into a single file...
   SSTables after compaction: 1
   Active file: sstable_0004_compacted.db

   Final contents of consolidated SSTable:
     metric:cpu      -> 42.5
     metric:ram      -> 78.1
     user:101        -> {'name': 'Alice', 'role': 'staff'}
     user:102        -> {'name': 'Bob', 'role': 'engineer'}
     user:103        -> {'name': 'Charlie', 'role': 'analyst'}

5. Consistency Verification:
   All assertions passed successfully.
```
