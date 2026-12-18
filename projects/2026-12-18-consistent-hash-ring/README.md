# Consistent Hash Ring with Virtual Nodes

A zero-dependency Python implementation of a Consistent Hash Ring with virtual nodes (replicas). Consistent hashing enables distributed key routing across dynamic sets of cache or storage nodes while minimizing key migration when nodes join or leave.

## Features

- **Virtual Nodes (Tokens)**: Suppresses partition skew by distributing hundreds of virtual tokens per physical node across the 32-bit hash ring.
- **Binary Search Lookup**: Uses `bisect` for $O(\log(N \times R))$ clockwise node resolution.
- **Dynamic Topology**: Supports online addition and removal of physical nodes.
- **Churn Analysis**: Quantifies key migration during cluster scale-out and verifies zero cross-node churn among existing nodes.

## How to Run

Requires Python 3.8+ (Standard library only, no external dependencies).

```bash
python main.py
```

## Example Output

```text
=== Consistent Hash Ring Simulation ===

Initial cluster: node-alpha, node-beta, node-gamma (150 replicas/node)
Total virtual tokens on ring: 450

Key Distribution (3 nodes):
  node-alpha   :  3412 keys ( 34.1%) | #################
  node-beta    :  3265 keys ( 32.7%) | ################
  node-gamma   :  3323 keys ( 33.2%) | ################
  Load balance std dev: 60.5 keys (Ideal: 3333 per node)

Scaling cluster: Adding 'node-delta' (Scale-out from 3 -> 4 nodes)...

Key Distribution (4 nodes):
  node-alpha   :  2557 keys ( 25.6%) | ############
  node-beta    :  2488 keys ( 24.9%) | ############
  node-delta   :  2442 keys ( 24.4%) | ############
  node-gamma   :  2513 keys ( 25.1%) | ############

--- Rebalancing Analysis ---
Keys migrated to new node : 2442 / 10000 (24.42%)
Theoretical minimum churn : 25.00%
Cross-node churn among existing: 0 keys (Optimal is 0)

Result: Consistent hashing avoided 75% cache invalidation vs naive modulo hashing!
```
