# Brandes Betweenness Centrality Analyzer

A zero-dependency, pure Python implementation of **Ulrik Brandes' Algorithm (2001)** for exact betweenness centrality computation on graphs in $O(V \cdot E)$ time, alongside normalized degree and closeness centralities.

## Overview

In network analysis, different centrality metrics reveal different dimensions of influence:

1. **Degree Centrality**: Immediate connectivity (who has the most direct ties).
2. **Closeness Centrality**: Efficiency of reaching the entire network via shortest paths.
3. **Betweenness Centrality**: Control over information flow and bottleneck detection (how many shortest paths pass through a node).

Brandes' algorithm achieves fast betweenness by replacing naive all-pairs shortest path calculations ($O(V^3)$) with a two-phase process for each source node:
- **Forward BFS**: Computes path counts $\sigma(s, v)$ and predecessor trees.
- **Backward Accumulation**: Recursively propagates shortest-path dependency $\delta(v)$ up the DAG in reverse topological order.

The demo analyzes the classic **Krackhardt Kite Graph**, famous for demonstrating how the highest betweenness node (the critical bridge) is often *not* the highest degree node.

## Running the Project

```bash
python main.py
```

No third-party packages or API keys are required; it runs on standard Python 3.8+.

## Example Output

```text
============================================================
  Network Centrality Engine - Ulrik Brandes' Algorithm Demo 
============================================================

Analyzing Krackhardt Kite Graph (10 nodes, 18 edges):

Node       | Degree   | Closeness  | Betweenness  | Structural Role
----------------------------------------------------------------------
Heather    | 0.3333   | 0.5294     | 0.3889       | Critical Broker / Bridge
Fernando   | 0.5556   | 0.6000     | 0.2315       | Optimal Disseminator
Gary       | 0.5556   | 0.6000     | 0.2315       | Optimal Disseminator
Ike        | 0.2222   | 0.4286     | 0.2222       | Member
Diane      | 0.6667   | 0.5294     | 0.1019       | Degree Hub
Beverley   | 0.4444   | 0.5294     | 0.0231       | Member
Andre      | 0.4444   | 0.5294     | 0.0231       | Member
Jane       | 0.1111   | 0.3103     | 0.0000       | Member
Carol      | 0.3333   | 0.5000     | 0.0000       | Member
Ed         | 0.3333   | 0.5000     | 0.0000       | Member

Key Insights from Centrality Discrepancies:
1. Heather has the highest Betweenness (0.3889): Sole bridge connecting {Ike, Jane} to the core.
2. Diane has the highest Degree (0.6667): Most direct direct contacts (6 neighbors).
3. Fernando & Gary have the highest Closeness (0.6000): Shortest average distance to all nodes.
```
