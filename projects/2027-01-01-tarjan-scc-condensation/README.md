# Tarjan's Strongly Connected Components & Condensation Graph

A zero-dependency Python implementation of Tarjan's linear-time algorithm to detect strongly connected components (SCCs) in directed graphs, condense cyclic subsystems into a Directed Acyclic Graph (DAG), and build parallel execution stages.

## What It Does

- **Tarjan's SCC Algorithm**: Operates in single-pass $O(V + E)$ time using depth-first search, node low-link values, and an explicit stack to partition any directed graph into maximal strongly connected subgraphs.
- **Cycle Detection**: Automatically flags cyclic dependency loops that would deadlock sequential build pipelines or topological sorts.
- **Graph Condensation**: Collapses each SCC into a single composite super-node, producing a verified DAG.
- **Stage-by-Stage Scheduling**: Computes level-by-level parallel execution stages via Kahn's algorithm on the condensed DAG.

## How to Run

Requires Python 3.8+ with standard library only:

```bash
python main.py
```

## Example Output

```text
=================================================================
Tarjan's SCC & Condensation Graph: Dependency Pipeline Demo
=================================================================
Loaded dependency graph with 8 services and 12 links.

--- Strongly Connected Components (SCCs) ---
  SCC #01 [Acyclic]         : dashboard-ui
  SCC #02 [Acyclic]         : notification-worker
  SCC #03 [Acyclic]         : analytics-pipeline
  SCC #04 [CYCLE DETECTED]  : billing-service, inventory-service, order-service
  SCC #05 [Acyclic]         : auth-service
  SCC #06 [Acyclic]         : crypto-utils
  SCC #07 [Acyclic]         : db-client
  SCC #08 [Acyclic]         : core-types

Total SCCs found: 8 (Cyclic clusters: 1)
  Mutual dependency cycle: inventory-service -> billing-service -> order-service -> inventory-service

--- Topological Parallel Execution Schedule (DAG Stages) ---
  Stage 1: core-types
  Stage 2: crypto-utils, db-client
  Stage 3: auth-service
  Stage 4: BUNDLE(billing-service+inventory-service+order-service)
  Stage 5: analytics-pipeline, notification-worker
  Stage 6: dashboard-ui

Done. Graph successfully condensed and scheduled.
```
