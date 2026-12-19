# Hungarian Assignment Solver

A self-contained Python implementation of the **Hungarian (Kuhn-Munkres) Algorithm** for optimal bipartite matching and the Linear Sum Assignment Problem (LSAP).

## What It Does

Given an $N \times M$ cost matrix representing the affinity, latency, or monetary cost of assigning agent $i$ to task $j$, the Hungarian algorithm finds an assignment that minimizes the total global cost in $O(N^3)$ time.

Key features:
- **Shortest Augmenting Path Formulation**: Uses dual node potentials $(u, v)$ and reduced cost slack arrays for numerical stability and $O(N^3)$ efficiency.
- **Rectangular Matrix Support**: Naturally handles unbalanced scenarios where $|Agents| \ne |Tasks|$ via virtual zero-cost padding.
- **Arbitrary Real Costs**: Operates on floating-point numbers, zero-cost, and negative-weight edges.
- **Zero External Dependencies**: Pure Python standard library.

## How It Works

1. **Dual Formulation**: Maintains row potentials $u_i$ and column potentials $v_j$ such that reduced costs $c_{ij} - u_i - v_j \ge 0$.
2. **Dijkstra-style Augmentation**: For each unmatched item, finds the shortest alternating path to an available sink using minimum slacks $\delta$.
3. **Dual Update & Alternating Tree**: Adjusts potentials across visited vertices, maintaining complementary slackness until maximum cardinality matching is achieved.

## How to Run

Requires Python 3.8+ with no extra packages:

```bash
python main.py
```

## Example Output

```text
=================================================================
HUNGARIAN ASSIGNMENT SOLVER (Kuhn-Munkres Algorithm)
=================================================================

--- Scenario 1: Balanced Task Allocation (4 Workers x 4 Tasks) ---
Cost Matrix (Hours / Difficulty):
            Database  Frontend    DevOps  Security
Alice              9         2         7         8
Bob                6         4         3         7
Charlie            5         8         1         8
Diana              7         6         9         4

Optimal Assignment:
  * Alice    -> Frontend   (Cost: 2)
  * Bob      -> Database   (Cost: 6)
  * Charlie  -> DevOps     (Cost: 1)
  * Diana    -> Security   (Cost: 4)
Total Minimal Cost: 13.0

--- Scenario 2: Drone Target Interception (3 Drones x 5 Waypoints) ---
  * Drone-1 at (1.0, 2.0) -> Target-1 at (2.0, 1.0) (Distance: 1.41 km)
  * Drone-2 at (4.0, 8.0) -> Target-2 at (3.0, 7.0) (Distance: 1.41 km)
  * Drone-3 at (7.0, 3.0) -> Target-3 at (8.0, 2.0) (Distance: 1.41 km)
  Unassigned targets: ['Target-4', 'Target-5']
Fleet Total Travel Distance: 4.24 km
=================================================================
```
