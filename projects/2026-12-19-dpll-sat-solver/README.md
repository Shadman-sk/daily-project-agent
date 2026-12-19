# DPLL Boolean SAT Solver

A zero-dependency Python implementation of the classic **Davis-Putnam-Logemann-Loveland (DPLL)** algorithm for solving propositional satisfiability (SAT) problems in Conjunctive Normal Form (CNF).

## Features

- **Unit Propagation:** Repeatedly isolates and enforces single-literal clauses to prune search branches immediately.
- **Heuristic Branching:** Selects most-frequent unassigned variables (MOM heuristic) to maximize downstream clause reductions.
- **Named Literal Interface:** Formulate problems naturally using string identifiers (e.g. `"A"`, `"~A"`).
- **Domain Reductions:** Includes demos showing how logic puzzles (N-Queens) and constraint refutations (Pigeonhole Principle) map cleanly to CNF.

## Running the Project

Requires Python 3.8+ (standard library only):

```bash
python main.py
```

## Example Output

```text
==================================================
1. Basic Propositional Logic Satisfaction
==================================================
Formula: [['A', 'B'], ['~A', 'C'], ['~B', 'C'], ['~C', 'D']]
Satisfiable: True
Assignment : {'D': True, 'C': True, 'A': True, 'B': False}

==================================================
2. Pigeonhole Principle (4 Pigeons, 3 Holes)
==================================================
Pigeons: 4, Holes: 3
Satisfiable (can 4 pigeons fit without sharing?): False

==================================================
3. 4-Queens Problem solved via SAT
==================================================
Satisfiable: True
Chessboard Solution:
  . Q . .
  . . . Q
  Q . . .
  . . Q .
```
