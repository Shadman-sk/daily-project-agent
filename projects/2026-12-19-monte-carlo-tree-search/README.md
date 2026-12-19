# Monte Carlo Tree Search (MCTS) Engine

A zero-dependency, self-contained implementation of the Monte Carlo Tree Search (MCTS) algorithm with Upper Confidence Bound for Trees (UCB1), demonstrated on a standard 6x7 Connect Four environment.

## Highlights

- **Four Core MCTS Phases**:
  1. **Selection**: Traverses tree using UCB1 balance between exploitation (win rate) and exploration (visit frequency).
  2. **Expansion**: Adds unvisited action child nodes.
  3. **Simulation**: Executes fast lightweight random rollouts to terminal states.
  4. **Backpropagation**: Updates visit counts and win metrics along the path.
- **Pluggable & Transparent**: Connect Four game logic is decoupled from the tree search; root-level child visit distributions and estimated win rates are printed each turn.
- **Pure Python**: Zero third-party dependencies.

## Running the Project

```bash
python main.py
```

## Example Output

```text
=== Monte Carlo Tree Search (MCTS) Connect-4 Engine ===

Turn 1 - X (MCTS Agent) chose column 3
   Search stats: Col 0: visits=29, win_rate=53.4%; Col 1: visits=33, win_rate=54.5%; Col 2: visits=37, win_rate=56.8%; Col 3: visits=76, win_rate=67.1%; Col 4: visits=40, win_rate=57.5%; Col 5: visits=28, win_rate=51.8%; Col 6: visits=27, win_rate=50.0%
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . X . . .
-------------
0 1 2 3 4 5 6
...
Game Over: Player X (MCTS Agent) wins!
```
