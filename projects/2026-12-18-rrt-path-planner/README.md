# Rapidly-exploring Random Tree (RRT) Path Planner

A lightweight, self-contained 2D motion planner implementing the Rapidly-exploring Random Tree (RRT) algorithm with obstacle avoidance, greedy path smoothing, and ASCII trajectory visualization using only the Python standard library.

## Features

- **Biased Sampling**: Balances global space exploration with goal-directed exploration via goal-bias sampling.
- **Continuous Collision Checking**: Uses exact point-to-segment Euclidean projection against circular obstacles.
- **Greedy Path Shortcutting**: Post-processes jagged stochastic paths into direct line-of-sight segments.
- **Zero External Dependencies**: Pure Python standard library (`math`, `random`).
- **Terminal ASCII Rendering**: Visualizes obstacles, start, goal, and the planned route directly in the console.

## How to Run

```bash
python main.py
```

## Example Output

```
=== RRT 2D Path Planner Demo ===
Explored Nodes : 141
Raw Path       : 22 waypoints, length = 56.41
Smoothed Path  : 5 waypoints, length = 49.03
Start (S)      : (4.0, 4.0)
Goal  (G)      : (46.0, 26.0)

Trajectory Visualization (S = Start, G = Goal, # = Obstacle, * = Path):
+------------------------------------------------------------+
|.............................................G..............|
|...........................................**...............|
|......................######............***.................|
|....................##########.......***..######............|
|..........####......##########.....**....########...........|
|.........######......########....**.....##########..........|
|.........######.......######....*.......##########..........|
|..........####..................*........########...........|
|................................*.........######............|
|................................*...........................|
|................................*...........................|
|.................................*..........................|
|..................######..........*.........................|
|................##########.........*......#####.............|
|...............############.........*...########...........|
|...............############.........*..##########..........|
|................##########..........*...########...........|
|..................######.............*....#####.............|
|......................................*.....................|
|.......................................*....................|
|....S***********************************....................|
|............................................................|
|............................................................|
|............................................................|
+------------------------------------------------------------+
```
