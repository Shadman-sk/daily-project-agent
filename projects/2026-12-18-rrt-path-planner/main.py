import math
import random
from typing import List, Tuple, Optional

Point = Tuple[float, float]
Obstacle = Tuple[float, float, float]  # (cx, cy, radius)


def dist(p1: Point, p2: Point) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def segment_hits_circle(p1: Point, p2: Point, obs: Obstacle) -> bool:
    """Checks if line segment p1-p2 intersects circle obstacle (cx, cy, r)."""
    cx, cy, r = obs
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return dist(p1, (cx, cy)) <= r
    # Project circle center onto segment, clamping t to [0, 1]
    t = max(0.0, min(1.0, ((cx - p1[0]) * dx + (cy - p1[1]) * dy) / l2))
    proj = (p1[0] + t * dx, p1[1] + t * dy)
    return dist(proj, (cx, cy)) <= r


def is_collision_free(p1: Point, p2: Point, obstacles: List[Obstacle]) -> bool:
    return not any(segment_hits_circle(p1, p2, obs) for obs in obstacles)


class RRT:
    def __init__(self, start: Point, goal: Point, obstacles: List[Obstacle],
                 bounds: Tuple[float, float, float, float], step_size: float = 3.0,
                 goal_sample_rate: float = 0.15, max_iter: int = 1500):
        self.start, self.goal = start, goal
        self.obstacles = obstacles
        self.min_x, self.min_y, self.max_x, self.max_y = bounds
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.tree: List[Point] = [start]
        self.parent: dict[Point, Point] = {}

    def plan(self) -> Optional[List[Point]]:
        random.seed(42)  # Deterministic demo
        for _ in range(self.max_iter):
            # Sample goal with bias, otherwise uniform random point
            rnd = self.goal if random.random() < self.goal_sample_rate else (
                random.uniform(self.min_x, self.max_x),
                random.uniform(self.min_y, self.max_y)
            )
            # Find nearest node in tree
            nearest = min(self.tree, key=lambda p: dist(p, rnd))
            d = dist(nearest, rnd)
            if d == 0:
                continue
            # Step towards random target
            step = min(self.step_size, d)
            new_node = (nearest[0] + (rnd[0] - nearest[0]) * step / d,
                        nearest[1] + (rnd[1] - nearest[1]) * step / d)

            if is_collision_free(nearest, new_node, self.obstacles):
                self.tree.append(new_node)
                self.parent[new_node] = nearest
                # If reached goal threshold, connect to goal
                if dist(new_node, self.goal) <= self.step_size:
                    if is_collision_free(new_node, self.goal, self.obstacles):
                        self.parent[self.goal] = new_node
                        return self._extract_path(self.goal)
        return None

    def _extract_path(self, target: Point) -> List[Point]:
        path = [target]
        curr = target
        while curr in self.parent:
            curr = self.parent[curr]
            path.append(curr)
        return list(reversed(path))


def smooth_path(path: List[Point], obstacles: List[Obstacle]) -> List[Point]:
    """Greedy shortcutting: skips intermediate waypoints if direct line is clear."""
    if not path or len(path) <= 2:
        return path
    smoothed = [path[0]]
    curr_idx = 0
    while curr_idx < len(path) - 1:
        # Find the furthest reachable node without collision
        next_idx = len(path) - 1
        while next_idx > curr_idx + 1:
            if is_collision_free(path[curr_idx], path[next_idx], obstacles):
                break
            next_idx -= 1
        smoothed.append(path[next_idx])
        curr_idx = next_idx
    return smoothed


def path_length(path: List[Point]) -> float:
    return sum(dist(path[i], path[i + 1]) for i in range(len(path) - 1))


def render_ascii(bounds: Tuple[float, float, float, float], obstacles: List[Obstacle],
                 start: Point, goal: Point, path: List[Point], cols: int = 60, rows: int = 24):
    min_x, min_y, max_x, max_y = bounds
    grid = [['.' for _ in range(cols)] for _ in range(rows)]

    def to_cell(x: float, y: float) -> Tuple[int, int]:
        c = int((x - min_x) / (max_x - min_x) * (cols - 1))
        r = int((y - min_y) / (max_y - min_y) * (rows - 1))
        return max(0, min(cols - 1, c)), max(0, min(rows - 1, rows - 1 - r))

    # Draw circular obstacles
    for r_idx in range(rows):
        for c_idx in range(cols):
            wx = min_x + c_idx / (cols - 1) * (max_x - min_x)
            wy = min_y + (rows - 1 - r_idx) / (rows - 1) * (max_y - min_y)
            if any(dist((wx, wy), (cx, cy)) <= cr for cx, cy, cr in obstacles):
                grid[r_idx][c_idx] = '#'

    # Rasterize smoothed path using sub-segment interpolation
    for i in range(len(path) - 1):
        p1, p2 = path[i], path[i + 1]
        steps = max(2, int(dist(p1, p2) * 2))
        for s in range(steps + 1):
            t = s / steps
            px, py = p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])
            c, r = to_cell(px, py)
            if grid[r][c] != '#':
                grid[r][c] = '*'

    # Mark start and goal
    sc, sr = to_cell(*start)
    gc, gr = to_cell(*goal)
    grid[sr][sc], grid[gr][gc] = 'S', 'G'

    print('+' + '-' * cols + '+')
    for row in grid:
        print('|' + ''.join(row) + '|')
    print('+' + '-' * cols + '+')


def main():
    bounds = (0.0, 0.0, 50.0, 30.0)
    start: Point = (4.0, 4.0)
    goal: Point = (46.0, 26.0)
    obstacles: List[Obstacle] = [
        (18.0, 10.0, 6.0), (32.0, 20.0, 5.5),
        (25.0, 24.0, 4.0), (35.0, 8.0, 5.0),
        (14.0, 22.0, 3.5)
    ]

    planner = RRT(start=start, goal=goal, obstacles=obstacles, bounds=bounds, step_size=2.5)
    raw_path = planner.plan()

    if not raw_path:
        print("No path found within iteration budget.")
        return

    smoothed = smooth_path(raw_path, obstacles)

    print("=== RRT 2D Path Planner Demo ===")
    print(f"Explored Nodes : {len(planner.tree)}")
    print(f"Raw Path       : {len(raw_path)} waypoints, length = {path_length(raw_path):.2f}")
    print(f"Smoothed Path  : {len(smoothed)} waypoints, length = {path_length(smoothed):.2f}")
    print(f"Start (S)      : {start}")
    print(f"Goal  (G)      : {goal}")
    print("\nTrajectory Visualization (S = Start, G = Goal, # = Obstacle, * = Path):")
    render_ascii(bounds, obstacles, start, goal, smoothed)


if __name__ == "__main__":
    main()
