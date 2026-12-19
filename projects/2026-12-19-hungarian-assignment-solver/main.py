"""
Hungarian (Kuhn-Munkres) Algorithm for Linear Sum Assignment.

Solves the classic minimum-cost bipartite matching problem in O(N^3) time
using dual potential updates and shortest augmenting paths.
"""

import math
from typing import List, Tuple


def linear_sum_assignment(cost_matrix: List[List[float]]) -> Tuple[List[int], float]:
    """
    Solves the linear sum assignment problem (minimum weight bipartite matching).
    Accepts rectangular matrices (rows <= cols or rows >= cols).
    Returns (row_to_col_assignments, total_cost).
    Unassigned rows/cols in unbalanced cases are mapped to -1.
    """
    num_rows = len(cost_matrix)
    if num_rows == 0:
        return [], 0.0
    num_cols = len(cost_matrix[0])

    # Support rectangular matrices by padding to a square dimension
    dim = max(num_rows, num_cols)
    min_cost = min(min(row) for row in cost_matrix)
    shift = abs(min_cost) if min_cost < 0 else 0.0

    # 1-indexed padded cost matrix (padded entries have zero effective cost)
    c = [[0.0] * (dim + 1)]
    for i in range(dim):
        row = [0.0]
        for j in range(dim):
            if i < num_rows and j < num_cols:
                row.append(cost_matrix[i][j] + shift)
            else:
                row.append(0.0)
        c.append(row)

    u = [0.0] * (dim + 1)      # Row potentials
    v = [0.0] * (dim + 1)      # Column potentials
    p = [0] * (dim + 1)        # p[j] is the row assigned to column j
    way = [0] * (dim + 1)      # Backpointers for augmenting path

    for i in range(1, dim + 1):
        p[0] = i
        j0 = 0
        min_slack = [math.inf] * (dim + 1)
        visited = [False] * (dim + 1)

        while True:
            visited[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0

            for j in range(1, dim + 1):
                if not visited[j]:
                    reduced_cost = c[i0][j] - u[i0] - v[j]
                    if reduced_cost < min_slack[j]:
                        min_slack[j] = reduced_cost
                        way[j] = j0
                    if min_slack[j] < delta:
                        delta = min_slack[j]
                        j1 = j

            for j in range(0, dim + 1):
                if visited[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    min_slack[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        # Trace back augmenting path
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    # Map 0-indexed assignments and calculate real cost
    assignment = [-1] * num_rows
    total_cost = 0.0
    for j in range(1, dim + 1):
        r = p[j]
        if 1 <= r <= num_rows and 1 <= j <= num_cols:
            assignment[r - 1] = j - 1
            total_cost += cost_matrix[r - 1][j - 1]

    return assignment, total_cost


def main():
    print("=" * 65)
    print("HUNGARIAN ASSIGNMENT SOLVER (Kuhn-Munkres Algorithm)")
    print("=" * 65)

    # Scenario 1: Worker-to-Task Scheduling (Square Cost Matrix)
    workers = ["Alice", "Bob", "Charlie", "Diana"]
    tasks = ["Database", "Frontend", "DevOps", "Security"]
    task_costs = [
        [9, 2, 7, 8],  # Alice
        [6, 4, 3, 7],  # Bob
        [5, 8, 1, 8],  # Charlie
        [7, 6, 9, 4],  # Diana
    ]

    print("\n--- Scenario 1: Balanced Task Allocation (4 Workers x 4 Tasks) ---")
    print("Cost Matrix (Hours / Difficulty):")
    print(f"{'':10}" + "".join(f"{t:>10}" for t in tasks))
    for w_idx, w_name in enumerate(workers):
        print(f"{w_name:10}" + "".join(f"{task_costs[w_idx][t]:>10}" for t in range(len(tasks))))

    matches, total = linear_sum_assignment(task_costs)
    print("\nOptimal Assignment:")
    for w_idx, t_idx in enumerate(matches):
        cost = task_costs[w_idx][t_idx]
        print(f"  * {workers[w_idx]:<8} -> {tasks[t_idx]:<10} (Cost: {cost})")
    print(f"Total Minimal Cost: {total:.1f}")

    # Scenario 2: Autonomous Drone Fleet Target Assignment (Unbalanced / Euclidean)
    drones = [(1.0, 2.0), (4.0, 8.0), (7.0, 3.0)]  # 3 Drones
    waypoints = [(2.0, 1.0), (3.0, 7.0), (8.0, 2.0), (9.0, 9.0), (0.0, 5.0)]  # 5 Targets

    drone_names = [f"Drone-{i+1}" for i in range(len(drones))]
    target_names = [f"Target-{j+1}" for j in range(len(waypoints))]

    # Compute Euclidean distance matrix
    dist_matrix = []
    for dx, dy in drones:
        row = [math.hypot(dx - tx, dy - ty) for tx, ty in waypoints]
        dist_matrix.append(row)

    print("\n--- Scenario 2: Drone Target Interception (3 Drones x 5 Waypoints) ---")
    matches_drone, total_dist = linear_sum_assignment(dist_matrix)
    for d_idx, t_idx in enumerate(matches_drone):
        dist = dist_matrix[d_idx][t_idx]
        d_pos = drones[d_idx]
        t_pos = waypoints[t_idx]
        print(f"  * {drone_names[d_idx]} at {d_pos} -> {target_names[t_idx]} at {t_pos} (Distance: {dist:.2f} km)")

    unassigned_targets = set(range(len(waypoints))) - set(matches_drone)
    print(f"  Unassigned targets: {[target_names[t] for t in unassigned_targets]}")
    print(f"Fleet Total Travel Distance: {total_dist:.2f} km")
    print("=" * 65)


if __name__ == "__main__":
    main()
