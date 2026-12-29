import math
import random

def fruchterman_reingold(nodes, edges, width=64, height=28, iterations=75, seed=42):
    """
    Computes 2D node coordinates using the Fruchterman-Reingold force-directed algorithm.
    Repulsive forces push all node pairs apart; attractive forces pull connected nodes together.
    """
    rng = random.Random(seed)
    n = len(nodes)
    if n == 0:
        return {}
    if n == 1:
        return {nodes[0]: (width / 2.0, height / 2.0)}

    # Optimal pairwise distance based on available area and terminal aspect ratio (~2:1)
    area = (width * 0.85) * (height * 0.85 * 2.0)
    k = math.sqrt(area / n)
    k2 = k * k

    # Initialize node positions uniformly at random within viewport margins
    margin_x, margin_y = 4.0, 3.0
    pos = {
        node: [
            rng.uniform(margin_x, width - margin_x),
            rng.uniform(margin_y, height - margin_y),
        ]
        for node in nodes
    }

    initial_temp = width / 6.0
    temp = initial_temp

    for step in range(iterations):
        disp = {node: [0.0, 0.0] for node in nodes}

        # 1. Repulsive forces between all pairs of nodes: f_r(d) = k^2 / d
        for i in range(n):
            u = nodes[i]
            ux, uy = pos[u]
            for j in range(i + 1, n):
                v = nodes[j]
                vx, vy = pos[v]
                dx = ux - vx
                # Scale dy by 2.0 to account for terminal font aspect ratio
                dy = (uy - vy) * 2.0
                dist = math.hypot(dx, dy)
                if dist < 1e-4:
                    dist = 1e-4
                    dx = rng.uniform(-0.1, 0.1)
                    dy = rng.uniform(-0.1, 0.1)

                rep_force = k2 / dist
                fx = (dx / dist) * rep_force
                fy = (dy / dist) * rep_force / 2.0

                disp[u][0] += fx
                disp[u][1] += fy
                disp[v][0] -= fx
                disp[v][1] -= fy

        # 2. Attractive forces along edges: f_a(d) = d^2 / k
        for u, v in edges:
            if u not in pos or v not in pos or u == v:
                continue
            ux, uy = pos[u]
            vx, vy = pos[v]
            dx = ux - vx
            dy = (uy - vy) * 2.0
            dist = math.hypot(dx, dy)
            if dist < 1e-4:
                continue

            att_force = (dist * dist) / k
            fx = (dx / dist) * att_force
            fy = (dy / dist) * att_force / 2.0

            disp[u][0] -= fx
            disp[u][1] -= fy
            disp[v][0] += fx
            disp[v][1] += fy

        # 3. Apply displacement capped by current temperature schedule
        for u in nodes:
            dx, dy = disp[u]
            d_len = math.hypot(dx, dy * 2.0)
            if d_len > 0:
                scale = min(d_len, temp) / d_len
                pos[u][0] += dx * scale
                pos[u][1] += dy * scale

            # Clamp to canvas boundaries
            pos[u][0] = max(margin_x, min(width - margin_x, pos[u][0]))
            pos[u][1] = max(margin_y, min(height - margin_y, pos[u][1]))

        # Simulated annealing cooling schedule
        temp = initial_temp * (1.0 - (step + 1) / iterations)

    return {node: (round(pos[node][0], 2), round(pos[node][1], 2)) for node in nodes}

def draw_line(canvas, x0, y0, x1, y1, char="."):
    """Draws a line on an ASCII grid using Bresenham's line algorithm."""
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if 0 <= y0 < len(canvas) and 0 <= x0 < len(canvas[0]):
            if canvas[y0][x0] == " ":
                canvas[y0][x0] = char
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy

def render_ascii(nodes, edges, positions, width=64, height=28):
    """Renders graph nodes and edges into an ASCII art canvas."""
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    int_pos = {u: (int(round(positions[u][0])), int(round(positions[u][1]))) for u in nodes}

    # Render edge links first
    for u, v in edges:
        if u in int_pos and v in int_pos:
            x0, y0 = int_pos[u]
            x1, y1 = int_pos[v]
            draw_line(canvas, x0, y0, x1, y1, char=".")

    # Render node labels on top
    for u in nodes:
        x, y = int_pos[u]
        label = f"[{u}]"
        start_x = max(0, x - len(label) // 2)
        for idx, ch in enumerate(label):
            px = start_x + idx
            if 0 <= px < width and 0 <= y < height:
                canvas[y][px] = ch

    border = "+" + "-" * width + "+"
    lines = [border] + ["|" + "".join(row) + "|" for row in canvas] + [border]
    return "\n".join(lines)

def main():
    # The Petersen Graph: 10 vertices, 15 edges
    nodes = [str(i) for i in range(10)]
    edges = [
        # Outer pentagon
        ("0", "1"), ("1", "2"), ("2", "3"), ("3", "4"), ("4", "0"),
        # Inner star
        ("5", "7"), ("7", "9"), ("9", "6"), ("6", "8"), ("8", "5"),
        # Connecting spokes
        ("0", "5"), ("1", "6"), ("2", "7"), ("3", "8"), ("4", "9"),
    ]

    print("=" * 66)
    print(" Fruchterman-Reingold Force-Directed Graph Layout (Petersen Graph)")
    print("=" * 66)

    positions = fruchterman_reingold(nodes, edges, width=62, height=24, iterations=120, seed=17)

    print("\nComputed 2D Coordinates (Viewport: 62x24):")
    for u in sorted(nodes, key=int):
        px, py = positions[u]
        print(f"  Node [{u}]: (x={px:5.1f}, y={py:5.1f})")

    print("\nRendered ASCII Graph Topology:")
    canvas_str = render_ascii(nodes, edges, positions, width=62, height=24)
    print(canvas_str)

if __name__ == "__main__":
    main()
