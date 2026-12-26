"""Bowyer-Watson 2D Delaunay Triangulation and Dual Voronoi Generator."""

import math
import random
from collections import Counter

Point = tuple[float, float]
Triangle = tuple[int, int, int]


def circumcircle(p1: Point, p2: Point, p3: Point) -> tuple[float, float, float] | None:
    """Compute circumcenter (ux, uy) and squared radius of triangle p1-p2-p3."""
    ax, ay = p1
    bx, by = p2
    cx, cy = p3
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None  # Collinear points
    ux = ((ax*ax + ay*ay) * (by - cy) + (bx*bx + by*by) * (cy - ay) + (cx*cx + cy*cy) * (ay - by)) / d
    uy = ((ax*ax + ay*ay) * (cx - bx) + (bx*bx + by*by) * (ax - cx) + (cx*cx + cy*cy) * (bx - ax)) / d
    r_sq = (ax - ux) ** 2 + (ay - uy) ** 2
    return ux, uy, r_sq


def delaunay_triangulation(points: list[Point]) -> list[Triangle]:
    """Triangulate a set of 2D points using the Bowyer-Watson incremental algorithm."""
    n = len(points)
    if n < 3:
        return []

    # Determine bounding box for super-triangle
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    mid_x, mid_y = (min_x + max_x) / 2.0, (min_y + max_y) / 2.0

    # Super-triangle vertices enclosing all data points
    pts = list(points)
    pts.append((mid_x - 20.0 * span, mid_y - span))
    pts.append((mid_x, mid_y + 20.0 * span))
    pts.append((mid_x + 20.0 * span, mid_y - span))

    triangles: set[Triangle] = {tuple(sorted((n, n + 1, n + 2)))}

    for i in range(n):
        p = pts[i]
        bad_triangles = []
        for tri in triangles:
            cc = circumcircle(pts[tri[0]], pts[tri[1]], pts[tri[2]])
            if cc is not None:
                ux, uy, r_sq = cc
                dist_sq = (p[0] - ux) ** 2 + (p[1] - uy) ** 2
                if dist_sq < r_sq - 1e-11:
                    bad_triangles.append(tri)

        # Boundary edges of polygonal cavity (edges shared by only one bad triangle)
        edge_counts = Counter()
        for u, v, w in bad_triangles:
            for edge in [(u, v), (v, w), (w, u)]:
                edge_counts[tuple(sorted(edge))] += 1

        boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]

        triangles.difference_update(bad_triangles)
        for u, v in boundary_edges:
            triangles.add(tuple(sorted((u, v, i))))

    # Discard triangles connected to super-triangle vertices
    return sorted([t for t in triangles if all(v < n for v in t)])


def dual_voronoi(points: list[Point], triangles: list[Triangle]) -> dict:
    """Extract Voronoi vertices (circumcenters) and dual ridges between adjacent triangles."""
    centers = {}
    for idx, tri in enumerate(triangles):
        cc = circumcircle(points[tri[0]], points[tri[1]], points[tri[2]])
        centers[idx] = (round(cc[0], 3), round(cc[1], 3)) if cc else None

    # Map edges to triangle indices
    edge_to_tris = {}
    for t_idx, (u, v, w) in enumerate(triangles):
        for e in [tuple(sorted((u, v))), tuple(sorted((v, w))), tuple(sorted((w, u)))]:
            edge_to_tris.setdefault(e, []).append(t_idx)

    ridges = [tuple(tris) for tris in edge_to_tris.values() if len(tris) == 2]
    return {"centers": centers, "ridges": ridges}


def verify_empty_circumcircles(points: list[Point], triangles: list[Triangle]) -> bool:
    """Check the fundamental Delaunay condition: no point lies inside any circumcircle."""
    for tri in triangles:
        cc = circumcircle(points[tri[0]], points[tri[1]], points[tri[2]])
        if cc is None:
            continue
        ux, uy, r_sq = cc
        for p_idx, p in enumerate(points):
            if p_idx in tri:
                continue
            if (p[0] - ux) ** 2 + (p[1] - uy) ** 2 < r_sq - 1e-9:
                return False
    return True


def render_ascii(points: list[Point], width: int = 40, height: int = 12) -> str:
    """Render simple text grid showing point locations."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    grid = [[" " for _ in range(width)] for _ in range(height)]

    for idx, (x, y) in enumerate(points):
        col = int((x - min_x) / (max_x - min_x + 1e-9) * (width - 1))
        row = int((max_y - y) / (max_y - min_y + 1e-9) * (height - 1))
        grid[row][col] = str(idx % 10)
    return "\n".join("|" + "".join(row) + "|" for row in grid)


def main():
    print("=== Bowyer-Watson Delaunay Triangulation Demo ===\n")
    random.seed(42)
    num_points = 8
    points: list[Point] = [(round(random.uniform(2.0, 18.0), 2), round(random.uniform(2.0, 12.0), 2)) for _ in range(num_points)]

    print(f"Point Set (N={num_points}):")
    for i, p in enumerate(points):
        print(f"  P{i}: ({p[0]:.2f}, {p[1]:.2f})")

    print("\nSpatial Layout:")
    print(render_ascii(points))

    triangles = delaunay_triangulation(points)
    print(f"\nGenerated Triangles ({len(triangles)} faces):")
    for i, (u, v, w) in enumerate(triangles):
        cc = circumcircle(points[u], points[v], points[w])
        radius = math.sqrt(cc[2]) if cc else 0.0
        print(f"  T{i}: (P{u}, P{v}, P{w}) | Circumcenter: ({cc[0]:.2f}, {cc[1]:.2f}), Radius: {radius:.2f}")

    # Delaunay condition check
    is_valid = verify_empty_circumcircles(points, triangles)
    print(f"\nEmpty Circumcircle Property Validated: {is_valid}")

    # Dual Voronoi extraction
    voronoi = dual_voronoi(points, triangles)
    print(f"\nDual Voronoi Graph:")
    print(f"  Internal Ridges ({len(voronoi['ridges'])} shared triangle edges):")
    for r in voronoi["ridges"]:
        c1, c2 = voronoi["centers"][r[0]], voronoi["centers"][r[1]]
        print(f"    T{r[0]} {c1} <---> T{r[1]} {c2}")


if __name__ == "__main__":
    main()
