"""Vietoris-Rips Persistent Homology Engine in pure Python.

Computes topological persistence (H0 connected components and H1 1-cycles)
from point cloud data using Vietoris-Rips filtration and Z2 boundary reduction.
"""

import math
import random
from collections import namedtuple

Simplex = namedtuple("Simplex", ["dim", "filtration", "vertices"])


def euclidean_dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


class VietorisRipsPersistence:
    """Extracts persistent homology groups H0 and H1 over a point cloud."""

    def __init__(self, max_dimension=1):
        self.max_dimension = max_dimension

    def fit(self, points):
        n = len(points)
        dist_matrix = [[euclidean_dist(points[i], points[j]) for j in range(n)] for i in range(n)]

        # 1. Construct simplices up to max_dimension + 1
        simplices = []
        # 0-simplices (vertices)
        for i in range(n):
            simplices.append(Simplex(0, 0.0, (i,)))

        # 1-simplices (edges)
        for i in range(n):
            for j in range(i + 1, n):
                simplices.append(Simplex(1, dist_matrix[i][j], (i, j)))

        # 2-simplices (triangles) to detect death of 1-cycles
        if self.max_dimension >= 1:
            for i in range(n):
                for j in range(i + 1, n):
                    for k in range(j + 1, n):
                        d = max(dist_matrix[i][j], dist_matrix[j][k], dist_matrix[i][k])
                        simplices.append(Simplex(2, d, (i, j, k)))

        # Sort simplices by filtration value, then dimension, then vertices
        simplices.sort(key=lambda s: (round(s.filtration, 8), s.dim, s.vertices))
        simplex_to_idx = {s.vertices: idx for idx, s in enumerate(simplices)}

        # 2. Build initial boundary matrix (sets of row indices)
        m = len(simplices)
        boundary = [set() for _ in range(m)]
        for idx, s in enumerate(simplices):
            if s.dim == 1:
                u, v = s.vertices
                boundary[idx] = {simplex_to_idx[(u,)], simplex_to_idx[(v,)]}
            elif s.dim == 2:
                u, v, w = s.vertices
                boundary[idx] = {
                    simplex_to_idx[(u, v)],
                    simplex_to_idx[(v, w)],
                    simplex_to_idx[(u, w)],
                }

        # 3. Standard matrix reduction over GF(2)
        reduced_bnd = [set(b) for b in boundary]
        pivot_col = {}  # lowest row index -> column index
        is_destroyer = [False] * m

        for j in range(m):
            while reduced_bnd[j]:
                low = max(reduced_bnd[j])
                if low in pivot_col:
                    reduced_bnd[j] ^= reduced_bnd[pivot_col[low]]
                else:
                    pivot_col[low] = j
                    is_destroyer[j] = True
                    break

        # 4. Extract birth-death pairs
        intervals = []
        for birth_idx, death_idx in pivot_col.items():
            birth_simplex = simplices[birth_idx]
            death_simplex = simplices[death_idx]
            dim = birth_simplex.dim
            if dim <= self.max_dimension:
                intervals.append((dim, birth_simplex.filtration, death_simplex.filtration))

        for i in range(m):
            if not is_destroyer[i] and i not in pivot_col:
                s = simplices[i]
                if s.dim <= self.max_dimension:
                    intervals.append((s.dim, s.filtration, float("inf")))

        return sorted(intervals, key=lambda x: (x[0], -(x[2] - x[1])))


def render_barcode(intervals, width=32):
    """Prints an ASCII barcode representation of persistent homology intervals."""
    finite = [i for i in intervals if not math.isinf(i[2])]
    max_val = max((i[2] for i in finite), default=1.0) * 1.1

    print(f"{'Dim':<5} {'Birth':<8} {'Death':<8} {'Persistence':<12} Barcode (0 to {max_val:.2f})")
    print("-" * 70)
    for dim, birth, death in intervals:
        pers = "inf" if math.isinf(death) else f"{death - birth:.3f}"
        death_display = "inf" if math.isinf(death) else f"{death:.3f}"
        b_pos = int((birth / max_val) * width)
        if math.isinf(death):
            bar = " " * b_pos + "[" + "=" * (width - b_pos - 1) + ">"
        else:
            d_pos = max(b_pos + 1, int((death / max_val) * width))
            bar = " " * b_pos + "[" + "=" * max(0, d_pos - b_pos - 1) + "]"
        print(f"H{dim:<4} {birth:<8.3f} {death_display:<8} {pers:<12} {bar}")


def sample_circle(n=16, radius=1.0, noise=0.03, seed=42):
    rnd = random.Random(seed)
    points = []
    for i in range(n):
        theta = 2 * math.pi * i / n
        r = radius + rnd.uniform(-noise, noise)
        points.append((r * math.cos(theta), r * math.sin(theta)))
    return points


def sample_disk(n=16, radius=1.0, seed=42):
    rnd = random.Random(seed)
    points = []
    for _ in range(n):
        r = radius * math.sqrt(rnd.random())
        theta = 2 * math.pi * rnd.random()
        points.append((r * math.cos(theta), r * math.sin(theta)))
    return points


def main():
    print("=== Vietoris-Rips Persistent Homology Engine ===\n")

    vr = VietorisRipsPersistence(max_dimension=1)

    print("1. Analyzing Noisy Circle (16 points, r=1.0, has topological 1-hole):")
    circle_pts = sample_circle(n=16, noise=0.05, seed=7)
    circle_intervals = vr.fit(circle_pts)
    # Show essential H0 component and salient H1 features
    filtered_circle = [p for p in circle_intervals if math.isinf(p[2]) or (p[2] - p[1]) > 0.08]
    render_barcode(filtered_circle)

    # Check most prominent H1 cycle
    h1_circle = [p for p in circle_intervals if p[0] == 1]
    max_h1_circle = max(h1_circle, key=lambda x: x[2] - x[1]) if h1_circle else None
    if max_h1_circle:
        print(f"-> Dominant H1 feature lifespan: {max_h1_circle[2] - max_h1_circle[1]:.4f} (strong loop detected)")

    print("\n2. Analyzing Solid Filled Disk (16 points, r=1.0, no true 1-hole):")
    disk_pts = sample_disk(n=16, seed=7)
    disk_intervals = vr.fit(disk_pts)
    filtered_disk = [p for p in disk_intervals if math.isinf(p[2]) or (p[2] - p[1]) > 0.08]
    render_barcode(filtered_disk)

    h1_disk = [p for p in disk_intervals if p[0] == 1]
    max_h1_disk = max(h1_disk, key=lambda x: x[2] - x[1]) if h1_disk else None
    if max_h1_disk:
        print(f"-> Dominant H1 feature lifespan: {max_h1_disk[2] - max_h1_disk[1]:.4f} (transient noise)")


if __name__ == "__main__":
    main()
