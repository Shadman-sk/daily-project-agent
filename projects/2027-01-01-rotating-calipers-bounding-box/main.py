import math
import random
from typing import List, Tuple, Dict

Point = Tuple[float, float]


def cross_2d(o: Point, a: Point, b: Point) -> float:
    """Cross product of OA and OB vectors (positive if O->A->B is counter-clockwise)."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def distance(p1: Point, p2: Point) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def convex_hull(points: List[Point]) -> List[Point]:
    """Compute the convex hull of 2D points using Andrew's Monotone Chain (CCW order)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    lower: List[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross_2d(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)

    upper: List[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross_2d(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)

    return lower[:-1] + upper[:-1]


def minimum_bounding_box(hull: List[Point]) -> Dict:
    """Find the minimum-area oriented bounding box (OBB) using rotating calipers in O(H) time."""
    n = len(hull)
    if n == 0:
        return {}
    if n == 1:
        p = hull[0]
        return {"area": 0.0, "width": 0.0, "height": 0.0, "angle_deg": 0.0, "corners": [p, p, p, p]}
    if n == 2:
        p1, p2 = hull[0], hull[1]
        w = distance(p1, p2)
        angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180
        return {"area": 0.0, "width": w, "height": 0.0, "angle_deg": angle, "corners": [p1, p2, p2, p1]}

    best_area = float("inf")
    best_box: Dict = {}

    k_top = 1
    k_right = 1
    k_left = 1

    for i in range(n):
        p1 = hull[i]
        p2 = hull[(i + 1) % n]
        edge_len = distance(p1, p2)
        if edge_len < 1e-12:
            continue

        # Direction vectors: u along edge, v normal (CCW inward/upward)
        ux, uy = (p2[0] - p1[0]) / edge_len, (p2[1] - p1[1]) / edge_len
        vx, vy = -uy, ux

        def proj_u(idx: int) -> float:
            p = hull[idx % n]
            return (p[0] - p1[0]) * ux + (p[1] - p1[1]) * uy

        def proj_v(idx: int) -> float:
            p = hull[idx % n]
            return (p[0] - p1[0]) * vx + (p[1] - p1[1]) * vy

        # Rotate caliper pointers
        while proj_v(k_top + 1) > proj_v(k_top):
            k_top = (k_top + 1) % n
        while proj_u(k_right + 1) > proj_u(k_right):
            k_right = (k_right + 1) % n
        while proj_u(k_left + 1) < proj_u(k_left):
            k_left = (k_left + 1) % n

        min_u, max_u = proj_u(k_left), proj_u(k_right)
        h = proj_v(k_top)
        w = max_u - min_u
        area = w * h

        if area < best_area:
            best_area = area
            c0 = (p1[0] + min_u * ux, p1[1] + min_u * uy)
            c1 = (p1[0] + max_u * ux, p1[1] + max_u * uy)
            c2 = (c1[0] + h * vx, c1[1] + h * vy)
            c3 = (c0[0] + h * vx, c0[1] + h * vy)
            center = ((c0[0] + c2[0]) / 2.0, (c0[1] + c2[1]) / 2.0)
            angle = math.degrees(math.atan2(uy, ux)) % 180
            best_box = {
                "area": round(area, 4),
                "width": round(max(w, h), 4),
                "height": round(min(w, h), 4),
                "center": (round(center[0], 4), round(center[1], 4)),
                "angle_deg": round(angle, 2),
                "corners": [(round(cx, 4), round(cy, 4)) for cx, cy in (c0, c1, c2, c3)],
            }

    return best_box


def polygon_diameter(hull: List[Point]) -> Tuple[float, Point, Point]:
    """Find the maximum pairwise distance (diameter) of a convex polygon via rotating calipers."""
    n = len(hull)
    if n < 2:
        return 0.0, (0.0, 0.0), (0.0, 0.0)
    k = 1
    max_d, best_pair = 0.0, (hull[0], hull[0])
    for i in range(n):
        p1, p2 = hull[i], hull[(i + 1) % n]
        # Advance opposite point
        while abs(cross_2d(p1, p2, hull[(k + 1) % n])) > abs(cross_2d(p1, p2, hull[k])):
            k = (k + 1) % n
        for p in (hull[i], hull[(i + 1) % n]):
            d = distance(p, hull[k])
            if d > max_d:
                max_d = d
                best_pair = (p, hull[k])
    return round(max_d, 4), best_pair[0], best_pair[1]


def main():
    print("=== Rotating Calipers: Minimum Bounding Box & Polygon Diameter ===\n")
    random.seed(42)

    # Generate points inside a rotated box: center=(10, 15), size=(12.0, 5.0), angle=35 deg
    true_w, true_h, true_angle_deg = 12.0, 5.0, 35.0
    rad = math.radians(true_angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    cx, cy = 10.0, 15.0

    raw_points: List[Point] = []
    for _ in range(150):
        # Uniform samples inside rotated rectangle
        lx = random.uniform(-true_w / 2, true_w / 2)
        ly = random.uniform(-true_h / 2, true_h / 2)
        gx = cx + lx * cos_a - ly * sin_a
        gy = cy + lx * sin_a + ly * cos_a
        raw_points.append((round(gx, 3), round(gy, 3)))

    # Add exact 4 bounding corners to verify exact recovery
    for lx, ly in [(-true_w/2, -true_h/2), (true_w/2, -true_h/2), (true_w/2, true_h/2), (-true_w/2, true_h/2)]:
        raw_points.append((cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a))

    print(f"Sample Point Cloud: {len(raw_points)} points generated.")
    hull = convex_hull(raw_points)
    print(f"Convex Hull Vertices: {len(hull)} points (CCW traversal).")

    obb = minimum_bounding_box(hull)
    diameter, p_a, p_b = polygon_diameter(hull)

    print("\n--- Ground Truth vs Estimated Bounding Box ---")
    print(f"Dimension:  Ground Truth = {true_w:.2f} x {true_h:.2f} | Estimated = {obb['width']} x {obb['height']}")
    print(f"Area:       Ground Truth = {true_w * true_h:.2f}        | Estimated = {obb['area']}")
    print(f"Center:     Ground Truth = ({cx:.2f}, {cy:.2f})    | Estimated = {obb['center']}")
    print(f"Angle:      Ground Truth = {true_angle_deg:.1f}°          | Estimated = {obb['angle_deg']}°")

    print("\n--- Caliper Polygon Diameter ---")
    theoretical_diag = math.hypot(true_w, true_h)
    print(f"Theoretical Max Diagonal: {theoretical_diag:.4f}")
    print(f"Estimated Hull Diameter:  {diameter:.4f} between {p_a} and {p_b}")

    print("\n--- Recovered Bounding Box Corners ---")
    for idx, corner in enumerate(obb["corners"]):
        print(f"  Corner {idx}: ({corner[0]:.3f}, {corner[1]:.3f})")


if __name__ == "__main__":
    main()
