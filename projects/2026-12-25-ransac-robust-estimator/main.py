import math
import random
from typing import List, Tuple, Optional

Point = Tuple[float, float]

def fit_line_least_squares(points: List[Point]) -> Tuple[float, float]:
    """Fits y = m*x + c using ordinary least squares (OLS)."""
    n = len(points)
    if n < 2:
        raise ValueError("Need at least 2 points for OLS.")
    sum_x = sum(p[0] for p in points)
    sum_y = sum(p[1] for p in points)
    sum_xx = sum(p[0] * p[0] for p in points)
    sum_xy = sum(p[0] * p[1] for p in points)
    
    denom = (n * sum_xx - sum_x * sum_x)
    if abs(denom) < 1e-12:
        return 0.0, sum_y / n
    m = (n * sum_xy - sum_x * sum_y) / denom
    c = (sum_y - m * sum_x) / n
    return m, c

def point_line_distance(p: Point, m: float, c: float) -> float:
    """Perpendicular (orthogonal) distance from point (x, y) to line y = m*x + c."""
    x0, y0 = p
    return abs(m * x0 - y0 + c) / math.sqrt(m * m + 1.0)

def ransac_line(
    points: List[Point],
    threshold: float,
    max_iters: int = 150,
    min_inliers_ratio: float = 0.4,
    seed: Optional[int] = None,
) -> Tuple[Tuple[float, float], List[int]]:
    """
    RANSAC algorithm for 2D line fitting.
    Returns ((slope, intercept), inlier_indices).
    """
    rng = random.Random(seed)
    n = len(points)
    if n < 2:
        raise ValueError("Need at least 2 points to run RANSAC.")

    best_inliers: List[int] = []
    best_model: Optional[Tuple[float, float]] = None

    for _ in range(max_iters):
        # Sample 2 distinct points at random
        idx1, idx2 = rng.sample(range(n), 2)
        p1, p2 = points[idx1], points[idx2]
        
        dx = p2[0] - p1[0]
        if abs(dx) < 1e-9:
            continue  # Avoid near-vertical degeneracy
        
        m = (p2[1] - p1[1]) / dx
        c = p1[1] - m * p1[0]

        # Count inliers within perpendicular distance threshold
        current_inliers = [
            i for i, pt in enumerate(points)
            if point_line_distance(pt, m, c) <= threshold
        ]

        if len(current_inliers) > len(best_inliers):
            best_inliers = current_inliers
            best_model = (m, c)

    # Refit model on all collected inliers for maximum accuracy
    min_required = int(n * min_inliers_ratio)
    if len(best_inliers) >= max(2, min_required):
        inlier_points = [points[i] for i in best_inliers]
        refined_m, refined_c = fit_line_least_squares(inlier_points)
        return (refined_m, refined_c), best_inliers
    elif best_model is not None:
        return best_model, best_inliers
    else:
        return fit_line_least_squares(points), list(range(n))

def render_ascii_plot(points: List[Point], inliers: List[int], m_ransac: float, c_ransac: float, width=50, height=18):
    """Renders a terminal scatter plot showing inliers (*), outliers (x), and RANSAC line (=)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    grid = [[" " for _ in range(width)] for _ in range(height)]
    inlier_set = set(inliers)
    
    # Plot fitted line
    for col in range(width):
        x = min_x + (col / (width - 1)) * (max_x - min_x)
        y = m_ransac * x + c_ransac
        if min_y <= y <= max_y:
            row = height - 1 - int(((y - min_y) / (max_y - min_y)) * (height - 1))
            grid[row][col] = "-"

    # Plot points
    for i, (x, y) in enumerate(points):
        col = int(((x - min_x) / (max_x - min_x)) * (width - 1))
        row = height - 1 - int(((y - min_y) / (max_y - min_y)) * (height - 1))
        grid[row][col] = "*" if i in inlier_set else "x"

    print("+" + "-" * width + "+")
    for row in grid:
        print("|" + "".join(row) + "|")
    print("+" + "-" * width + "+")
    print("Legend: [*] Inlier   [x] Outlier   [-] RANSAC Line")

def main():
    rng = random.Random(42)
    true_m, true_c = 2.5, 5.0
    num_inliers = 70
    num_outliers = 30
    total_pts = num_inliers + num_outliers

    # 1. Generate ground truth inliers with Gaussian noise
    points: List[Point] = []
    ground_truth_labels = [1] * num_inliers + [0] * num_outliers
    for _ in range(num_inliers):
        x = rng.uniform(0.0, 10.0)
        y = true_m * x + true_c + rng.gauss(0.0, 0.6)
        points.append((x, y))

    # 2. Add severe outliers (random uniformly across space)
    for _ in range(num_outliers):
        x = rng.uniform(0.0, 10.0)
        y = rng.uniform(-10.0, 45.0)  # Off-trend points
        points.append((x, y))

    # 3. Fit baseline standard OLS
    ols_m, ols_c = fit_line_least_squares(points)

    # 4. Fit RANSAC
    threshold = 1.0  # Perpendicular distance tolerance
    (ransac_m, ransac_c), detected_inliers = ransac_line(
        points, threshold=threshold, max_iters=200, seed=42
    )

    # 5. Evaluate Inlier Classification
    detected_set = set(detected_inliers)
    tp = sum(1 for i in range(num_inliers) if i in detected_set)
    fp = sum(1 for i in range(num_inliers, total_pts) if i in detected_set)
    precision = tp / len(detected_set) if detected_set else 0.0
    recall = tp / num_inliers

    print("=== RANSAC vs Ordinary Least Squares Demo ===")
    print(f"Dataset: {num_inliers} inliers (~70%), {num_outliers} outliers (~30%)")
    print(f"Ground Truth Model : y = {true_m:.3f} * x + {true_c:.3f}")
    print(f"Standard OLS Model : y = {ols_m:.3f} * x + {ols_c:.3f}  (Failed due to leverage)")
    print(f"RANSAC Model       : y = {ransac_m:.3f} * x + {ransac_c:.3f}  (Refit on consensus set)")
    print(f"Inlier Detection   : Precision = {precision:.1%}, Recall = {recall:.1%}")
    print()
    render_ascii_plot(points, detected_inliers, ransac_m, ransac_c)

if __name__ == "__main__":
    main()
