import math
import random
from typing import List, Tuple

Point = Tuple[float, float]


def rotate_and_translate(p: Point, cos_t: float, sin_t: float, tx: float, ty: float) -> Point:
    """Applies 2D rotation and translation to a point."""
    x, y = p
    return (cos_t * x - sin_t * y + tx, sin_t * x + cos_t * y + ty)


def nearest_neighbor(p: Point, targets: List[Point]) -> Tuple[Point, float]:
    """Finds the closest target point and squared Euclidean distance."""
    best_pt = targets[0]
    best_dist_sq = float("inf")
    px, py = p
    for tx, ty in targets:
        d2 = (px - tx) ** 2 + (py - ty) ** 2
        if d2 < best_dist_sq:
            best_dist_sq = d2
            best_pt = (tx, ty)
    return best_pt, best_dist_sq


def estimate_rigid_transform(source: List[Point], target: List[Point]) -> Tuple[float, float, float]:
    """Closed-form 2D optimal rotation (theta) and translation (tx, ty) between paired points."""
    n = len(source)
    mean_sx = sum(p[0] for p in source) / n
    mean_sy = sum(p[1] for p in source) / n
    mean_tx = sum(p[0] for p in target) / n
    mean_ty = sum(p[1] for p in target) / n

    # Cross-covariance components
    a, b = 0.0, 0.0
    for (sx, sy), (tx, ty) in zip(source, target):
        dx_s, dy_s = sx - mean_sx, sy - mean_sy
        dx_t, dy_t = tx - mean_tx, ty - mean_ty
        a += dx_t * dx_s + dy_t * dy_s
        b += dy_t * dx_s - dx_t * dy_s

    theta = math.atan2(b, a)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    tx = mean_tx - (cos_t * mean_sx - sin_t * mean_sy)
    ty = mean_ty - (sin_t * mean_sx + cos_t * mean_sy)
    return theta, tx, ty


def icp_register(
    source: List[Point], target: List[Point], max_iters: int = 50, tol: float = 1e-6
) -> dict:
    """Iterative Closest Point algorithm aligning source cloud to target cloud."""
    current = list(source)
    total_theta = 0.0
    total_tx = 0.0
    total_ty = 0.0
    prev_mse = float("inf")

    for it in range(1, max_iters + 1):
        matched_target = []
        total_sq_dist = 0.0
        for p in current:
            q, d2 = nearest_neighbor(p, target)
            matched_target.append(q)
            total_sq_dist += d2

        mse = total_sq_dist / len(current)
        d_theta, d_tx, d_ty = estimate_rigid_transform(current, matched_target)

        # Update transformed points
        cos_d, sin_d = math.cos(d_theta), math.sin(d_theta)
        current = [rotate_and_translate(p, cos_d, sin_d, d_tx, d_ty) for p in current]

        # Accumulate composite transformation
        cos_tot = math.cos(total_theta)
        sin_tot = math.sin(total_theta)
        total_theta += d_theta
        total_tx = cos_d * total_tx - sin_d * total_ty + d_tx
        total_ty = sin_d * total_tx + cos_d * total_ty + d_ty

        if abs(prev_mse - mse) < tol:
            return {"iterations": it, "mse": mse, "theta_deg": math.degrees(total_theta), "translation": (total_tx, total_ty), "aligned": current}
        prev_mse = mse

    return {"iterations": max_iters, "mse": prev_mse, "theta_deg": math.degrees(total_theta), "translation": (total_tx, total_ty), "aligned": current}


def main():
    random.seed(42)
    # Generate base target geometry: an asymmetric L-bracket shape
    target_cloud: List[Point] = []
    for i in range(25):  # horizontal arm
        target_cloud.append((i * 0.4, 0.0 + random.gauss(0, 0.02)))
    for j in range(1, 16):  # vertical arm
        target_cloud.append((0.0 + random.gauss(0, 0.02), j * 0.4))

    # Ground-truth transformation: rotate by +28.5 deg, translate by (+3.2, -1.8)
    true_deg = 28.5
    true_rad = math.radians(true_deg)
    true_tx, true_ty = 3.2, -1.8
    cos_gt, sin_gt = math.cos(true_rad), math.sin(true_rad)

    # Unaligned source cloud created by perturbing target under true transform + noise
    source_cloud = [
        rotate_and_translate(pt, cos_gt, sin_gt, true_tx, true_ty)
        for pt in target_cloud
    ]
    # Add noise & shuffle order to test correspondence-agnostic matching
    source_cloud = [(x + random.gauss(0, 0.03), y + random.gauss(0, 0.03)) for x, y in source_cloud]
    random.shuffle(source_cloud)

    print("=" * 60)
    print("2D Iterative Closest Point (ICP) Registration Engine")
    print("=" * 60)
    print(f"Target points: {len(target_cloud)} | Source points: {len(source_cloud)}")
    print(f"Ground-truth misalignment: rot={true_deg:.2f} deg, shift=({true_tx:.2f}, {true_ty:.2f})")

    # Invert relation: ICP recovers transform from source BACK to target
    # Target = R_corr * Source + t_corr
    result = icp_register(source_cloud, target_cloud)

    print(f"Converged in {result['iterations']} iterations")
    print(f"Final Mean Squared Error (MSE): {result['mse']:.6f}")
    print(f"Estimated compensation angle:   {result['theta_deg']:.2f} deg (expected ~{-true_deg:.2f} deg)")
    rec_tx, rec_ty = result['translation']
    print(f"Estimated compensation shift:   ({rec_tx:.2f}, {rec_ty:.2f})")

    # Validate correspondence on aligned cloud
    print("\nSample point alignments (Aligned Source -> Closest Target):")
    for pt in result["aligned"][:5]:
        tgt, d2 = nearest_neighbor(pt, target_cloud)
        print(f"  Aligned ({pt[0]:6.2f}, {pt[1]:6.2f}) -> Target ({tgt[0]:6.2f}, {tgt[1]:6.2f}) [dist={math.sqrt(d2):.4f}]")


if __name__ == "__main__":
    main()
