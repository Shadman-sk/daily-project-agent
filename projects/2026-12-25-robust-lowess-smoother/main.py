import math
from typing import List, Tuple


def tricube(u: float) -> float:
    """Tricube weight kernel: (1 - |u|^3)^3 for |u| < 1, else 0."""
    u = abs(u)
    return (1.0 - u**3) ** 3 if u < 1.0 else 0.0


def bisquare(u: float) -> float:
    """Bisquare robustness kernel: (1 - u^2)^2 for |u| < 1, else 0."""
    u = abs(u)
    return (1.0 - u**2) ** 2 if u < 1.0 else 0.0


def median(values: List[float]) -> float:
    """Compute median of a list of floats."""
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return (s[mid] if n % 2 != 0 else (s[mid - 1] + s[mid]) / 2.0)


def _weighted_linear_eval(
    x_vals: List[float],
    y_vals: List[float],
    weights: List[float],
    x0: float
) -> float:
    """Fit a 1D weighted least squares line and evaluate at x0."""
    sum_w = sum(weights)
    if sum_w < 1e-12:
        # Degenerate: fall back to local mean or x0's nearest y
        return y_vals[0]

    sum_wx = sum(w * x for w, x in zip(weights, x_vals))
    sum_wy = sum(w * y for w, y in zip(weights, y_vals))
    x_bar = sum_wx / sum_w
    y_bar = sum_wy / sum_w

    sum_wxx = sum(w * (x - x_bar) ** 2 for w, x in zip(weights, x_vals))
    sum_wxy = sum(w * (x - x_bar) * (y - y_bar) for w, x, y in zip(weights, x_vals, y_vals))

    if sum_wxx < 1e-12:
        return y_bar

    beta_1 = sum_wxy / sum_wxx
    beta_0 = y_bar - beta_1 * x_bar
    return beta_0 + beta_1 * x0


def lowess(
    x: List[float],
    y: List[float],
    span: float = 0.3,
    iterations: int = 2
) -> List[float]:
    """
    Cleveland's LOWESS (Locally Weighted Scatterplot Smoothing).
    
    Args:
        x: Independent variable values (assumed sorted or will be indexed).
        y: Dependent variable values.
        span: Fraction of data points in each local neighborhood (0, 1].
        iterations: Number of robustifying residual downweighting passes.
    Returns:
        List of smoothed y estimates corresponding to input points.
    """
    n = len(x)
    if n != len(y) or n == 0:
        raise ValueError("x and y must have equal positive lengths.")

    k = max(2, min(n, int(math.ceil(span * n))))
    robust_weights = [1.0] * n
    y_est = [0.0] * n

    for it in range(iterations + 1):
        for i in range(n):
            xi = x[i]
            # Distances from current point xi to all other points
            dists = [abs(xi - xj) for xj in x]
            # Determine the distance to the k-th nearest neighbor
            sorted_dists = sorted(dists)
            max_dist = sorted_dists[k - 1]
            if max_dist < 1e-12:
                max_dist = 1e-12

            # Neighborhood weights = tricube(distance / max_dist) * robustness_weight
            weights = [
                tricube(dists[j] / max_dist) * robust_weights[j]
                for j in range(n)
            ]
            y_est[i] = _weighted_linear_eval(x, y, weights, xi)

        if it < iterations:
            # Robustness iteration: downweight large residuals using bisquare kernel
            residuals = [abs(y[i] - y_est[i]) for i in range(n)]
            med_res = median(residuals)
            scale = 6.0 * med_res
            if scale < 1e-12:
                # Perfect fit or all residuals zero; no further downweighting needed
                break
            robust_weights = [bisquare(r / scale) for r in residuals]

    return y_est


def main():
    print("=" * 70)
    print("Robust LOWESS (Locally Weighted Scatterplot Smoothing) Demo")
    print("=" * 70)

    # Generate a nonlinear underlying signal with noise and injected outliers
    n_points = 35
    x_data: List[float] = [i / (n_points - 1) for i in range(n_points)]
    
    # True underlying function: combined sinusoid
    def true_signal(x: float) -> float:
        return math.sin(2.0 * math.pi * x) + 0.5 * math.cos(4.0 * math.pi * x)

    y_true = [true_signal(x) for x in x_data]

    # Add mild deterministic pseudo-random noise
    y_noisy = [
        y_true[i] + 0.12 * math.sin(i * 13.37)
        for i in range(n_points)
    ]

    # Inject 3 severe outlier spikes
    outliers = {7: 2.80, 18: -2.75, 27: 3.10}
    for idx, outlier_val in outliers.items():
        y_noisy[idx] = outlier_val

    # Fit Standard LOWESS (0 robust iterations) vs Robust LOWESS (3 robust iterations)
    span = 0.30
    y_smooth_nonrobust = lowess(x_data, y_noisy, span=span, iterations=0)
    y_smooth_robust = lowess(x_data, y_noisy, span=span, iterations=3)

    # Compute Mean Absolute Error against ground truth
    mae_raw = sum(abs(y_noisy[i] - y_true[i]) for i in range(n_points)) / n_points
    mae_nonrobust = sum(abs(y_smooth_nonrobust[i] - y_true[i]) for i in range(n_points)) / n_points
    mae_robust = sum(abs(y_smooth_robust[i] - y_true[i]) for i in range(n_points)) / n_points

    print(f"Data points: {n_points} | Neighborhood span: {span:.2f} ({int(span * n_points)} neighbors)")
    print(f"Injected outlier indices: {list(outliers.keys())}\n")
    print(f"{'i':>2} | {'x':>5} | {'y_noisy':>7} | {'y_true':>7} | {'LOWESS(raw)':>11} | {'Robust LOWESS':>13} | Outlier")
    print("-" * 70)
    for i in range(0, n_points, 2):  # Display every second row for compact viewing
        flag = "<-- SPIKE" if i in outliers else ""
        print(f"{i:2d} | {x_data[i]:5.2f} | {y_noisy[i]:7.3f} | {y_true[i]:7.3f} | "
              f"{y_smooth_nonrobust[i]:11.3f} | {y_smooth_robust[i]:13.3f} | {flag}")

    print("-" * 70)
    print(f"Mean Absolute Error vs True Signal:")
    print(f"  - Raw (corrupted) points : {mae_raw:.4f}")
    print(f"  - Standard LOWESS (iter=0): {mae_nonrobust:.4f}")
    print(f"  - Robust LOWESS   (iter=3): {mae_robust:.4f}  <-- Outlier-resistant")
    print("=" * 70)


if __name__ == "__main__":
    main()
