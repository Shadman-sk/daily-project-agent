"""Haar Wavelet Multi-Level Decomposition and Denoising."""

import math
import random

SQRT2 = math.sqrt(2.0)


def dwt_step(signal: list[float]) -> tuple[list[float], list[float]]:
    """Single-level orthogonal 1D Haar discrete wavelet transform."""
    n = len(signal)
    approx = [(signal[2 * i] + signal[2 * i + 1]) / SQRT2 for i in range(n // 2)]
    detail = [(signal[2 * i] - signal[2 * i + 1]) / SQRT2 for i in range(n // 2)]
    return approx, detail


def idwt_step(approx: list[float], detail: list[float]) -> list[float]:
    """Single-level inverse 1D Haar discrete wavelet transform."""
    n = len(approx)
    reconstructed = [0.0] * (2 * n)
    for i in range(n):
        reconstructed[2 * i] = (approx[i] + detail[i]) / SQRT2
        reconstructed[2 * i + 1] = (approx[i] - detail[i]) / SQRT2
    return reconstructed


def wavedec(signal: list[float], level: int) -> list[list[float]]:
    """Decompose signal into [cA_L, cD_L, cD_{L-1}, ..., cD_1]."""
    coeffs = []
    current = list(signal)
    for _ in range(level):
        approx, detail = dwt_step(current)
        coeffs.append(detail)
        current = approx
    coeffs.append(current)
    coeffs.reverse()  # [cA_level, cD_level, ..., cD_1]
    return coeffs


def waverec(coeffs: list[list[float]]) -> list[float]:
    """Reconstruct signal from multi-level wavelet coefficients."""
    current = coeffs[0]
    for detail in coeffs[1:]:
        current = idwt_step(current, detail)
    return current


def soft_threshold(x: float, threshold: float) -> float:
    """Soft thresholding operator: sign(x) * max(0, |x| - T)."""
    if abs(x) <= threshold:
        return 0.0
    return math.copysign(abs(x) - threshold, x)


def denoise_signal(
    signal: list[float], level: int = 3, threshold: float | None = None
) -> tuple[list[float], float]:
    """Denoise signal using VisuShrink universal soft-thresholding."""
    n = len(signal)
    coeffs = wavedec(signal, level)
    # Robust noise estimation using Median Absolute Deviation on finest detail (cD_1)
    finest_detail = coeffs[-1]
    sorted_abs = sorted(abs(x) for x in finest_detail)
    mid = len(sorted_abs) // 2
    mad = (
        (sorted_abs[mid] + sorted_abs[~mid]) / 2.0
        if len(sorted_abs) % 2 == 0
        else sorted_abs[mid]
    )
    sigma = mad / 0.6745 if mad > 1e-9 else 1.0

    # Universal VisuShrink threshold: sigma * sqrt(2 * ln(N))
    lam = threshold if threshold is not None else sigma * math.sqrt(2.0 * math.log(n))

    # Apply soft-thresholding to all detail coefficients (cD_level ... cD_1)
    denoised_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        denoised_coeffs.append([soft_threshold(c, lam) for c in detail])

    return waverec(denoised_coeffs), lam


def moving_average(signal: list[float], window: int = 5) -> list[float]:
    """Simple moving average filter for baseline comparison."""
    n = len(signal)
    half = window // 2
    result = []
    for i in range(n):
        low = max(0, i - half)
        high = min(n, i + half + 1)
        result.append(sum(signal[low:high]) / (high - low))
    return result


def ascii_sparkline(values: list[float], width: int = 40) -> str:
    """Render a compact visual sparkline of series values."""
    chars = " ▁▂▃▄▅▆▇█"
    sampled = [values[int(i * len(values) / width)] for i in range(width)]
    lo, hi = min(sampled), max(sampled)
    span = (hi - lo) if (hi - lo) > 1e-9 else 1.0
    return "".join(chars[min(7, int(7 * (v - lo) / span))] for v in sampled)


def main() -> None:
    random.seed(42)
    # Generate clean piecewise step signal (length 128 = 2^7)
    n = 128
    clean = []
    for i in range(n):
        if i < 32:
            clean.append(1.0)
        elif i < 64:
            clean.append(3.5)
        elif i < 96:
            clean.append(0.5)
        else:
            clean.append(2.0)

    # Corrupt with additive Gaussian noise (sigma = 0.5)
    noise_std = 0.5
    noisy = [v + random.gauss(0.0, noise_std) for v in clean]

    # Wavelet Denoising (4 levels)
    level = 4
    denoised_wv, lam = denoise_signal(noisy, level=level)

    # Baseline: Moving average filter (window 5)
    denoised_ma = moving_average(noisy, window=5)

    def rmse(a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))

    print("=== Haar Wavelet Multi-Level Denoising Demo ===")
    print(f"Signal Length: {n} points | Wavelet Levels: {level}")
    print(f"Estimated Threshold (VisuShrink lambda): {lam:.4f}\n")

    print("Visual Profiles (sparkline):")
    print(f"Clean:     [{ascii_sparkline(clean)}]")
    print(f"Noisy:     [{ascii_sparkline(noisy)}]")
    print(f"Wavelet:   [{ascii_sparkline(denoised_wv)}]")
    print(f"MovAvg(5): [{ascii_sparkline(denoised_ma)}]\n")

    print("Root Mean Squared Error (RMSE vs Clean):")
    print(f"  Noisy input:      {rmse(noisy, clean):.4f}")
    print(f"  Moving Average:   {rmse(denoised_ma, clean):.4f}")
    print(f"  Wavelet Denoised: {rmse(denoised_wv, clean):.4f}")

    # Edge preservation inspection at sharp jump (index 30-34, 1.0 -> 3.5)
    print("\nEdge Preservation Check (jump from 1.0 to 3.5 at index 32):")
    print(f"{'Idx':>4} | {'Clean':>6} | {'Noisy':>6} | {'Wavelet':>8} | {'MovAvg':>8}")
    print("-" * 42)
    for i in range(30, 35):
        print(
            f"{i:>4} | {clean[i]:>6.2f} | {noisy[i]:>6.2f} | "
            f"{denoised_wv[i]:>8.2f} | {denoised_ma[i]:>8.2f}"
        )


if __name__ == "__main__":
    main()
