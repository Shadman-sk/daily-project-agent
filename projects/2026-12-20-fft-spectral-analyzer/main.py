import math
import cmath
import random
from typing import List, Tuple, Dict

def fft(x: List[complex]) -> List[complex]:
    """Compute Radix-2 Cooley-Tukey Fast Fourier Transform."""
    n = len(x)
    if n <= 1:
        return x
    # Enforce power of 2
    if n & (n - 1) != 0:
        next_pow2 = 1 << (n - 1).bit_length()
        x = x + [0j] * (next_pow2 - n)
        n = next_pow2

    even = fft(x[0::2])
    odd = fft(x[1::2])
    factor = [cmath.exp(-2j * math.pi * k / n) * odd[k] for k in range(n // 2)]
    return [even[k] + factor[k] for k in range(n // 2)] + \
           [even[k] - factor[k] for k in range(n // 2)]

def ifft(X: List[complex]) -> List[complex]:
    """Compute Inverse Fast Fourier Transform."""
    n = len(X)
    # Conjugate input, apply forward FFT, conjugate and scale output
    conjugated = [val.conjugate() for val in X]
    transformed = fft(conjugated)
    return [val.conjugate() / n for val in transformed]

def compute_spectrum(signal: List[float], sample_rate: int) -> Tuple[List[float], List[float]]:
    """Compute positive frequency bins and normalized magnitude spectrum."""
    n = len(signal)
    # Pad to power of 2
    padded_len = 1 << (n - 1).bit_length()
    x_complex = [complex(s, 0.0) for s in signal] + [0j] * (padded_len - n)
    X = fft(x_complex)
    
    half = padded_len // 2
    freqs = [k * sample_rate / padded_len for k in range(half)]
    # Magnitude normalized (single-sided spectrum scaling)
    magnitudes = [(abs(X[k]) * 2.0 / n) for k in range(half)]
    magnitudes[0] /= 2.0  # DC component is not doubled
    return freqs, magnitudes

def find_spectral_peaks(freqs: List[float], magnitudes: List[float], threshold_rel: float = 0.2) -> List[Dict[str, float]]:
    """Identify prominent frequency peaks above threshold."""
    if not magnitudes:
        return []
    max_mag = max(magnitudes)
    cutoff = max_mag * threshold_rel
    peaks = []
    for i in range(1, len(magnitudes) - 1):
        if magnitudes[i] > magnitudes[i - 1] and magnitudes[i] > magnitudes[i + 1]:
            if magnitudes[i] >= cutoff:
                peaks.append({"freq_hz": round(freqs[i], 2), "magnitude": round(magnitudes[i], 3)})
    peaks.sort(key=lambda p: p["magnitude"], reverse=True)
    return peaks

def render_ascii_spectrum(freqs: List[float], magnitudes: List[float], max_freq: float = 80.0, width: int = 35) -> str:
    """Render terminal ASCII bar chart of the frequency spectrum."""
    lines = []
    max_mag = max(magnitudes) if magnitudes else 1.0
    for f, m in zip(freqs, magnitudes):
        if f > max_freq:
            break
        bar_len = int((m / max_mag) * width)
        bar = "█" * bar_len
        lines.append(f"{f:5.1f} Hz | {bar:<{width}} ({m:5.2f})")
    return "\n".join(lines)

def main():
    print("=" * 60)
    print("Cooley-Tukey Fast Fourier Transform (FFT) Spectral Analyzer")
    print("=" * 60)

    # Generate composite test signal: 12 Hz, 32 Hz, and 60 Hz tones with noise
    sample_rate = 256  # Hz
    duration = 1.0     # seconds
    n_samples = int(sample_rate * duration)
    times = [i / sample_rate for i in range(n_samples)]

    random.seed(42)
    pure_signal = [
        2.5 * math.sin(2 * math.pi * 12.0 * t) +   # 12 Hz tone (amp 2.5)
        1.2 * math.cos(2 * math.pi * 32.0 * t) +   # 32 Hz tone (amp 1.2)
        0.6 * math.sin(2 * math.pi * 60.0 * t)     # 60 Hz tone (amp 0.6)
        for t in times
    ]
    # Add white Gaussian noise
    noisy_signal = [s + random.gauss(0, 0.25) for s in pure_signal]

    print(f"Signal: {n_samples} samples @ {sample_rate} Hz (duration: {duration}s)")
    print("Components: 12.0 Hz (amp 2.5), 32.0 Hz (amp 1.2), 60.0 Hz (amp 0.6) + Noise\n")

    # 1. Forward FFT & Spectrum Analysis
    freqs, magnitudes = compute_spectrum(noisy_signal, sample_rate)
    peaks = find_spectral_peaks(freqs, magnitudes, threshold_rel=0.15)

    print("Detected Spectral Peaks:")
    for rank, p in enumerate(peaks, 1):
        print(f"  #{rank}: {p['freq_hz']} Hz -> Estimated Amplitude: {p['magnitude']}")

    print("\nMagnitude Spectrum (0 - 75 Hz):")
    print(render_ascii_spectrum(freqs, magnitudes, max_freq=75.0))

    # 2. Inverse FFT round-trip check
    complex_in = [complex(s, 0.0) for s in pure_signal]
    reconstructed = ifft(fft(complex_in))
    reconstruction_err = max(abs(complex_in[i] - reconstructed[i]) for i in range(len(pure_signal)))
    print(f"\nFFT -> IFFT Round-trip Max Reconstruction Error: {reconstruction_err:.2e}")
    print("=" * 60)

if __name__ == "__main__":
    main()
