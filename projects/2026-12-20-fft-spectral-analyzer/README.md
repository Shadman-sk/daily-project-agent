# Cooley-Tukey FFT & Spectral Peak Analyzer

A zero-dependency, pure Python implementation of the radix-2 Cooley-Tukey Fast Fourier Transform (FFT) and inverse FFT (IFFT) for frequency domain analysis and spectral peak detection.

## Features

- **Radix-2 Cooley-Tukey FFT**: Recursive $O(N \log N)$ discrete Fourier transform.
- **Inverse FFT**: Numerical reconstruction with near-machine-epsilon precision ($< 10^{-14}$ error).
- **Spectral Analysis**: Automatic single-sided magnitude scaling and dominant frequency peak extraction.
- **ASCII Spectrogram**: Terminal bar chart visualizing power distribution across frequency bins.
- **Pure Python**: Implemented entirely with standard library `math` and `cmath`.

## How to Run

No dependencies required. Run directly with Python 3.8+:

```bash
python main.py
```

## Example Output

```text
============================================================
Cooley-Tukey Fast Fourier Transform (FFT) Spectral Analyzer
============================================================
Signal: 256 samples @ 256 Hz (duration: 1.0s)
Components: 12.0 Hz (amp 2.5), 32.0 Hz (amp 1.2), 60.0 Hz (amp 0.6) + Noise

Detected Spectral Peaks:
  #1: 12.0 Hz -> Estimated Amplitude: 2.535
  #2: 32.0 Hz -> Estimated Amplitude: 1.154
  #3: 60.0 Hz -> Estimated Amplitude: 0.627

Magnitude Spectrum (0 - 75 Hz):
  0.0 Hz |                                     ( 0.05)
  1.0 Hz |                                     ( 0.04)
 ...
 12.0 Hz | ███████████████████████████████████ ( 2.54)
 ...
 32.0 Hz | ███████████████                     ( 1.15)
 ...
 60.0 Hz | ████████                            ( 0.63)

FFT -> IFFT Round-trip Max Reconstruction Error: 1.33e-15
============================================================
```
