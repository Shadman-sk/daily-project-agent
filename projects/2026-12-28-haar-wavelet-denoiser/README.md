# Haar Wavelet Multi-Level Decomposition and Denoising

A zero-dependency Python implementation of the 1D Discrete Wavelet Transform (DWT), multi-level wavelet pyramid decomposition, and edge-preserving signal denoising via Donoho-Johnstone VisuShrink soft-thresholding.

## Why Wavelets?

Traditional linear low-pass filters (such as moving averages or Gaussian smoothers) blur sharp transitions and edges while suppressing noise. Wavelet transforms decompose a signal into localized approximation and detail coefficients across multiple octaves.

Because step edges and transients are localized in time and frequency, their energy is concentrated in a few high-magnitude detail coefficients. By estimating the noise variance via the Median Absolute Deviation (MAD) of the finest detail level and soft-thresholding detail coefficients, noise is effectively removed while preserving sharp edges.

## Features

- **Orthonormal Haar DWT & IDWT**: Exact energy-preserving forward and inverse transforms scaled by $1 / \sqrt{2}$.
- **Multi-Level Pyramid Decomposition**: `wavedec` and `waverec` supporting arbitrary dyadic levels.
- **Robust Noise Estimation**: Median Absolute Deviation (MAD) of finest wavelet coefficients ($cD_1$) for un-biased standard deviation estimation $\hat{\sigma} = \text{MAD} / 0.6745$.
- **VisuShrink Universal Thresholding**: Soft-thresholding with $\lambda = \hat{\sigma} \sqrt{2 \ln N}$.
- **Edge-Preservation Demo**: Comparison against a moving average baseline on a noisy piecewise-constant step signal.

## Running the Project

No external packages or dependencies are required. Run directly with Python 3.10+:

```bash
python main.py
```

## Example Output

```text
=== Haar Wavelet Multi-Level Denoising Demo ===
Signal Length: 128 points | Wavelet Levels: 4
Estimated Threshold (VisuShrink lambda): 1.5492

Visual Profiles (sparkline):
Clean:     [         ██████████          ▄▄▄▄▄▄▄▄▄▄]
Noisy:     [ ▂ ▂ ▂   ██████████ ▂        ▄▄▄▄▄▄▄▄▄▄]
Wavelet:   [         ██████████          ▄▄▄▄▄▄▄▄▄▄]
MovAvg(5): [   ▂▂▃▄▅▆███████████▇▆▅▄▃▂   ▄▄▄▄▄▄▄▄▄▄]

Root Mean Squared Error (RMSE vs Clean):
  Noisy input:      0.4722
  Moving Average:   0.3113
  Wavelet Denoised: 0.1772

Edge Preservation Check (jump from 1.0 to 3.5 at index 32):
 Idx |  Clean |  Noisy |  Wavelet |   MovAvg
------------------------------------------
  30 |   1.00 |   0.94 |     0.97 |     1.02
  31 |   1.00 |   0.98 |     0.97 |     1.65
  32 |   3.50 |   3.67 |     3.43 |     2.34
  33 |   3.50 |   3.68 |     3.43 |     3.08
  34 |   3.50 |   3.38 |     3.49 |     3.53
```

Notice how the moving average smears the transition over indices 31-33 (blurring the step edge), whereas the Haar wavelet retains the sharp jump at index 32 with minimal overshoot.