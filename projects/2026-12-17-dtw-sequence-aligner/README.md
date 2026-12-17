# Dynamic Time Warping (DTW) Sequence Aligner

A zero-dependency Python implementation of **Dynamic Time Warping (DTW)** for comparing, aligning, and searching time-series signals with variable timing, phase shifts, and temporal distortions.

## What It Does

- **Constrained DTW Alignment (`dtw_align`)**: Aligns two series with a Sakoe-Chiba band window constraint, lowering complexity from $O(N \times M)$ to $O(N \times W)$.
- **Path Reconstruction**: Backtracks through cumulative cost matrix to uncover corresponding timestep mappings.
- **Subsequence DTW (`subsequence_dtw`)**: Scans a long streaming sequence to pinpoint the optimal start and end bounds of a target waveform signature.

## How to Run

```bash
python main.py
```

## Example Output

```text
=== Dynamic Time Warping (DTW) Demonstration ===

Sequence 1 (len=9): [0.0, 0.39, 0.72, 0.93, 1.0, 0.91, 0.67, 0.33, 0.0]
Sequence 2 (len=10): [0.05, 0.24, 0.51, 0.81, 0.99, 1.04, 0.86, 0.6, 0.35, 0.16]

DTW Cumulative Distance: 0.7000
Warping Path Steps    : 11
Warping Link Sample (Index S1 <-> Index S2, S1_val ~ S2_val):
  [ 0]  0.00  <--->  [ 0]  0.05
  [ 1]  0.39  <--->  [ 1]  0.24
  [ 2]  0.72  <--->  [ 2]  0.51
  [ 3]  0.93  <--->  [ 3]  0.81
  [ 4]  1.00  <--->  [ 4]  0.99
  [ 5]  0.91  <--->  [ 6]  0.86
  [ 6]  0.67  <--->  [ 7]  0.60
  [ 7]  0.33  <--->  [ 8]  0.35
  [ 8]  0.00  <--->  [ 9]  0.16

--- Subsequence Search ---
Query Signature : [0.1, 0.8, 1.0, 0.7, 0.1]
Telemetry Stream: [0.05, 0.02, 0.08, 0.12, 0.79, 1.02, 0.71, 0.09, 0.04, 0.01, 0.03, 0.06]
Found match at indices [3:8] -> [0.12, 0.79, 1.02, 0.71, 0.09]
Match Cost: 0.0600
```
