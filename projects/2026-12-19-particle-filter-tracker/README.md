# Monte Carlo Localization (Particle Filter) Tracker

A lightweight, dependency-free Python implementation of a 2D Particle Filter (Sequential Monte Carlo) for non-linear robot state estimation and localization from noisy beacons.

## How It Works

1. **Initialization**: Spawns $N$ hypothesis particles uniformly across the workspace bounds.
2. **Predict (Motion Model)**: Propagates each particle using incoming control/odometry vectors perturbed by Gaussian motion noise.
3. **Update (Measurement Model)**: Evaluates the likelihood of noisy distance observations to known fixed landmarks (beacons) using a Gaussian measurement error distribution.
4. **Resampling**: Applies low-variance systematic resampling to duplicate promising state estimates while eliminating divergent particles, preserving sample diversity.
5. **State Estimation**: Computes the minimum-variance state estimate (weighted spatial mean) and spatial uncertainty (standard deviation).

## Running the Project

No external packages required. Run with standard Python 3.8+:

```bash
python main.py
```

## Example Output

```text
=== Monte Carlo Localization (Particle Filter) Demo ===
Beacons: [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
Particles: 400 | Motion noise sigma: 1.8 | Sensor noise sigma: 1.5

Step |     True (x,y) | Odom Err |     PF Est (x,y) | PF Err | Spread
--------------------------------------------------------------------
   0 | ( 80.0,  50.0) |    0.00m | ( 80.0,  49.8)    |  0.18m |  1.42m
   1 | ( 77.4,  62.4) |    1.86m | ( 77.1,  63.3)    |  0.92m |  1.05m
   2 | ( 70.1,  72.9) |    4.32m | ( 70.2,  73.2)    |  0.37m |  0.97m
   3 | ( 59.3,  79.4) |    4.96m | ( 59.4,  79.2)    |  0.22m |  1.10m
   4 | ( 46.9,  80.0) |    6.22m | ( 46.5,  80.2)    |  0.49m |  1.17m
   5 | ( 35.0,  74.3) |    6.34m | ( 34.6,  74.0)    |  0.51m |  1.12m
   6 | ( 25.7,  63.9) |    8.65m | ( 25.3,  63.8)    |  0.42m |  1.21m
   7 | ( 20.6,  50.0) |   10.63m | ( 20.9,  50.3)    |  0.45m |  1.05m
   8 | ( 20.6,  37.6) |   12.87m | ( 20.3,  37.4)    |  0.37m |  1.13m
   9 | ( 25.7,  26.1) |   13.20m | ( 26.1,  25.6)    |  0.59m |  1.15m
  10 | ( 35.0,  17.7) |   14.65m | ( 34.7,  18.0)    |  0.42m |  1.08m
  11 | ( 46.9,  14.0) |   15.42m | ( 47.0,  14.4)    |  0.41m |  1.09m
  12 | ( 59.3,  16.6) |   17.15m | ( 59.5,  16.4)    |  0.31m |  1.14m
  13 | ( 70.1,  25.1) |   17.76m | ( 70.0,  24.8)    |  0.37m |  1.08m
  14 | ( 77.4,  37.6) |   19.24m | ( 77.7,  37.3)    |  0.45m |  1.16m
--------------------------------------------------------------------
Final Dead Reckoning RMSE : 11.96 m
Final Particle Filter RMSE: 0.47 m
Drift Error Reduction     : 96.1%
```
