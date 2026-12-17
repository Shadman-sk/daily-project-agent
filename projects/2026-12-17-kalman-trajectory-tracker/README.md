# Kalman Trajectory Tracker & Dead Reckoning

A lightweight, self-contained 2D constant-velocity Kalman filter for smoothing noisy kinematic trajectories and sustaining trajectory estimation through sensor dropouts via dead reckoning.

## What It Does

- **Kinematic State Estimation:** Tracks 2D Cartesian positions `(x, y)` and hidden velocities `(vx, vy)` simultaneously.
- **Sensor Denoising:** Filters stochastic Gaussian noise using dynamic covariance updates without external scientific dependencies.
- **Signal Dropout Resilience:** Gracefully switches to dead reckoning during signal occlusions (e.g., GPS tunnels or sensor blackouts) using predictive transition equations.
- **Zero External Dependencies:** Implemented using pure Python standard library (`math`, `random`).

## How to Run

Run directly with Python 3.8+:

```bash
python main.py
```

## Example Output

```text
=== 2D Kalman Trajectory Tracker & Dead Reckoning ===

Step  | True (X, Y)        | Observed (X, Y)    | Estimated (X, Y)   | Est Vel (Vx, Vy)   | Status
---------------------------------------------------------------------------------------------------------
0     | (  0.00,   0.00)   | (  0.55,  -0.22)   | (  0.11,  -0.04)   | ( 0.04, -0.02)     | Sensor OK
1     | (  3.00,   2.98)   | (  2.72,   4.55)   | (  1.02,   1.57)   | ( 0.61,  1.03)     | Sensor OK
2     | (  6.00,   5.84)   | (  5.48,   4.90)   | (  2.82,   3.33)   | ( 1.29,  1.48)     | Sensor OK
...
12    | ( 36.00,  10.13)   |       LOST         | ( 35.88,  10.22)   | ( 2.98, -0.68)     | [DROPOUT: DEAD-RECKONING]
13    | ( 39.00,   7.73)   |       LOST         | ( 38.86,   9.54)   | ( 2.98, -0.68)     | [DROPOUT: DEAD-RECKONING]
14    | ( 42.00,   4.97)   |       LOST         | ( 41.84,   8.86)   | ( 2.98, -0.68)     | [DROPOUT: DEAD-RECKONING]
...

--- Tracking Performance ---
Raw Sensor Positional RMSE : 2.951 m
Kalman Filtered RMSE       : 1.487 m (Includes dropout phase)
Root Mean Square Error Drop : +49.6%
Dropout Duration Handled   : 5 consecutive timesteps without diverging.
```
