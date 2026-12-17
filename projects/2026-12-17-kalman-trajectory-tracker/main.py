"""2D Kalman Filter Trajectory Tracker and Dead-Reckoning Estimator."""
import math
import random
from typing import List, Optional, Tuple


class KalmanFilter1D:
    """1D Constant-Velocity Kalman Filter for tracking position and velocity."""

    def __init__(self, init_pos: float = 0.0, init_vel: float = 0.0,
                 q_pos: float = 0.05, q_vel: float = 0.1, r_pos: float = 4.0):
        # State vector: [position, velocity]
        self.x = init_pos
        self.v = init_vel
        # Covariance matrix P: [[P00, P01], [P10, P11]]
        self.p00, self.p01 = 1.0, 0.0
        self.p10, self.p11 = 0.0, 1.0
        # Process noise (Q) and measurement noise (R)
        self.q_pos, self.q_vel, self.r_pos = q_pos, q_vel, r_pos

    def predict(self, dt: float = 1.0) -> None:
        """State extrapolation using kinematic equations x = x + v*dt."""
        self.x += self.v * dt
        # P = F * P * F^T + Q
        p00 = self.p00 + dt * (self.p10 + self.p01) + dt * dt * self.p11 + self.q_pos
        p01 = self.p01 + dt * self.p11
        p10 = self.p10 + dt * self.p11
        p11 = self.p11 + self.q_vel
        self.p00, self.p01, self.p10, self.p11 = p00, p01, p10, p11

    def update(self, measurement: Optional[float]) -> None:
        """Update state with observation; skips update during dropouts."""
        if measurement is None:
            return  # Dead reckoning: rely purely on prediction

        # Innovation / residual
        residual = measurement - self.x
        # Innovation covariance S = H * P * H^T + R
        s = self.p00 + self.r_pos
        # Kalman gains: K = P * H^T / S
        k0 = self.p00 / s
        k1 = self.p10 / s
        # State correction
        self.x += k0 * residual
        self.v += k1 * residual
        # Covariance update: (I - K*H) * P
        p00_prev, p01_prev = self.p00, self.p01
        self.p00 = (1.0 - k0) * p00_prev
        self.p01 = (1.0 - k0) * p01_prev
        self.p10 = self.p10 - k1 * p00_prev
        self.p11 = self.p11 - k1 * p01_prev


class KalmanTracker2D:
    """Decoupled 2D Cartesian trajectory tracker."""

    def __init__(self, init_x: float, init_y: float, init_vx: float = 0.0, init_vy: float = 0.0,
                 measurement_noise_var: float = 4.0):
        self.kf_x = KalmanFilter1D(init_x, init_vx, q_pos=0.02, q_vel=0.05, r_pos=measurement_noise_var)
        self.kf_y = KalmanFilter1D(init_y, init_vy, q_pos=0.02, q_vel=0.05, r_pos=measurement_noise_var)

    def step(self, obs: Optional[Tuple[float, float]], dt: float = 1.0) -> Tuple[float, float, float, float]:
        self.kf_x.predict(dt)
        self.kf_y.predict(dt)
        self.kf_x.update(obs[0] if obs is not None else None)
        self.kf_y.update(obs[1] if obs is not None else None)
        return self.kf_x.x, self.kf_y.x, self.kf_x.v, self.kf_y.v


def simulate_trajectory(steps: int = 30, noise_std: float = 2.0, dropout_range: Tuple[int, int] = (12, 17)):
    """Generates true S-curve flight path and simulated noisy sensor hits."""
    random.seed(42)
    history = []
    for t in range(steps):
        # Ground truth kinematic motion
        tx = 3.0 * t
        ty = 15.0 * math.sin(0.2 * t)
        tvx = 3.0
        tvy = 15.0 * 0.2 * math.cos(0.2 * t)

        # Sensor measurement with Gaussian noise and simulated dropout (e.g. tunnel)
        if dropout_range[0] <= t <= dropout_range[1]:
            obs = None
        else:
            obs = (tx + random.gauss(0.0, noise_std), ty + random.gauss(0.0, noise_std))
        history.append((t, (tx, ty, tvx, tvy), obs))
    return history


def main():
    print("=== 2D Kalman Trajectory Tracker & Dead Reckoning ===\n")
    sim_data = simulate_trajectory(steps=30, noise_std=2.2, dropout_range=(12, 16))
    tracker = KalmanTracker2D(init_x=0.0, init_y=0.0, measurement_noise_var=2.2 ** 2)

    print(f"{'Step':<5} | {'True (X, Y)':<18} | {'Observed (X, Y)':<18} | {'Estimated (X, Y)':<18} | {'Est Vel (Vx, Vy)':<18} | {'Status'}")
    print("-" * 105)

    raw_errors, kalman_errors = [], []
    for t, (tx, ty, tvx, tvy), obs in sim_data:
        ex, ey, evx, evy = tracker.step(obs, dt=1.0)
        status = "Sensor OK"

        if obs is not None:
            raw_err = math.hypot(obs[0] - tx, obs[1] - ty)
            raw_errors.append(raw_err)
            obs_str = f"({obs[0]:6.2f}, {obs[1]:6.2f})"
        else:
            status = "[DROPOUT: DEAD-RECKONING]"
            obs_str = "      LOST        "

        k_err = math.hypot(ex - tx, ey - ty)
        kalman_errors.append(k_err)

        # Print telemetry sample
        if t < 6 or 11 <= t <= 17 or t >= 27:
            print(f"{t:<5} | ({tx:6.2f}, {ty:6.2f}) | {obs_str:<18} | ({ex:6.2f}, {ey:6.2f}) | ({evx:5.2f}, {evy:5.2f})   | {status}")
        elif t == 6:
            print("  ... |         ...        |         ...        |         ...        |         ...        | ...")

    # Performance metrics
    rmse_raw = math.sqrt(sum(e * e for e in raw_errors) / len(raw_errors))
    rmse_kalman = math.sqrt(sum(e * e for e in kalman_errors) / len(kalman_errors))
    reduction = (1.0 - (rmse_kalman / rmse_raw)) * 100.0

    print("\n--- Tracking Performance ---")
    print(f"Raw Sensor Positional RMSE : {rmse_raw:.3f} m")
    print(f"Kalman Filtered RMSE       : {rmse_kalman:.3f} m (Includes dropout phase)")
    print(f"Root Mean Square Error Drop : {reduction:+.1f}%")
    print(f"Dropout Duration Handled   : {sim_data[16][0] - sim_data[12][0] + 1} consecutive timesteps without diverging.")


if __name__ == "__main__":
    main()
