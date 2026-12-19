import math
import random
from typing import List, Tuple


class Particle:
    def __init__(self, x: float, y: float, weight: float = 1.0):
        self.x = x
        self.y = y
        self.weight = weight


class ParticleFilter:
    """2D Monte Carlo localization using range-only landmark observations."""

    def __init__(
        self,
        num_particles: int,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        motion_std: float = 1.5,
        sensor_std: float = 2.0,
    ):
        self.n = num_particles
        self.motion_std = motion_std
        self.sensor_std = sensor_std
        self.particles = [
            Particle(
                random.uniform(*x_range),
                random.uniform(*y_range),
                1.0 / num_particles,
            )
            for _ in range(num_particles)
        ]

    def predict(self, dx: float, dy: float) -> None:
        """Propagate particles according to control input plus process noise."""
        for p in self.particles:
            p.x += dx + random.gauss(0.0, self.motion_std)
            p.y += dy + random.gauss(0.0, self.motion_std)

    def update(
        self, landmarks: List[Tuple[float, float]], measurements: List[float]
    ) -> None:
        """Weight particles by Gaussian likelihood of observed landmark ranges."""
        var2 = 2.0 * (self.sensor_std ** 2)
        norm_const = 1.0 / (math.sqrt(2.0 * math.pi) * self.sensor_std)

        for p in self.particles:
            likelihood = 1.0
            for (lx, ly), measured_dist in zip(landmarks, measurements):
                expected_dist = math.hypot(p.x - lx, p.y - ly)
                error = measured_dist - expected_dist
                prob = norm_const * math.exp(-(error ** 2) / var2)
                likelihood *= prob + 1e-12
            p.weight = likelihood

        # Normalize weights
        total_weight = sum(p.weight for p in self.particles)
        if total_weight > 0.0:
            for p in self.particles:
                p.weight /= total_weight
        else:
            # Degenerate recovery: assign uniform weights
            uniform = 1.0 / self.n
            for p in self.particles:
                p.weight = uniform

    def resample(self) -> None:
        """Systematic resampling (low-variance wheel) to eliminate low-weight particles."""
        new_particles = []
        step = 1.0 / self.n
        r = random.uniform(0.0, step)
        cumulative = self.particles[0].weight
        i = 0

        for m in range(self.n):
            u = r + m * step
            while u > cumulative and i < self.n - 1:
                i += 1
                cumulative += self.particles[i].weight
            new_particles.append(Particle(self.particles[i].x, self.particles[i].y, 1.0 / self.n))

        self.particles = new_particles

    def estimate(self) -> Tuple[float, float, float]:
        """Return estimated (mean_x, mean_y, std_deviation)."""
        mx = sum(p.x * p.weight for p in self.particles)
        my = sum(p.y * p.weight for p in self.particles)
        variance = sum(
            p.weight * ((p.x - mx) ** 2 + (p.y - my) ** 2) for p in self.particles
        )
        return mx, my, math.sqrt(max(0.0, variance))


def run_simulation(seed: int = 42) -> None:
    random.seed(seed)

    # Fixed beacon positions
    landmarks = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    sensor_noise_sigma = 1.5
    odometry_noise_sigma = 1.8

    # Ground-truth circular waypoint trajectory
    steps = 15
    center_x, center_y, radius = 50.0, 50.0, 30.0
    angles = [2.0 * math.pi * k / steps for k in range(steps)]
    true_path = [(center_x + radius * math.cos(a), center_y + radius * math.sin(a)) for a in angles]

    pf = ParticleFilter(
        num_particles=400,
        x_range=(20.0, 80.0),
        y_range=(20.0, 80.0),
        motion_std=odometry_noise_sigma,
        sensor_std=sensor_noise_sigma,
    )

    # Dead reckoning tracker without sensor updates
    odom_x, odom_y = true_path[0]
    odom_errors = []
    pf_errors = []

    print("=== Monte Carlo Localization (Particle Filter) Demo ===")
    print(f"Beacons: {landmarks}")
    print(f"Particles: {pf.n} | Motion noise sigma: {odometry_noise_sigma} | Sensor noise sigma: {sensor_noise_sigma}\n")
    print(f"{'Step':>4} | {'True (x,y)':>14} | {'Odom Err':>8} | {'PF Est (x,y)':>16} | {'PF Err':>6} | {'Spread':>6}")
    print("-" * 68)

    for t in range(steps):
        curr_x, curr_y = true_path[t]

        if t > 0:
            prev_x, prev_y = true_path[t - 1]
            true_dx = curr_x - prev_x
            true_dy = curr_y - prev_y

            # Noisy odometry input
            noisy_dx = true_dx + random.gauss(0.0, odometry_noise_sigma)
            noisy_dy = true_dy + random.gauss(0.0, odometry_noise_sigma)
            odom_x += noisy_dx
            odom_y += noisy_dy

            # Particle filter prediction
            pf.predict(noisy_dx, noisy_dy)

        # Simulated landmark range sensor with additive noise
        ranges = [
            math.hypot(curr_x - lx, curr_y - ly) + random.gauss(0.0, sensor_noise_sigma)
            for lx, ly in landmarks
        ]

        # Measurement correction and resampling
        pf.update(landmarks, ranges)
        pf.resample()

        est_x, est_y, spread = pf.estimate()
        odom_err = math.hypot(odom_x - curr_x, odom_y - curr_y)
        pf_err = math.hypot(est_x - curr_x, est_y - curr_y)

        odom_errors.append(odom_err)
        pf_errors.append(pf_err)

        print(
            f"{t:>4} | ({curr_x:5.1f}, {curr_y:5.1f}) | {odom_err:7.2f}m | "
            f"({est_x:5.1f}, {est_y:5.1f})    | {pf_err:5.2f}m | {spread:5.2f}m"
        )

    mean_odom_rmse = math.sqrt(sum(e ** 2 for e in odom_errors) / steps)
    mean_pf_rmse = math.sqrt(sum(e ** 2 for e in pf_errors) / steps)
    print("-" * 68)
    print(f"Final Dead Reckoning RMSE : {mean_odom_rmse:.2f} m")
    print(f"Final Particle Filter RMSE: {mean_pf_rmse:.2f} m")
    improvement = (1.0 - mean_pf_rmse / mean_odom_rmse) * 100
    print(f"Drift Error Reduction     : {improvement:.1f}%")


if __name__ == "__main__":
    run_simulation()
