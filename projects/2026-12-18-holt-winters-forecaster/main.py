"""
Holt-Winters Exponential Smoothing Forecaster (Triple Exponential Smoothing).
Supports additive trend and seasonality, automatic parameter optimization via grid search,
and forecast prediction intervals without external dependencies.
"""

import math
import random
from typing import List, Tuple, Dict


class HoltWinters:
    def __init__(self, season_length: int, alpha: float = None, beta: float = None, gamma: float = None):
        self.m = season_length
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.level = 0.0
        self.trend = 0.0
        self.seasonals: List[float] = []
        self.fitted: List[float] = []
        self.residual_std = 0.0

    def _init_components(self, series: List[float]) -> Tuple[float, float, List[float]]:
        """Initialize level, trend, and seasonal components from the first cycles."""
        m = self.m
        # Initial level is average of the first cycle
        level = sum(series[:m]) / m
        # Initial trend is average per-step increase between cycle 1 and cycle 2
        trend = sum((series[m + i] - series[i]) / m for i in range(m)) / m
        # Initial seasonal indices normalized to sum to zero
        raw_seasonals = [series[i] - level for i in range(m)]
        mean_seasonal = sum(raw_seasonals) / m
        seasonals = [s - mean_seasonal for s in raw_seasonals]
        return level, trend, seasonals

    def _simulate(self, series: List[float], a: float, b: float, g: float) -> Tuple[List[float], float]:
        """Run smoothing on series with given parameters and return (fitted_values, rmse)."""
        m = self.m
        level, trend, seasonals = self._init_components(series)
        season_buf = list(seasonals)
        fitted = []
        sse = 0.0

        for t in range(len(series)):
            y = series[t]
            s_idx = t % m
            # 1-step-ahead prediction
            pred = level + trend + season_buf[s_idx]
            fitted.append(pred)
            sse += (y - pred) ** 2

            # Update equations (additive model)
            prev_level = level
            level = a * (y - season_buf[s_idx]) + (1.0 - a) * (level + trend)
            trend = b * (level - prev_level) + (1.0 - b) * trend
            season_buf[s_idx] = g * (y - level) + (1.0 - g) * season_buf[s_idx]

        rmse = math.sqrt(sse / len(series))
        return fitted, rmse

    def fit(self, series: List[float], grid_steps: int = 5) -> "HoltWinters":
        """Fit smoothing parameters using grid search if not pre-set."""
        if len(series) < 2 * self.m:
            raise ValueError(f"Series length ({len(series)}) must be at least 2*season_length ({2*self.m})")

        # Search best alpha, beta, gamma if any are unspecified
        if any(p is None for p in (self.alpha, self.beta, self.gamma)):
            candidates = [round(i / (grid_steps - 1) * 0.8 + 0.1, 2) for i in range(grid_steps)]
            best_rmse = float("inf")
            best_params = (0.2, 0.1, 0.1)

            for a in candidates:
                for b in candidates:
                    for g in candidates:
                        _, rmse = self._simulate(series, a, b, g)
                        if rmse < best_rmse:
                            best_rmse = rmse
                            best_params = (a, b, g)

            self.alpha, self.beta, self.gamma = best_params

        # Final pass with optimal/specified parameters
        self.fitted, _ = self._simulate(series, self.alpha, self.beta, self.gamma)

        # Calculate final state
        m = self.m
        level, trend, seasonals = self._init_components(series)
        season_buf = list(seasonals)
        residuals = []
        for t, y in enumerate(series):
            s_idx = t % m
            pred = level + trend + season_buf[s_idx]
            residuals.append(y - pred)
            prev_level = level
            level = self.alpha * (y - season_buf[s_idx]) + (1.0 - self.alpha) * (level + trend)
            trend = self.beta * (level - prev_level) + (1.0 - self.beta) * trend
            season_buf[s_idx] = self.gamma * (y - level) + (1.0 - self.gamma) * season_buf[s_idx]

        self.level = level
        self.trend = trend
        self.seasonals = season_buf
        self.residual_std = math.sqrt(sum(r ** 2 for r in residuals) / len(residuals))
        return self

    def forecast(self, steps: int, confidence: float = 0.95) -> List[Dict[str, float]]:
        """Generate out-of-sample forecast with upper and lower prediction bounds."""
        # Approximate z-multiplier for normal distribution
        z = 1.96 if confidence >= 0.95 else 1.645
        forecasts = []
        for h in range(1, steps + 1):
            s_idx = (len(self.fitted) + h - 1) % self.m
            y_hat = self.level + h * self.trend + self.seasonals[s_idx]
            # Forecast variance widens with horizon h
            interval = z * self.residual_std * math.sqrt(1.0 + (h - 1) * 0.08)
            forecasts.append({
                "step": h,
                "forecast": round(y_hat, 2),
                "lower": round(y_hat - interval, 2),
                "upper": round(y_hat + interval, 2)
            })
        return forecasts


def main():
    random.seed(42)
    print("=== Holt-Winters Exponential Smoothing Forecaster ===\n")

    # Generate synthetic weekly pattern (season_length = 7) with upward trend and noise
    season_len = 7
    true_season = [15.0, 10.0, 5.0, 12.0, 20.0, 35.0, 28.0]  # e.g., daily web traffic
    trend_slope = 0.8
    base_level = 50.0
    days = 28  # 4 weeks of observed data

    observed = []
    for t in range(days):
        noise = random.gauss(0, 2.5)
        val = base_level + trend_slope * t + true_season[t % season_len] + noise
        observed.append(round(val, 2))

    print(f"Trained on {days} days of data with {season_len}-day seasonality (weekly cycles).")
    
    model = HoltWinters(season_length=season_len)
    model.fit(observed)

    print(f"Optimized Parameters: alpha={model.alpha:.2f}, beta={model.beta:.2f}, gamma={model.gamma:.2f}")
    print(f"In-sample Residual StdDev: {model.residual_std:.2f}\n")

    # 7-day out-of-sample forecast (next week)
    forecast_horizon = 7
    forecasts = model.forecast(steps=forecast_horizon)

    print(f"{"Day":<6} | {"Forecast":<10} | {"95% CI Lower":<12} | {"95% CI Upper":<12} | {"Sparkline visual":<16}")
    print("-" * 68)
    for f in forecasts:
        # Simple ASCII bar scaled to forecast value
        bar_len = int((f['forecast'] - 50) / 2.0)
        bar = "#" * max(1, bar_len)
        print(f"{f['step']:<6} | {f['forecast']:<10.2f} | {f['lower']:<12.2f} | {f['upper']:<12.2f} | {bar}")

    print("\nForecast completed successfully.")


if __name__ == "__main__":
    main()
