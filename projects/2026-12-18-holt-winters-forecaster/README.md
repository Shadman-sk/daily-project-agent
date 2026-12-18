# Holt-Winters Exponential Smoothing Forecaster

A zero-dependency, pure-Python implementation of the **Holt-Winters Triple Exponential Smoothing** algorithm with additive trend and seasonality.

## What It Does

- **Additive Triple Smoothing**: Decomposes time series into smoothed level, linear trend, and cyclic seasonal patterns.
- **Automated Parameter Optimization**: Uses grid search over $\alpha$ (level smoothing), $\beta$ (trend smoothing), and $\gamma$ (seasonal smoothing) to minimize in-sample Root Mean Squared Error (RMSE).
- **Interval Forecasting**: Projects future points with expanding 95% confidence bounds reflecting horizon uncertainty.
- **Pure Standard Library**: Runs directly in Python 3.8+ without NumPy or SciPy.

## Mathematical Formulation

For season length $m$:

$$\hat{Y}_{t} = L_{t-1} + T_{t-1} + S_{t-m}$$
$$L_t = \alpha (Y_t - S_{t-m}) + (1 - \alpha)(L_{t-1} + T_{t-1})$$
$$T_t = \beta (L_t - L_{t-1}) + (1 - \beta) T_{t-1}$$
$$S_t = \gamma (Y_t - L_t) + (1 - \gamma) S_{t-m}$$

Forecast at horizon $h$:
$$\hat{Y}_{N+h} = L_N + h \cdot T_N + S_{N+h-m \cdot k}$$

## Running the Demo

```bash
python main.py
```

## Example Output

```text
=== Holt-Winters Exponential Smoothing Forecaster ===

Trained on 28 days of data with 7-day seasonality (weekly cycles).
Optimized Parameters: alpha=0.30, beta=0.10, gamma=0.30
In-sample Residual StdDev: 2.21

Day    | Forecast   | 95% CI Lower | 95% CI Upper | Sparkline visual
--------------------------------------------------------------------
1      | 90.15      | 85.82        | 94.48        | ####################
2      | 85.80      | 81.31        | 90.29        | #################
3      | 81.42      | 76.77        | 86.07        | ###############
4      | 89.04      | 84.23        | 93.85        | ###################
5      | 97.52      | 92.56        | 102.48       | #######################
6      | 113.10     | 107.99       | 118.21       | ###############################
7      | 106.74     | 101.48       | 112.00       | ############################

Forecast completed successfully.
```
