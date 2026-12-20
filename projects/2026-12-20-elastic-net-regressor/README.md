# Elastic Net Sparse Regressor (Coordinate Descent)

A lightweight, zero-dependency Python implementation of regularized linear regression (Elastic Net, Lasso, and Ridge) solved using cyclic coordinate descent with the soft-thresholding operator.

## How It Works

Elastic Net minimizes the combined squared loss with both $L_1$ and $L_2$ penalties:
$$\min_{w, b} \frac{1}{2n} \|y - Xw - b\|_2^2 + \alpha \left( \rho \|w\|_1 + \frac{1 - \rho}{2} \|w\|_2^2 \right)$$
where:
- $\alpha$ controls overall regularization magnitude.
- $\rho$ (`l1_ratio`) balances Lasso ($\rho=1$) and Ridge ($\rho=0$).

### Coordinate Descent Algorithm
1. **Centering**: Targets $y$ and features $X$ are centered to analytically fit the intercept without shrinking it.
2. **Coordinate Updates**: Each coefficient $w_j$ is updated iteratively while keeping all other coefficients fixed.
3. **Soft-Thresholding**: The closed-form minimizer uses the soft-thresholding operator:
   $$S(z, \gamma) = \text{sign}(z) \max(|z| - \gamma, 0)$$
   This forces coefficients of non-informative features to become exactly zero, yielding automated feature selection.
4. **Residual Tracking**: Maintains dynamic prediction residuals to perform $O(n)$ updates per feature step.

## Running the Project

No external packages required (pure Python standard library):

```bash
python main.py
```

## Example Output

```text
============================================================
 Elastic Net Sparse Regressor (Cyclic Coordinate Descent)
============================================================
Dataset: 100 train, 20 test, 8 features (3 true, 5 nuisance).
Ground truth intercept: 2.5
Ground truth weights:   [3.5, -2.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0]

Model                  | Test MSE  | Zero Coeffs | Learned Intercept
------------------------------------------------------------
Unregularized (OLS)    | 0.1035    |  0/8        | 2.5137
Lasso (L1=1.0)         | 0.0890    |  5/8        | 2.5244
Ridge (L2=1.0)         | 0.1084    |  0/8        | 2.5222
Elastic Net (50/50)    | 0.0927    |  5/8        | 2.5235

Detailed Coefficient Comparison:
Feature  | True    | Unregularized | Lasso      | Ridge      | Elastic   
------------------------------------------------------------------
X_0      | 3.50    |      3.486    |      3.344 |      3.058 |      3.208
X_1      | -2.00   |     -1.996    |     -1.853 |     -1.745 |     -1.802
X_2      | 1.20    |      1.198    |      1.050 |      1.049 |      1.050
X_3      | 0.00    |      0.038    |      0.000 |      0.033 |      0.000
X_4      | 0.00    |     -0.027    |      0.000 |     -0.024 |      0.000
X_5      | 0.00    |      0.019    |      0.000 |      0.016 |      0.000
X_6      | 0.00    |     -0.045    |      0.000 |     -0.039 |      0.000
X_7      | 0.00    |      0.012    |      0.000 |      0.010 |      0.000
```
