# Principal Component Analysis via Power Iteration & Deflation

A zero-dependency, pure Python implementation of **Principal Component Analysis (PCA)** computed directly via covariance-matrix power iteration and Hotelling's matrix deflation.

## What It Does

1. **Data Centering**: Computes feature means and centers the input matrix $X$.
2. **Covariance Estimation**: Constructs the sample covariance matrix $C = \frac{1}{N - 1} X^T X$.
3. **Power Iteration**: Iteratively approximates the dominant eigenvector $v$ and eigenvalue $\lambda$ by computing $v_{t+1} = \frac{C v_t}{\|C v_t\|}$.
4. **Hotelling Deflation**: Subtracts the variance captured by each component from the covariance matrix ($C_{k+1} = C_k - \lambda_k v_k v_k^T$), allowing subsequent orthogonal components to be extracted with the same iterative solver.
5. **Projection & Inverse Transform**: Supports dimensionality reduction (`transform`) and low-rank reconstruction (`inverse_transform`), enabling reconstruction error evaluation.

## How to Run

Requires Python 3.8+ and no third-party packages:

```bash
python main.py
```

## Example Output

```text
=== Principal Component Analysis (Power Iteration & Deflation) ===

Dataset: 80 samples x 4 dimensions (latent rank = 2)

Total Variance: 46.2104

Principal Components Breakdown:
Component   Eigenvalue    Explained Var %   Cumulative %   
----------------------------------------------------------
PC1         39.3891       85.24%            85.24%        
PC2         6.7289        14.56%            99.80%        
PC3         0.0528        0.11%             99.92%        
PC4         0.0396        0.08%             100.00%       

Component Loading Vectors:
  PC1: [+0.548, -0.291, +0.730, +0.287]
  PC2: [-0.252, +0.551, +0.334, -0.723]
  PC3: [+0.749, +0.021, -0.370, -0.549]
  PC4: [+0.273, +0.781, -0.473, +0.306]

Reconstruction Quality across Latent Dimensions:
  k = 1: Reconstruction MSE = 1.705322
  k = 2: Reconstruction MSE = 0.023102
  k = 3: Reconstruction MSE = 0.009899
  k = 4: Reconstruction MSE = 0.000000
```
