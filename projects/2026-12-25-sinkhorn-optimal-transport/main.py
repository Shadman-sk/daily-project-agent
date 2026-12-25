import math

def sinkhorn_transport(p, q, cost_matrix, reg=0.05, max_iter=1000, tol=1e-7):
    """
    Computes the regularized optimal transport plan between distributions p and q
    using the iterative matrix scaling Sinkhorn-Knopp algorithm.
    
    Args:
        p: list of float, source marginal distribution (sums to 1.0)
        q: list of float, target marginal distribution (sums to 1.0)
        cost_matrix: 2D list of shape (len(p), len(q)), ground transport costs
        reg: float, entropic regularization strength lambda > 0
        max_iter: int, maximum iterations
        tol: float, tolerance threshold for convergence of scaling factors
        
    Returns:
        dict containing transport plan matrix, total expected cost, and iteration count.
    """
    m, n = len(p), len(q)
    # Gibbs kernel: K_ij = exp(-C_ij / reg)
    kernel = [[math.exp(-cost_matrix[i][j] / reg) for j in range(n)] for i in range(m)]

    # Scaling vectors u (size m) and v (size n)
    u = [1.0 / m] * m
    v = [1.0 / n] * n

    converged = False
    for it in range(max_iter):
        u_prev = list(u)
        # u = p / (K @ v)
        kv = [sum(kernel[i][j] * v[j] for j in range(n)) for i in range(m)]
        u = [p[i] / (kv[i] + 1e-15) for i in range(m)]

        # v = q / (K.T @ u)
        ktu = [sum(kernel[i][j] * u[i] for i in range(m)) for j in range(n)]
        v = [q[j] / (ktu[j] + 1e-15) for j in range(n)]

        # Check marginal difference convergence
        change = sum(abs(u[i] - u_prev[i]) for i in range(m))
        if change < tol:
            converged = True
            break

    # Optimal coupling matrix P_ij = u_i * K_ij * v_j
    plan = [[u[i] * kernel[i][j] * v[j] for j in range(n)] for i in range(m)]
    total_cost = sum(plan[i][j] * cost_matrix[i][j] for i in range(m) for j in range(n))

    return {
        "plan": plan,
        "cost": total_cost,
        "iterations": it + 1,
        "converged": converged
    }

def print_plan_matrix(plan, row_labels, col_labels, title="Optimal Transport Coupling Plan"):
    print(f"\n{title}:")
    header = f"{'Source \\ Target':<16}" + "".join(f"{col:>10}" for col in col_labels) + f"{'Total':>10}"
    print(header)
    print("-" * len(header))
    for i, r_label in enumerate(row_labels):
        row_vals = "".join(f"{plan[i][j]:10.4f}" for j in range(len(col_labels)))
        row_sum = sum(plan[i])
        print(f"{r_label:<16}{row_vals}{row_sum:10.4f}")
    col_sums = [sum(plan[i][j] for i in range(len(row_labels))) for j in range(len(col_labels))]
    summary = f"{'Total':<16}" + "".join(f"{cs:10.4f}" for cs in col_sums) + f"{sum(col_sums):10.4f}"
    print("-" * len(header))
    print(summary)

def main():
    print("=== Sinkhorn Entropic Optimal Transport ===\n")

    # Demo 1: 1D Earth Mover's Distance between two probability histograms
    grid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    # Source distribution: concentrated on left (bins 0, 1)
    p = [0.45, 0.40, 0.10, 0.05, 0.00, 0.00]
    # Target distribution: shifted to right (bins 3, 4, 5)
    q = [0.00, 0.05, 0.10, 0.35, 0.40, 0.10]
    cost_1d = [[abs(grid[i] - grid[j]) for j in range(len(grid))] for i in range(len(grid))]

    res_1d = sinkhorn_transport(p, q, cost_1d, reg=0.1)
    print("Demo 1: 1D Distribution Shift (Wasserstein-1 / EMD)")
    print(f"Source marginal: {p}")
    print(f"Target marginal: {q}")
    print(f"Converged in {res_1d['iterations']} iterations.")
    print(f"Estimated Earth Mover's Distance (Transport Cost): {res_1d['cost']:.4f}")

    # Demo 2: Supply Chain Logistics Allocation
    # 3 Manufacturing plants shipping to 4 Regional Distribution Hubs
    factories = ["Seattle (25%)", "Chicago (45%)", "Dallas (30%)"]
    hubs = ["New York", "Atlanta", "Denver", "Los Angeles"]
    p_supply = [0.25, 0.45, 0.30]
    q_demand = [0.35, 0.25, 0.15, 0.25]

    # Ground transport distance/cost matrix (scaled in thousands of miles)
    # Rows: Seattle, Chicago, Dallas | Cols: NY, Atlanta, Denver, LA
    logistics_cost = [
        [2.85, 2.60, 1.30, 1.15],  # Seattle
        [0.79, 0.72, 1.01, 2.01],  # Chicago
        [1.55, 0.78, 0.79, 1.44],  # Dallas
    ]

    res_logistics = sinkhorn_transport(p_supply, q_demand, logistics_cost, reg=0.08)
    print_plan_matrix(res_logistics["plan"], factories, hubs, "Logistics Dispatch Coupling (Fraction of Total Flow)")
    print(f"Optimal Entropic Dispatch Cost: {res_logistics['cost']:.4f} unit-miles")
    print(f"Sinkhorn converged in {res_logistics['iterations']} iterations (tol=1e-7).")

if __name__ == "__main__":
    main()
