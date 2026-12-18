"""Simplex Linear Optimizer.

A lightweight, pure-Python implementation of the Simplex algorithm for canonical
linear programming (LP) maximization problems with slack variables and sensitivity analysis.
"""

from typing import List, Tuple, Dict, Optional


class SimplexSolver:
    """Solves canonical linear programs: Maximize c^T x subject to A x <= b and x >= 0."""

    def __init__(self, c: List[float], A: List[List[float]], b: List[float]):
        self.num_vars = len(c)
        self.num_constraints = len(b)
        assert len(A) == self.num_constraints, "Row count of A must match b"
        assert all(len(row) == self.num_vars for row in A), "Cols in A must match c"
        assert all(val >= 0 for val in b), "All b values must be non-negative (canonical form)"

        self.c = [float(x) for x in c]
        self.A = [[float(val) for val in row] for row in A]
        self.b = [float(val) for val in b]
        self._build_tableau()

    def _build_tableau(self) -> None:
        # Dimensions: (m + 1) rows x (n + m + 1) columns
        # Columns: [x_1..x_n, s_1..s_m, RHS]
        m, n = self.num_constraints, self.num_vars
        self.tableau: List[List[float]] = []

        for i in range(m):
            slack_row = [0.0] * m
            slack_row[i] = 1.0
            self.tableau.append(self.A[i] + slack_row + [self.b[i]])

        # Objective row: maximize z -> z - sum(c_j * x_j) = 0 => negative c in tableau
        obj_row = [-val for val in self.c] + [0.0] * m + [0.0]
        self.tableau.append(obj_row)

    def _pivot(self, pivot_row: int, pivot_col: int) -> None:
        pivot_val = self.tableau[pivot_row][pivot_col]
        total_cols = len(self.tableau[0])

        # Normalize pivot row
        self.tableau[pivot_row] = [val / pivot_val for val in self.tableau[pivot_row]]

        # Eliminate pivot column entries from other rows
        for r_idx, row in enumerate(self.tableau):
            if r_idx != pivot_row:
                factor = row[pivot_col]
                if abs(factor) > 1e-12:
                    self.tableau[r_idx] = [
                        row[c] - factor * self.tableau[pivot_row][c] for c in range(total_cols)
                    ]

    def solve(self, max_iter: int = 100) -> Dict[str, any]:
        """Runs the simplex pivot steps until optimality or unbound is reached."""
        m, n = self.num_constraints, self.num_vars
        total_cols = n + m + 1
        iteration = 0

        while iteration < max_iter:
            iteration += 1
            # Step 1: Find entering column (most negative in bottom row, Bland's rule on tie)
            obj_row = self.tableau[-1][:-1]
            min_val = min(obj_row)
            if min_val >= -1e-9:
                break  # Optimal solution found

            pivot_col = obj_row.index(min_val)

            # Step 2: Minimum ratio test for leaving row
            ratios: List[Tuple[float, int]] = []
            for r in range(m):
                entry = self.tableau[r][pivot_col]
                if entry > 1e-9:
                    rhs = self.tableau[r][-1]
                    ratios.append((rhs / entry, r))

            if not ratios:
                return {"status": "unbounded", "iterations": iteration}

            pivot_row = min(ratios, key=lambda item: item[0])[1]
            self._pivot(pivot_row, pivot_col)

        # Extract primal variables x
        x_solution = [0.0] * n
        for j in range(n):
            col_vals = [self.tableau[r][j] for r in range(m)]
            # Check if variable is basic
            ones = [r for r, val in enumerate(col_vals) if abs(val - 1.0) < 1e-6]
            zeros = [val for val in col_vals if abs(val) < 1e-6]
            if len(ones) == 1 and len(zeros) == m - 1 and abs(self.tableau[-1][j]) < 1e-6:
                x_solution[j] = round(self.tableau[ones[0]][-1], 4)

        # Extract shadow prices (dual values) from slack columns in the objective row
        shadow_prices = [round(self.tableau[-1][n + i], 4) for i in range(m)]
        optimal_value = round(self.tableau[-1][-1], 4)

        return {
            "status": "optimal",
            "optimal_value": optimal_value,
            "variables": x_solution,
            "shadow_prices": shadow_prices,
            "iterations": iteration,
        }


def main():
    print("=" * 60)
    print("Simplex Linear Optimizer - Manufacturing Allocation Demo")
    print("=" * 60)

    # Problem: A factory produces two gadgets: G1 ($40 profit) and G2 ($30 profit).
    # Constraints:
    #   1. Labor:        2*G1 + 1*G2 <= 100 hours
    #   2. Raw Material: 1*G1 + 2*G2 <= 80 kg
    #   3. Machine Time: 1*G1 + 1*G2 <= 60 hours
    # Non-negativity: G1 >= 0, G2 >= 0
    c = [40.0, 30.0]  # Objective coefficients (maximize)
    A = [
        [2.0, 1.0],  # Labor constraint
        [1.0, 2.0],  # Material constraint
        [1.0, 1.0],  # Machine constraint
    ]
    b = [100.0, 80.0, 60.0]  # Available capacities
    constraint_labels = ["Labor (hrs)", "Material (kg)", "Machine (hrs)"]
    var_labels = ["Gadget 1 (units)", "Gadget 2 (units)"]

    solver = SimplexSolver(c, A, b)
    result = solver.solve()

    print(f"Optimization Status : {result['status'].upper()}")
    print(f"Iterations to Converge: {result['iterations']}")
    print(f"Maximum Profit        : ${result['optimal_value']:,.2f}\n")

    print("Optimal Production Plan:")
    for label, val in zip(var_labels, result["variables"]):
        print(f"  • {label:20s}: {val:6.1f}")

    print("\nSensitivity & Shadow Prices (Marginal value of +1 resource unit):")
    for label, price in zip(constraint_labels, result["shadow_prices"]):
        print(f"  • {label:20s}: ${price:6.2f} / unit")

    print("=" * 60)


if __name__ == "__main__":
    main()
