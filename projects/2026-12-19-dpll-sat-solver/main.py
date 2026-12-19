"""DPLL Boolean Satisfiability (SAT) Solver with Unit Propagation."""

from typing import Dict, List, Optional, Set, Tuple


def simplify(clauses: List[FrozenSet[int]], lit: int) -> Optional[List[FrozenSet[int]]]:
    """Simplify clauses assuming literal `lit` is True.

    Removes clauses satisfied by `lit` and removes `-lit` from remaining clauses.
    Returns None if an empty clause (conflict) is generated.
    """
    simplified = []
    for clause in clauses:
        if lit in clause:
            continue  # Clause is satisfied
        if -lit in clause:
            new_clause = frozenset(x for x in clause if x != -lit)
            if not new_clause:
                return None  # Unsatisfiable branch (empty clause created)
            simplified.append(new_clause)
        else:
            simplified.append(clause)
    return simplified


def dpll(
    clauses: List[FrozenSet[int]], assignment: Dict[int, bool]
) -> Tuple[bool, Dict[int, bool]]:
    """Recursively solve CNF formula using DPLL algorithm with unit propagation."""
    # Unit propagation loop
    while True:
        unit = next((c for c in clauses if len(c) == 1), None)
        if not unit:
            break
        unit_lit = next(iter(unit))
        var = abs(unit_lit)
        val = unit_lit > 0
        assignment[var] = val
        simplified = simplify(clauses, unit_lit)
        if simplified is None:
            return False, {}
        clauses = simplified

    # If all clauses are satisfied, SAT
    if not clauses:
        return True, assignment

    # Branching heuristic: choose unassigned literal with highest frequency
    freq: Dict[int, int] = {}
    for clause in clauses:
        for lit in clause:
            var = abs(lit)
            freq[var] = freq.get(var, 0) + 1
    chosen_var = max(freq, key=freq.get)

    # Branch on chosen variable (try True then False)
    for branch_lit in (chosen_var, -chosen_var):
        sub_assign = dict(assignment)
        sub_assign[chosen_var] = branch_lit > 0
        simplified = simplify(clauses, branch_lit)
        if simplified is not None:
            sat, res = dpll(simplified, sub_assign)
            if sat:
                return True, res

    return False, {}


class SATSolver:
    """High-level SAT solver supporting named variables and CNF encodings."""

    def __init__(self):
        self.var_to_id: Dict[str, int] = {}
        self.id_to_var: Dict[int, str] = {}

    def _get_id(self, name: str) -> int:
        if name not in self.var_to_id:
            new_id = len(self.var_to_id) + 1
            self.var_to_id[name] = new_id
            self.id_to_var[new_id] = name
        return self.var_to_id[name]

    def solve(self, clauses: List[List[str]]) -> Tuple[bool, Dict[str, bool]]:
        """Solve a CNF formula where literals are strings (e.g. 'A' or '~A')."""
        num_clauses: List[FrozenSet[int]] = []
        all_vars: Set[int] = set()

        for clause in clauses:
            num_clause = []
            for lit in clause:
                negated = lit.startswith("~")
                var_name = lit[1:] if negated else lit
                var_id = self._get_id(var_name)
                all_vars.add(var_id)
                num_clause.append(-var_id if negated else var_id)
            num_clauses.append(frozenset(num_clause))

        sat, model = dpll(num_clauses, {})
        if not sat:
            return False, {}

        # Fill any unconstrained variables with False
        named_model = {
            self.id_to_var[v]: model.get(v, False) for v in all_vars
        }
        return True, named_model


def encode_n_queens(n: int) -> List[List[str]]:
    """Generate CNF clauses for the N-Queens puzzle."""
    clauses: List[List[str]] = []
    q = lambda r, c: f"Q_{r}_{c}"

    # 1. At least one queen per row
    for r in range(n):
        clauses.append([q(r, c) for c in range(n)])

    # 2. At most one queen per row
    for r in range(n):
        for c1 in range(n):
            for c2 in range(c1 + 1, n):
                clauses.append([f"~{q(r, c1)}", f"~{q(r, c2)}"])

    # 3. At most one queen per column
    for c in range(n):
        for r1 in range(n):
            for r2 in range(r1 + 1, n):
                clauses.append([f"~{q(r1, c)}", f"~{q(r2, c)}"])

    # 4. At most one queen per diagonal
    for r1 in range(n):
        for c1 in range(n):
            for r2 in range(r1 + 1, n):
                for c2 in range(n):
                    if abs(r1 - r2) == abs(c1 - c2):
                        clauses.append([f"~{q(r1, c1)}", f"~{q(r2, c2)}"])
    return clauses


def main():
    solver = SATSolver()

    print("=" * 50)
    print("1. Basic Propositional Logic Satisfaction")
    print("=" * 50)
    # (A or B) and (~A or C) and (~B or C) and (~C or D)
    cnf1 = [
        ["A", "B"],
        ["~A", "C"],
        ["~B", "C"],
        ["~C", "D"],
    ]
    sat1, model1 = solver.solve(cnf1)
    print(f"Formula: {cnf1}")
    print(f"Satisfiable: {sat1}")
    print(f"Assignment : {model1}")

    print("\n" + "=" * 50)
    print("2. Pigeonhole Principle (4 Pigeons, 3 Holes)")
    print("=" * 50)
    # 4 pigeons into 3 holes (Provably UNSAT)
    php_clauses = []
    pigeons, holes = 4, 3
    # Each pigeon in at least one hole
    for p in range(pigeons):
        php_clauses.append([f"P_{p}_{h}" for h in range(holes)])
    # No hole contains more than one pigeon
    for h in range(holes):
        for p1 in range(pigeons):
            for p2 in range(p1 + 1, pigeons):
                php_clauses.append([f"~P_{p1}_{h}", f"~P_{p2}_{h}"])

    sat_php, _ = solver.solve(php_clauses)
    print(f"Pigeons: {pigeons}, Holes: {holes}")
    print(f"Satisfiable (can 4 pigeons fit without sharing?): {sat_php}")

    print("\n" + "=" * 50)
    print("3. 4-Queens Problem solved via SAT")
    print("=" * 50)
    n = 4
    queens_clauses = encode_n_queens(n)
    sat_q, model_q = solver.solve(queens_clauses)
    print(f"Satisfiable: {sat_q}")
    print("Chessboard Solution:")
    for r in range(n):
        row_str = " ".join(
            "Q" if model_q.get(f"Q_{r}_{c}", False) else "." for c in range(n)
        )
        print(f"  {row_str}")


if __name__ == "__main__":
    main()
