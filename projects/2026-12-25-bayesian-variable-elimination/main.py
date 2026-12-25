import itertools
from typing import Dict, List, Tuple


class Factor:
    """Multi-dimensional potential factor over discrete binary variables."""

    def __init__(self, variables: List[str], table: Dict[Tuple[int, ...], float]):
        self.variables = list(variables)
        self.table = table  # Map assignment tuple -> probability / potential

    def condition(self, evidence: Dict[str, int]) -> "Factor":
        """Restrict factor to rows matching observed evidence values."""
        overlap = [v for v in self.variables if v in evidence]
        if not overlap:
            return self

        new_vars = [v for v in self.variables if v not in evidence]
        new_table: Dict[Tuple[int, ...], float] = {}

        for assignment, prob in self.table.items():
            as_dict = dict(zip(self.variables, assignment))
            if all(as_dict[v] == evidence[v] for v in overlap):
                reduced_key = tuple(as_dict[v] for v in new_vars)
                new_table[reduced_key] = prob
        return Factor(new_vars, new_table)

    def multiply(self, other: "Factor") -> "Factor":
        """Pointwise factor product over the union of their variable scopes."""
        combined_vars = list(self.variables)
        for v in other.variables:
            if v not in combined_vars:
                combined_vars.append(v)

        new_table: Dict[Tuple[int, ...], float] = {}
        for combo in itertools.product([0, 1], repeat=len(combined_vars)):
            as_dict = dict(zip(combined_vars, combo))
            k_self = tuple(as_dict[v] for v in self.variables)
            k_other = tuple(as_dict[v] for v in other.variables)
            new_table[combo] = self.table.get(k_self, 0.0) * other.table.get(k_other, 0.0)
        return Factor(combined_vars, new_table)

    def sum_out(self, var: str) -> "Factor":
        """Marginalize out a single variable by summing over all its states."""
        if var not in self.variables:
            return self
        new_vars = [v for v in self.variables if v != var]
        new_table: Dict[Tuple[int, ...], float] = {}
        for assignment, prob in self.table.items():
            as_dict = dict(zip(self.variables, assignment))
            new_key = tuple(as_dict[v] for v in new_vars)
            new_table[new_key] = new_table.get(new_key, 0.0) + prob
        return Factor(new_vars, new_table)

    def normalize(self) -> "Factor":
        """Normalize potential values so that they sum to 1.0."""
        total = sum(self.table.values())
        if total == 0:
            return self
        return Factor(self.variables, {k: v / total for k, v in self.table.items()})


class BayesianNetwork:
    """Discrete directed graphical model supporting exact inference."""

    def __init__(self):
        self.factors: List[Factor] = []

    def add_cpt(self, var: str, parents: List[str], cpt: Dict[Tuple[int, ...], float]):
        """
        Add a Conditional Probability Table.
        cpt maps parent state tuple -> P(var=1 | parents).
        If parents is empty, cpt has key () -> P(var=1).
        """
        variables = list(parents) + [var]
        table: Dict[Tuple[int, ...], float] = {}
        if not parents:
            p1 = cpt[()]
            table[(0,)] = 1.0 - p1
            table[(1,)] = p1
        else:
            for parent_vals, p1 in cpt.items():
                table[parent_vals + (0,)] = 1.0 - p1
                table[parent_vals + (1,)] = p1
        self.factors.append(Factor(variables, table))

    def query(self, target: str, evidence: Dict[str, int] = None) -> Dict[int, float]:
        """Compute exact posterior distribution P(target | evidence) via Variable Elimination."""
        evidence = evidence or {}
        if target in evidence:
            val = evidence[target]
            return {val: 1.0, 1 - val: 0.0}

        # 1. Condition all factors on evidence
        factors = [f.condition(evidence) for f in self.factors]

        # 2. Collect hidden variables to eliminate
        all_vars = set()
        for f in factors:
            all_vars.update(f.variables)
        hidden_vars = [v for v in all_vars if v != target and v not in evidence]

        # 3. Eliminate hidden variables sequentially
        for var in hidden_vars:
            relevant = [f for f in factors if var in f.variables]
            irrelevant = [f for f in factors if var not in f.variables]
            if not relevant:
                continue

            # Multiply all relevant factors containing `var`
            product_factor = relevant[0]
            for f in relevant[1:]:
                product_factor = product_factor.multiply(f)

            # Sum out `var`
            marginalized = product_factor.sum_out(var)
            factors = irrelevant + [marginalized]

        # 4. Multiply remaining factors containing target and normalize
        final_product = factors[0]
        for f in factors[1:]:
            final_product = final_product.multiply(f)

        normalized = final_product.normalize()
        return {k[0]: round(p, 4) for k, p in sorted(normalized.table.items())}


def main():
    print("=== Bayesian Network Variable Elimination Engine ===\n")
    bn = BayesianNetwork()

    # Prior probabilities of diseases
    bn.add_cpt("Flu", parents=[], cpt={(): 0.06})
    bn.add_cpt("Covid", parents=[], cpt={(): 0.03})

    # Fever conditioned on (Flu, Covid)
    bn.add_cpt("Fever", parents=["Flu", "Covid"], cpt={
        (0, 0): 0.01,
        (1, 0): 0.85,
        (0, 1): 0.90,
        (1, 1): 0.98,
    })

    # LossOfTaste conditioned only on Covid
    bn.add_cpt("LossOfTaste", parents=["Covid"], cpt={
        (0,): 0.02,
        (1,): 0.65,
    })

    # Scenario 1: Unconditional prior of Covid
    q1 = bn.query("Covid")
    print(f"1. Prior P(Covid=1):                          {q1[1]:.4f}")

    # Scenario 2: Diagnostic update with symptom Fever=1
    q2 = bn.query("Covid", evidence={"Fever": 1})
    print(f"2. Diagnostic P(Covid=1 | Fever=1):            {q2[1]:.4f}")

    # Scenario 3: Specific symptom LossOfTaste=1 added
    q3 = bn.query("Covid", evidence={"Fever": 1, "LossOfTaste": 1})
    print(f"3. Specific P(Covid=1 | Fever=1, TasteLoss=1):  {q3[1]:.4f}")

    # Scenario 4: Explaining away - observing Flu=1 accounts for the Fever
    q4 = bn.query("Covid", evidence={"Fever": 1, "Flu": 1})
    print(f"4. Explaining Away P(Covid=1 | Fever=1, Flu=1): {q4[1]:.4f}")

    # Scenario 5: Probability of Flu given only LossOfTaste=1
    q5 = bn.query("Flu", evidence={"LossOfTaste": 1})
    print(f"5. Inter-disease P(Flu=1 | LossOfTaste=1):     {q5[1]:.4f}")


if __name__ == "__main__":
    main()
