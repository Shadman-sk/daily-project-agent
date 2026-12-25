import itertools
import math
from typing import Callable, List, Dict, Any, Sequence


class ShapleyExplanation:
    """Container for Shapley attribution results with formatting and axiom validation."""

    def __init__(
        self,
        instance: Dict[str, Any],
        base_value: float,
        prediction: float,
        values: Dict[str, float],
    ):
        self.instance = instance
        self.base_value = base_value
        self.prediction = prediction
        self.values = values

    def is_efficient(self, tol: float = 1e-5) -> bool:
        """Verify Shapley efficiency axiom: sum of attributions equals f(x) - E[f(X)]."""
        return math.isclose(sum(self.values.values()), self.prediction - self.base_value, abs_tol=tol)

    def render_waterfall(self, max_bar: int = 14) -> str:
        """Render an ASCII waterfall chart showing feature impacts on the prediction."""
        lines = [
            f"Expected Base Value E[f(X)]: {self.base_value:+.3f}",
            "-" * 70,
            f"{'Feature':<18} {'Value':<10} {'Shapley (φ)':<14} {'Running Total':<14} {'Direction'}",
            "-" * 70,
        ]
        sorted_items = sorted(self.values.items(), key=lambda kv: abs(kv[1]), reverse=True)
        max_abs = max((abs(v) for v in self.values.values()), default=1.0) or 1.0

        running = self.base_value
        for feat, phi in sorted_items:
            running += phi
            val_str = str(self.instance.get(feat, ""))
            bar_len = int(round(abs(phi) / max_abs * max_bar))
            if phi > 1e-4:
                bar = "+" * bar_len + f" (+{phi:.2f})"
            elif phi < -1e-4:
                bar = "-" * bar_len + f" ({phi:.2f})"
            else:
                bar = "0.00"
            lines.append(f"{feat:<18} {val_str:<10} {phi:>+11.3f}    {running:>11.3f}   {bar}")

        lines.append("-" * 70)
        lines.append(f"Final Prediction f(x):        {self.prediction:+.3f}")
        tot_phi = sum(self.values.values())
        delta = self.prediction - self.base_value
        status = "PASSED" if self.is_efficient() else "FAILED"
        lines.append(f"Efficiency Axiom Check:       Σ(φ) = {tot_phi:+.3f} == Δ = {delta:+.3f} [{status}]")
        return "\n".join(lines)


class ExactShapleyExplainer:
    """Model-agnostic exact Shapley explainer using interventional coalition expectations."""

    def __init__(
        self,
        predict_fn: Callable[[List[Dict[str, Any]]], List[float]],
        feature_names: Sequence[str],
        background: List[Dict[str, Any]],
    ):
        self.predict_fn = predict_fn
        self.feature_names = list(feature_names)
        self.background = background
        self.n_features = len(self.feature_names)

    def _eval_coalitions(self, instance: Dict[str, Any]) -> Dict[frozenset, float]:
        """Precompute model expected value for all 2^n feature subsets."""
        memo: Dict[frozenset, float] = {}
        for r in range(self.n_features + 1):
            for subset in itertools.combinations(self.feature_names, r):
                fs = frozenset(subset)
                # Synthesize conditional samples against background dataset
                synth_samples = []
                for bg in self.background:
                    row = dict(bg)
                    for f in fs:
                        row[f] = instance[f]
                    synth_samples.append(row)
                preds = self.predict_fn(synth_samples)
                memo[fs] = sum(preds) / len(preds)
        return memo

    def explain(self, instance: Dict[str, Any]) -> ShapleyExplanation:
        """Compute exact Shapley attribution for each feature in the instance."""
        memo = self._eval_coalitions(instance)
        base_val = memo[frozenset()]
        pred_val = memo[frozenset(self.feature_names)]
        n = self.n_features

        shapley_vals: Dict[str, float] = {}
        for feat in self.feature_names:
            rem = [f for f in self.feature_names if f != feat]
            phi_i = 0.0
            for r in range(len(rem) + 1):
                weight = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                for s in itertools.combinations(rem, r):
                    s_set = frozenset(s)
                    s_with_i = frozenset(s + (feat,))
                    phi_i += weight * (memo[s_with_i] - memo[s_set])
            shapley_vals[feat] = round(phi_i, 5)

        return ShapleyExplanation(instance, round(base_val, 5), round(pred_val, 5), shapley_vals)


# --- Demo Application: Non-linear Credit Risk Scoring ---

def credit_score_model(rows: List[Dict[str, Any]]) -> List[float]:
    """Nonlinear black-box credit approval model with interactions & non-linear cliffs."""
    scores = []
    for r in rows:
        income = r["income_k"]
        fico = r["fico_score"]
        dti = r["dti_ratio"]
        defaults = r["prior_defaults"]
        # Note: 'dummy_token' is completely ignored by the model (proves dummy axiom)

        # Non-linear baseline formula
        score = 30.0 + (fico - 600) * 0.12
        score += 18.0 * (income / 60.0) ** 0.5
        score -= 40.0 * (dti ** 1.8)
        if defaults > 0:
            score -= 22.0 * defaults  # Cliff penalty for previous defaults
        scores.append(max(0.0, min(100.0, score)))
    return scores


def main():
    features = ["fico_score", "income_k", "dti_ratio", "prior_defaults", "dummy_token"]

    # Reference background sample representing population distribution
    background_population = [
        {"fico_score": 680, "income_k": 65, "dti_ratio": 0.30, "prior_defaults": 0, "dummy_token": 10},
        {"fico_score": 610, "income_k": 45, "dti_ratio": 0.42, "prior_defaults": 1, "dummy_token": 20},
        {"fico_score": 750, "income_k": 95, "dti_ratio": 0.22, "prior_defaults": 0, "dummy_token": 30},
        {"fico_score": 580, "income_k": 38, "dti_ratio": 0.50, "prior_defaults": 0, "dummy_token": 40},
    ]

    explainer = ExactShapleyExplainer(credit_score_model, features, background_population)

    # Candidate A: High-risk profile (recent default, high debt-to-income)
    applicant_a = {"fico_score": 620, "income_k": 50, "dti_ratio": 0.48, "prior_defaults": 1, "dummy_token": 99}
    print("=" * 70)
    print("APPLICANT A: High Risk Profile Explanations")
    print("=" * 70)
    exp_a = explainer.explain(applicant_a)
    print(exp_a.render_waterfall())
    print()

    # Candidate B: Prime profile (high income, excellent FICO, zero defaults)
    applicant_b = {"fico_score": 780, "income_k": 110, "dti_ratio": 0.18, "prior_defaults": 0, "dummy_token": 7}
    print("=" * 70)
    print("APPLICANT B: Prime Credit Profile Explanations")
    print("=" * 70)
    exp_b = explainer.explain(applicant_b)
    print(exp_b.render_waterfall())
    print()
    print("Axiomatic Proof:")
    print(f"- Dummy feature 'dummy_token' contribution for Applicant A: {exp_a.values['dummy_token']:.5f} (Exact 0)")
    print(f"- Dummy feature 'dummy_token' contribution for Applicant B: {exp_b.values['dummy_token']:.5f} (Exact 0)")


if __name__ == "__main__":
    main()
