"""Bayesian A/B/n Testing and Decision Engine using Beta-Bernoulli posteriors."""

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class VariantResult:
    name: str
    impressions: int
    conversions: int
    conversion_rate: float
    ci_lower: float
    ci_upper: float
    prob_best: float
    expected_loss: float
    relative_lift: float


class BayesianABTest:
    """Analyzes multi-variant experiments with conjugate Beta-Bernoulli models."""

    def __init__(self, prior_alpha: float = 1.0, prior_beta: float = 1.0):
        # Uniform Beta(1, 1) prior by default
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.variants: Dict[str, Tuple[int, int]] = {}  # name -> (conversions, impressions)

    def add_variant(self, name: str, conversions: int, impressions: int) -> None:
        if conversions > impressions or impressions <= 0:
            raise ValueError(f"Invalid counts for {name}: {conversions}/{impressions}")
        self.variants[name] = (conversions, impressions)

    def evaluate(self, num_samples: int = 100_000, seed: int = 42) -> List[VariantResult]:
        """Runs Monte Carlo simulation over posterior distributions to compute metrics."""
        if len(self.variants) < 2:
            raise ValueError("At least two variants are required for comparison.")

        rng = random.Random(seed)
        names = list(self.variants.keys())
        draws: Dict[str, List[float]] = {}

        # Sample posterior distributions: Beta(alpha_prior + conv, beta_prior + non_conv)
        for name in names:
            conv, imp = self.variants[name]
            alpha = self.prior_alpha + conv
            beta = self.prior_beta + (imp - conv)
            draws[name] = [rng.betavariate(alpha, beta) for _ in range(num_samples)]

        # Determine winning probability and expected loss (risk) for each variant
        wins = {name: 0 for name in names}
        loss_sum = {name: 0.0 for name in names}

        for i in range(num_samples):
            current_draws = {name: draws[name][i] for name in names}
            best_val = max(current_draws.values())
            best_name = max(current_draws, key=current_draws.get)  # type: ignore
            wins[best_name] += 1
            for name in names:
                # Loss of choosing this variant instead of the optimal variant
                loss_sum[name] += best_val - current_draws[name]

        baseline_rate = self.variants[names[0]][0] / self.variants[names[0]][1]
        results: List[VariantResult] = []

        for name in names:
            conv, imp = self.variants[name]
            rate = conv / imp
            sorted_draws = sorted(draws[name])
            ci_lower = sorted_draws[int(0.025 * num_samples)]
            ci_upper = sorted_draws[int(0.975 * num_samples)]
            prob_best = wins[name] / num_samples
            expected_loss = loss_sum[name] / num_samples
            lift = ((rate - baseline_rate) / baseline_rate) * 100.0

            results.append(
                VariantResult(
                    name=name,
                    impressions=imp,
                    conversions=conv,
                    conversion_rate=rate,
                    ci_lower=ci_lower,
                    ci_upper=ci_upper,
                    prob_best=prob_best,
                    expected_loss=expected_loss,
                    relative_lift=lift,
                )
            )
        return results

    def recommend_decision(
        self, results: List[VariantResult], risk_threshold: float = 0.0005
    ) -> str:
        """Suggests a stopping or deployment decision based on expected loss."""
        best = max(results, key=lambda r: r.prob_best)
        control = results[0]

        if best.expected_loss <= risk_threshold and best.prob_best >= 0.95:
            if best.name == control.name:
                return f"Declare Control '{best.name}' as winner. Alternative variants failed to beat it."
            return f"Deploy '{best.name}': Expected loss ({best.expected_loss:.4%}) is below tolerance risk."
        elif all(r.expected_loss <= risk_threshold for r in results):
            return "Variants are practically equivalent within acceptable loss tolerance."
        return "Inconclusive: Continue running experiment to collect more sample data."


def print_report(results: List[VariantResult], decision: str) -> None:
    print("=" * 88)
    print("                      BAYESIAN A/B/N EXPERIMENT REPORT")
    print("=" * 88)
    header = f"{'Variant':<12} {'Impr':<8} {'Conv':<7} {'Rate':<8} {'95% Credible Interval':<23} {'P(Best)':<9} {'Exp.Loss':<10} {'Lift'}"
    print(header)
    print("-" * 88)
    for r in results:
        ci_str = f"[{r.ci_lower:6.3%}, {r.ci_upper:6.3%}]"
        lift_str = f"{r.relative_lift:+6.2f}%" if r.name != results[0].name else "baseline"
        print(
            f"{r.name:<12} {r.impressions:<8} {r.conversions:<7} {r.conversion_rate:6.2%}   "
            f"{ci_str:<23} {r.prob_best:6.2%}   {r.expected_loss:7.4%}   {lift_str}"
        )
    print("-" * 88)
    print(f"Decision: {decision}\n")


def main() -> None:
    print("Scenario 1: Checkout Flow Experiment (Early Stage - Underpowered)")
    test_early = BayesianABTest()
    test_early.add_variant("Control", conversions=120, impressions=2500)
    test_early.add_variant("Variant_A", conversions=138, impressions=2500)
    results_early = test_early.evaluate(seed=123)
    print_report(results_early, test_early.recommend_decision(results_early))

    print("Scenario 2: Checkout Flow Experiment (Mature Stage - Clear Winner)")
    test_mature = BayesianABTest()
    test_mature.add_variant("Control", conversions=720, impressions=15000)
    test_mature.add_variant("Variant_A", conversions=855, impressions=15000)  # ~5.70%
    test_mature.add_variant("Variant_B", conversions=735, impressions=15000)  # ~4.90%
    results_mature = test_mature.evaluate(seed=123)
    print_report(results_mature, test_mature.recommend_decision(results_mature))


if __name__ == "__main__":
    main()
