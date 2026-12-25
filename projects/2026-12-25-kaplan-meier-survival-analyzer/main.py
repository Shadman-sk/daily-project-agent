from __future__ import annotations
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence


@dataclass
class SurvivalRecord:
    time: float
    at_risk: int
    events: int
    censored: int
    survival_prob: float
    ci_lower: float
    ci_upper: float
    cum_hazard: float


class KaplanMeierEstimator:
    """Non-parametric Kaplan-Meier survival estimator with Greenwood's variance."""

    def __init__(self, confidence: float = 0.95):
        # Z-critical value: 1.96 for 95%, 1.645 for 90%, 2.576 for 99%
        alpha = 1.0 - confidence
        self.z = math.sqrt(2.0) * self._erfinv(1.0 - alpha)
        self.timeline: list[SurvivalRecord] = []

    @staticmethod
    def _erfinv(x: float) -> float:
        """Winitzki approximation of inverse error function."""
        a = 0.147
        log_term = math.log(1.0 - x * x)
        term1 = 2.0 / (math.pi * a) + log_term / 2.0
        term2 = log_term / a
        inner = term1 * term1 - term2
        res = math.sqrt(math.sqrt(inner) - term1)
        return math.copysign(res, x)

    def fit(self, durations: Sequence[float], events: Sequence[int | bool]) -> KaplanMeierEstimator:
        counts = defaultdict(lambda: {"events": 0, "censored": 0})
        for d, e in zip(durations, events):
            if bool(e):
                counts[d]["events"] += 1
            else:
                counts[d]["censored"] += 1

        unique_times = sorted(counts.keys())
        at_risk = len(durations)
        s_t = 1.0
        var_sum = 0.0
        cum_haz = 0.0
        self.timeline.clear()

        for t in unique_times:
            d_i = counts[t]["events"]
            c_i = counts[t]["censored"]
            if at_risk > 0 and d_i > 0:
                p_surv = 1.0 - (d_i / at_risk)
                s_t *= p_surv
                denom = at_risk * (at_risk - d_i)
                if denom > 0:
                    var_sum += d_i / denom
                cum_haz += d_i / at_risk

            se = s_t * math.sqrt(var_sum)
            lower = max(0.0, s_t - self.z * se)
            upper = min(1.0, s_t + self.z * se)
            self.timeline.append(SurvivalRecord(t, at_risk, d_i, c_i, s_t, lower, upper, cum_haz))
            at_risk -= (d_i + c_i)
        return self

    def predict_survival(self, t: float) -> float:
        """Return estimated survival probability at time t."""
        prob = 1.0
        for rec in self.timeline:
            if rec.time <= t:
                prob = rec.survival_prob
            else:
                break
        return prob

    def median_survival_time(self) -> float | None:
        """Return earliest time survival probability falls below or equals 0.5."""
        for rec in self.timeline:
            if rec.survival_prob <= 0.5:
                return rec.time
        return None


def log_rank_test(dur_a: Sequence[float], ev_a: Sequence[int | bool],
                  dur_b: Sequence[float], ev_b: Sequence[int | bool]) -> dict[str, float]:
    """Two-sample Mantel-Haenszel log-rank test for comparing survival curves."""
    all_times = sorted(set(dur_a) | set(dur_b))
    obs_a, exp_a, var_a = 0.0, 0.0, 0.0

    # Precompute per-time events & totals for both cohorts
    def profile(durations, events):
        ev_map, n = defaultdict(int), len(durations)
        at_risk_map = {}
        # Sorted sweep to compute at-risk count before each event time
        sorted_pairs = sorted(zip(durations, events), key=lambda x: x[0])
        idx = 0
        for t in all_times:
            while idx < len(sorted_pairs) and sorted_pairs[idx][0] < t:
                idx += 1
            at_risk_map[t] = len(sorted_pairs) - idx
        for d, e in zip(durations, events):
            if e:
                ev_map[d] += 1
        return ev_map, at_risk_map

    ev_map_a, risk_a = profile(dur_a, ev_a)
    ev_map_b, risk_b = profile(dur_b, ev_b)

    for t in all_times:
        n_a, n_b = risk_a[t], risk_b[t]
        n_total = n_a + n_b
        d_a, d_b = ev_map_a[t], ev_map_b[t]
        d_total = d_a + d_b

        if n_total > 1 and d_total > 0:
            e_a = d_total * (n_a / n_total)
            v = (n_a * n_b * d_total * (n_total - d_total)) / (n_total * n_total * (n_total - 1))
            obs_a += d_a
            exp_a += e_a
            var_a += v

    if var_a == 0.0:
        return {"statistic": 0.0, "p_value": 1.0, "obs_a": obs_a, "exp_a": exp_a}
    z = (obs_a - exp_a) / math.sqrt(var_a)
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    return {"statistic": z * z, "z_score": z, "p_value": p_value, "obs_a": obs_a, "exp_a": exp_a}


def main() -> None:
    print("=" * 68)
    print("  Kaplan-Meier Survival Analyzer & Log-Rank Cohort Comparison")
    print("=" * 68)

    # Synthetic customer churn cohort study:
    # Cohort A: Standard customer onboarding
    # Cohort B: Personalized concierge onboarding
    # duration = days active before churn or end of study; event = 1 (churned), 0 (active/censored)
    cohort_a_durations = [14, 21, 28, 35, 42, 49, 60, 60, 75, 90, 100, 110, 120, 150, 180]
    cohort_a_events =    [ 1,  1,  1,  0,  1,  1,  1,  0,  1,  1,   0,   1,   0,   1,   0]

    cohort_b_durations = [28, 45, 60, 75, 90, 95, 110, 120, 135, 150, 160, 180, 180, 180, 180]
    cohort_b_events =    [ 1,  0,  1,  0,  1,  0,   1,   0,   0,   1,   0,   0,   1,   0,   0]

    km_a = KaplanMeierEstimator().fit(cohort_a_durations, cohort_a_events)
    km_b = KaplanMeierEstimator().fit(cohort_b_durations, cohort_b_events)

    print("\n[Cohort A - Standard Onboarding Timeline]")
    print(f"{'Time (d)':>8} | {'At Risk':>7} | {'Events':>6} | {'Censored':>8} | {'S(t)':>6} | {'95% CI':>15}")
    print("-" * 68)
    for rec in km_a.timeline[:7]:
        ci_str = f"[{rec.ci_lower:.2f}, {rec.ci_upper:.2f}]"
        print(f"{rec.time:8.0f} | {rec.at_risk:7d} | {rec.events:6d} | {rec.censored:8d} | {rec.survival_prob:6.2f} | {ci_str:>15}")

    med_a = km_a.median_survival_time()
    med_b = km_b.median_survival_time()
    print(f"\nMedian Survival Time - Cohort A: {med_a:.0f} days" if med_a else "\nMedian A: Not reached")
    print(f"Median Survival Time - Cohort B: {med_b:.0f} days" if med_b else "Median B: Not reached (> 180 days)")

    # Milestone Retention Comparison
    milestones = [30, 60, 90, 120, 180]
    print("\n[Milestone Survival Probability S(t)]")
    print(f"{'Day':>5} | {'Cohort A (Std)':>15} | {'Cohort B (Concierge)':>21} | {'Difference':>10}")
    print("-" * 60)
    for m in milestones:
        sa = km_a.predict_survival(m)
        sb = km_b.predict_survival(m)
        diff = sb - sa
        print(f"{m:5d} | {sa:15.1%} | {sb:21.1%} | {diff:+10.1%}")

    # Hypothesis test
    test_res = log_rank_test(cohort_a_durations, cohort_a_events, cohort_b_durations, cohort_b_events)
    print("\n[Log-Rank Hypothesis Test]")
    print(f"  Observed events (Cohort A): {test_res['obs_a']:.0f}")
    print(f"  Expected events (Cohort A): {test_res['exp_a']:.2f}")
    print(f"  Chi-Square Statistic:       {test_res['statistic']:.4f}")
    print(f"  P-value:                    {test_res['p_value']:.4e}")
    sig = "Statistically significant (p < 0.05)" if test_res['p_value'] < 0.05 else "Not statistically significant"
    print(f"  Conclusion:                 {sig}")


if __name__ == "__main__":
    main()
