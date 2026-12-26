"""
LinUCB Contextual Bandit Engine
Implements disjoint Linear Upper Confidence Bound (LinUCB) with O(d^2)
Sherman-Morrison rank-1 inverse covariance updates in pure Python.
"""

import math
import random
from typing import List, Tuple


def dot(u: List[float], v: List[float]) -> float:
    """Vector dot product."""
    return sum(a * b for a, b in zip(u, v))


def mat_vec(m: List[List[float]], v: List[float]) -> List[float]:
    """Matrix-vector product M * v."""
    return [dot(row, v) for row in m]


def sherman_morrison_update(
    inv_a: List[List[float]], x: List[float]
) -> List[List[float]]:
    """Update A^{-1} after adding rank-1 term (x * x^T) via Sherman-Morrison."""
    d = len(x)
    u = mat_vec(inv_a, x)
    denom = 1.0 + dot(x, u)
    return [
        [inv_a[i][j] - (u[i] * u[j]) / denom for j in range(d)]
        for i in range(d)
    ]


class DisjointLinUCB:
    """Disjoint LinUCB policy for contextual multi-armed bandit problems."""

    def __init__(self, n_arms: int, n_features: int, alpha: float = 1.0):
        self.n_arms = n_arms
        self.d = n_features
        self.alpha = alpha
        # Maintain A_inv (d x d) and b (d) for each arm
        self.inv_a = [
            [[1.0 if i == j else 0.0 for j in range(self.d)] for i in range(self.d)]
            for _ in range(n_arms)
        ]
        self.b = [[0.0] * self.d for _ in range(n_arms)]

    def select_arm(self, context: List[float]) -> Tuple[int, List[float]]:
        """Select arm with maximum Upper Confidence Bound for the context."""
        ucb_scores = []
        for arm in range(self.n_arms):
            # theta_a = A_inv * b
            theta = mat_vec(self.inv_a[arm], self.b[arm])
            # Expected reward estimate: x^T * theta
            expected = dot(context, theta)
            # Uncertainty term: sqrt(x^T * A_inv * x)
            v = mat_vec(self.inv_a[arm], context)
            variance = max(0.0, dot(context, v))
            confidence = self.alpha * math.sqrt(variance)
            ucb_scores.append(expected + confidence)

        best_arm = max(range(self.n_arms), key=lambda a: ucb_scores[a])
        return best_arm, ucb_scores

    def update(self, arm: int, context: List[float], reward: float) -> None:
        """Update arm parameters with observed reward using rank-1 updates."""
        self.inv_a[arm] = sherman_morrison_update(self.inv_a[arm], context)
        for i in range(self.d):
            self.b[arm][i] += reward * context[i]

    def get_theta(self, arm: int) -> List[float]:
        """Return estimated linear coefficient vector for given arm."""
        return mat_vec(self.inv_a[arm], self.b[arm])


def simulate_environment():
    """Simulate personalization: recommend content based on user context."""
    random.seed(42)
    arm_names = ["Tech Article", "Finance News", "Sports Highlight"]
    n_arms = len(arm_names)
    # Context features: [bias=1.0, is_young, is_investor, is_weekend]
    n_features = 4

    # Ground-truth preference weights per arm
    true_theta = [
        [0.25, 0.50, 0.05, -0.10],  # Tech: favoured by youth
        [0.20, -0.15, 0.65, -0.15], # Finance: favoured by investors
        [0.30, 0.20, -0.20, 0.45],  # Sports: favoured on weekends
    ]

    policies = {
        "LinUCB (alpha=1.0)": DisjointLinUCB(n_arms, n_features, alpha=1.0),
        "Greedy (alpha=0.0)": DisjointLinUCB(n_arms, n_features, alpha=0.0),
        "Random Baseline": None,
    }

    rewards_accum = {name: 0.0 for name in policies}
    total_rounds = 1200
    history = {name: [] for name in policies}

    for t in range(1, total_rounds + 1):
        # Sample synthetic user context
        ctx = [
            1.0,
            1.0 if random.random() < 0.45 else 0.0,
            1.0 if random.random() < 0.30 else 0.0,
            1.0 if random.random() < 0.28 else 0.0,
        ]

        # Expected true reward for each arm given context
        true_rewards = [max(0.0, dot(w, ctx)) for w in true_theta]

        for pol_name, agent in policies.items():
            if agent is None:  # Random agent
                chosen_arm = random.randint(0, n_arms - 1)
            else:
                chosen_arm, _ = agent.select_arm(ctx)

            # Observed reward with zero-mean noise
            mean_r = true_rewards[chosen_arm]
            noise = random.gauss(0.0, 0.08)
            observed_reward = max(0.0, min(1.0, mean_r + noise))

            if agent is not None:
                agent.update(chosen_arm, ctx, observed_reward)

            rewards_accum[pol_name] += observed_reward
            if t % 300 == 0:
                history[pol_name].append(rewards_accum[pol_name])

    print("=" * 62)
    print(f"LinUCB Contextual Bandit Benchmark ({total_rounds} rounds)")
    print("=" * 62)
    print(f"{'Policy':<22} | {'Cumul. Reward':<14} | {'Avg Reward/Step'}")
    print("-" * 62)
    for name, total in rewards_accum.items():
        avg = total / total_rounds
        print(f"{name:<22} | {total:<14.2f} | {avg:.4f}")
    print("=" * 62)

    # Display estimated vs ground truth parameters for LinUCB
    linucb = policies["LinUCB (alpha=1.0)"]
    print("\nLearned vs Ground-Truth Feature Weights (LinUCB):")
    for a, name in enumerate(arm_names):
        estimated = [round(v, 3) for v in linucb.get_theta(a)]
        ground_truth = true_theta[a]
        print(f"  [{name}]")
        print(f"    True:      {ground_truth}")
        print(f"    Estimated: {estimated}")


if __name__ == "__main__":
    simulate_environment()
