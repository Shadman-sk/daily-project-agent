import math
import random
from typing import List, Dict, Type


class Environment:
    """Bernoulli multi-armed bandit environment."""

    def __init__(self, probabilities: List[float]):
        self.probabilities = probabilities
        self.optimal_arm = max(range(len(probabilities)), key=lambda i: probabilities[i])
        self.optimal_rate = self.probabilities[self.optimal_arm]

    def pull(self, arm: int) -> int:
        return 1 if random.random() < self.probabilities[arm] else 0


class EpsilonGreedyAgent:
    """Balances exploration with epsilon chance and exploitation of sample means."""

    def __init__(self, num_arms: int, epsilon: float = 0.1):
        self.num_arms = num_arms
        self.epsilon = epsilon
        self.counts = [0] * num_arms
        self.values = [0.0] * num_arms

    def select_arm(self) -> int:
        if random.random() < self.epsilon or sum(self.counts) == 0:
            return random.randrange(self.num_arms)
        max_val = max(self.values)
        candidates = [i for i, v in enumerate(self.values) if v == max_val]
        return random.choice(candidates)

    def update(self, arm: int, reward: int) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class UCB1Agent:
    """Upper Confidence Bound (UCB1) algorithm using Hoeffding bounds."""

    def __init__(self, num_arms: int):
        self.num_arms = num_arms
        self.counts = [0] * num_arms
        self.values = [0.0] * num_arms
        self.total_pulls = 0

    def select_arm(self) -> int:
        # Ensure each arm is pulled at least once
        for arm in range(self.num_arms):
            if self.counts[arm] == 0:
                return arm
        self.total_pulls += 1
        ucb_values = [
            self.values[i] + math.sqrt((2.0 * math.log(self.total_pulls)) / self.counts[i])
            for i in range(self.num_arms)
        ]
        max_ucb = max(ucb_values)
        return random.choice([i for i, v in enumerate(ucb_values) if v == max_ucb])

    def update(self, arm: int, reward: int) -> None:
        self.counts[arm] += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class ThompsonSamplingAgent:
    """Bayesian Beta-Bernoulli posterior sampling agent."""

    def __init__(self, num_arms: int):
        self.num_arms = num_arms
        self.alpha = [1.0] * num_arms  # Prior successes
        self.beta = [1.0] * num_arms   # Prior failures
        self.counts = [0] * num_arms

    def select_arm(self) -> int:
        samples = [
            random.betavariate(self.alpha[i], self.beta[i])
            for i in range(self.num_arms)
        ]
        max_sample = max(samples)
        return random.choice([i for i, s in enumerate(samples) if s == max_sample])

    def update(self, arm: int, reward: int) -> None:
        self.counts[arm] += 1
        if reward == 1:
            self.alpha[arm] += 1.0
        else:
            self.beta[arm] += 1.0


def run_simulation(env: Environment, agent_cls: Type, rounds: int, **agent_kwargs) -> Dict:
    agent = agent_cls(len(env.probabilities), **agent_kwargs)
    total_reward = 0
    regret = 0.0
    regret_history = []

    for t in range(1, rounds + 1):
        arm = agent.select_arm()
        reward = env.pull(arm)
        agent.update(arm, reward)

        total_reward += reward
        regret += (env.optimal_rate - env.probabilities[arm])
        if t % (rounds // 5) == 0 or t == rounds:
            regret_history.append((t, regret))

    return {
        "agent": agent_cls.__name__,
        "total_reward": total_reward,
        "total_regret": regret,
        "counts": agent.counts,
        "regret_history": regret_history,
    }


def main():
    random.seed(42)

    # Realistic conversion rate scenario (5 ad/marketing variants)
    true_rates = [0.04, 0.12, 0.35, 0.08, 0.22]
    rounds = 2500
    env = Environment(true_rates)

    print("=" * 68)
    print(" MULTI-ARMED BANDIT POLICY EVALUATION")
    print(f" True Arm Conversion Rates: {true_rates}")
    print(f" Optimal Arm: #{env.optimal_arm} (Rate: {env.optimal_rate * 100:.1f}%), Rounds: {rounds}")
    print("=" * 68)

    experiments = [
        ("Epsilon-Greedy (eps=0.1)", EpsilonGreedyAgent, {"epsilon": 0.1}),
        ("UCB1 (Hoeffding Bound)", UCB1Agent, {}),
        ("Thompson Sampling (Beta Prior)", ThompsonSamplingAgent, {}),
    ]

    results = []
    for label, agent_cls, kwargs in experiments:
        res = run_simulation(env, agent_cls, rounds, **kwargs)
        res["label"] = label
        results.append(res)

    # Summary Table
    print(f"\n{'Policy':<30} | {'Total Reward':<12} | {'Regret':<10} | {'Opt Arm Pulls':<14}")
    print("-" * 72)
    for r in results:
        opt_pulls = r['counts'][env.optimal_arm]
        opt_pct = (opt_pulls / rounds) * 100
        print(f"{r['label']:<30} | {r['total_reward']:<12} | {r['total_regret']:<10.2f} | "
              f"{opt_pulls} ({opt_pct:.1f}%)")

    # Arm Allocation Visualizer
    print("\n" + "=" * 68)
    print(" ARM ALLOCATION BREAKDOWN (% OF TOTAL BUDGET)")
    print("=" * 68)
    for r in results:
        print(f"\n{r['label']}:")
        for i, count in enumerate(r["counts"]):
            pct = (count / rounds) * 100
            bar = "#" * int(pct // 2)
            marker = "* (Best)" if i == env.optimal_arm else ""
            print(f"  Arm {i} ({env.probabilities[i]:.2f}): {pct:5.1f}% | {bar:<25} {marker}")


if __name__ == "__main__":
    main()
