"""
Bradley-Terry Pairwise Preference Ranker

Estimates latent skill/preference parameters from head-to-head comparison
outcomes (e.g., sports, games, LLM arena evaluations, recommendation ranking)
using the iterative Minorization-Maximization (MM) maximum likelihood algorithm.
"""

import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple


class BradleyTerryModel:
    """Fits a Bradley-Terry model for pairwise preferences: P(i beats j) = pi_i / (pi_i + pi_j)."""

    def __init__(self, smoothing: float = 1e-3):
        self.smoothing = smoothing  # Laplace prior to handle zero/undefeated records
        self.wins: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.items: List[str] = []
        self.pi: Dict[str, float] = {}  # Latent abilities

    def add_match(self, winner: str, loser: str, count: float = 1.0) -> None:
        """Record one or more victories of 'winner' over 'loser'."""
        self.wins[winner][loser] += count
        # Ensure items exist in tracker
        _ = self.wins[loser] 

    def fit(self, max_iter: int = 100, tol: float = 1e-6) -> List[float]:
        """Fit ability parameters using Hunter's Minorization-Maximization (MM) algorithm."""
        self.items = sorted(list(self.wins.keys()))
        n = len(self.items)
        if n < 2:
            raise ValueError("Need at least 2 distinct items to rank.")

        # Symmetrize total matches table and total wins per item
        N: Dict[Tuple[str, str], float] = {}
        W: Dict[str, float] = {}

        for i in self.items:
            total_w = 0.0
            for j in self.items:
                if i == j:
                    continue
                w_ij = self.wins[i].get(j, 0.0) + self.smoothing
                w_ji = self.wins[j].get(i, 0.0) + self.smoothing
                N[(i, j)] = w_ij + w_ji
                total_w += w_ij
            W[i] = total_w

        # Initialize abilities uniformly
        pi = {item: 1.0 / n for item in self.items}
        history: List[float] = [self._log_likelihood(pi)]

        for _ in range(max_iter):
            new_pi: Dict[str, float] = {}
            for i in self.items:
                denom = 0.0
                for j in self.items:
                    if i == j:
                        continue
                    denom += N[(i, j)] / (pi[i] + pi[j])
                new_pi[i] = W[i] / denom if denom > 0 else pi[i]

            # Normalize so abilities sum to 1.0
            total = sum(new_pi.values())
            new_pi = {k: v / total for k, v in new_pi.items()}

            # Convergence check
            max_delta = max(abs(new_pi[i] - pi[i]) for i in self.items)
            pi = new_pi
            history.append(self._log_likelihood(pi))
            if max_delta < tol:
                break

        self.pi = pi
        return history

    def _log_likelihood(self, pi: Dict[str, float]) -> float:
        """Computes log-likelihood of observed comparisons given abilities pi."""
        ll = 0.0
        for i in self.items:
            for j in self.items:
                if i >= j:
                    continue
                w_ij = self.wins[i].get(j, 0.0) + self.smoothing
                w_ji = self.wins[j].get(i, 0.0) + self.smoothing
                total_pair = pi[i] + pi[j]
                if total_pair > 0:
                    ll += w_ij * math.log(pi[i] / total_pair)
                    ll += w_ji * math.log(pi[j] / total_pair)
        return ll

    def predict_win_prob(self, item_a: str, item_b: str) -> float:
        """Predict probability that item_a beats item_b."""
        pa, pb = self.pi[item_a], self.pi[item_b]
        return pa / (pa + pb)

    def to_elo_scale(self, baseline: float = 1500.0, scale: float = 400.0) -> Dict[str, float]:
        """Converts latent log-abilities to an Elo-compatible rating scale."""
        # Elo difference: 400 * log10(pi_a / pi_b)
        # Anchor median/mean to baseline rating
        mean_log_pi = sum(math.log10(v) for v in self.pi.values()) / len(self.pi)
        return {
            item: round(baseline + scale * (math.log10(v) - mean_log_pi), 1)
            for item, v in self.pi.items()
        }

    def leaderboard(self) -> List[Tuple[str, float, float]]:
        """Returns ranked items as (name, latent_prob_weight, elo_rating)."""
        elo = self.to_elo_scale()
        ranked = sorted(self.items, key=lambda k: self.pi[k], reverse=True)
        return [(k, self.pi[k], elo[k]) for k in ranked]


def main():
    print("=" * 62)
    print(" Bradley-Terry Pairwise Preference Ranker (LLM Arena Demo)")
    print("=" * 62)

    # Simulated head-to-head match results between LLMs
    matches = [
        ("Claude-3.5-Sonnet", "GPT-4o", 58),
        ("GPT-4o", "Claude-3.5-Sonnet", 52),
        ("Claude-3.5-Sonnet", "Llama-3.1-70B", 74),
        ("Llama-3.1-70B", "Claude-3.5-Sonnet", 26),
        ("GPT-4o", "Llama-3.1-70B", 69),
        ("Llama-3.1-70B", "GPT-4o", 31),
        ("Llama-3.1-70B", "Mistral-Large-2", 55),
        ("Mistral-Large-2", "Llama-3.1-70B", 45),
        ("Claude-3.5-Sonnet", "Mistral-Large-2", 79),
        ("Mistral-Large-2", "Claude-3.5-Sonnet", 21),
        ("GPT-4o", "Mistral-Large-2", 72),
        ("Mistral-Large-2", "GPT-4o", 28),
        ("Mistral-Large-2", "Gemma-2-9B", 64),
        ("Gemma-2-9B", "Mistral-Large-2", 36),
        ("Llama-3.1-70B", "Gemma-2-9B", 70),
        ("Gemma-2-9B", "Llama-3.1-70B", 30),
    ]

    model = BradleyTerryModel(smoothing=0.01)
    for winner, loser, count in matches:
        model.add_match(winner, loser, count=count)

    ll_history = model.fit()
    print(f"\nFitting converged in {len(ll_history) - 1} iterations.")
    print(f"Initial Log-Likelihood: {ll_history[0]:.2f}")
    print(f"Final Log-Likelihood:   {ll_history[-1]:.2f}")

    print("\n--- Arena Leaderboard ---")
    print(f"{'Rank':<5} {'Model':<22} {'Weight (pi)':<14} {'Rating (Elo)':<12}")
    print("-" * 55)
    board = model.leaderboard()
    for idx, (name, weight, elo) in enumerate(board, start=1):
        print(f"{idx:<5} {name:<22} {weight:<14.4f} {elo:<12.1f}")

    print("\n--- Predicted Head-to-Head Win Odds ---")
    for idx_a in range(len(board)):
        for idx_b in range(idx_a + 1, len(board)):
            a, b = board[idx_a][0], board[idx_b][0]
            prob = model.predict_win_prob(a, b)
            print(f"  {a:<20} vs {b:<20} -> {prob * 100:5.1f}% win prob")


if __name__ == "__main__":
    main()
