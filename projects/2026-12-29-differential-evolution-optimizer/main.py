"""Differential Evolution (DE/rand/1/bin) Global Optimizer.

A gradient-free heuristic optimizer for continuous multimodal and non-convex
objective functions with bound constraints.
"""

from dataclasses import dataclass
import math
import random
from typing import Callable, List, Sequence, Tuple


@dataclass
class OptimizeResult:
    x: List[float]
    fun: float
    nit: int
    n_evals: int
    success: bool
    history: List[float]


class DifferentialEvolution:
    """Differential Evolution optimizer with DE/rand/1/bin strategy."""

    def __init__(
        self,
        bounds: Sequence[Tuple[float, float]],
        pop_size: int = 35,
        f_mut: float = 0.8,
        cr: float = 0.85,
        max_iter: int = 200,
        tol: float = 1e-7,
        seed: int = 42,
    ):
        self.bounds = list(bounds)
        self.dim = len(self.bounds)
        self.pop_size = max(pop_size, 4)
        self.f_mut = f_mut  # Differential weight (mutation factor)
        self.cr = cr        # Crossover probability
        self.max_iter = max_iter
        self.tol = tol
        self.rng = random.Random(seed)

    def _init_population(self) -> List[List[float]]:
        """Initialize individuals uniformly within parameter bounds."""
        pop = []
        for _ in range(self.pop_size):
            ind = [
                self.rng.uniform(low, high)
                for low, high in self.bounds
            ]
            pop.append(ind)
        return pop

    def _clamp(self, ind: List[float]) -> List[float]:
        """Project candidate solution into feasible search bounds."""
        return [
            min(high, max(low, val))
            for val, (low, high) in zip(ind, self.bounds)
        ]

    def minimize(self, func: Callable[[Sequence[float]], float]) -> OptimizeResult:
        """Run DE search to minimize the given objective function."""
        pop = self._init_population()
        fitness = [func(ind) for ind in pop]
        n_evals = self.pop_size

        # Identify initial best
        best_idx = min(range(self.pop_size), key=lambda i: fitness[i])
        best_score = fitness[best_idx]
        best_x = list(pop[best_idx])
        history = [best_score]

        for gen in range(1, self.max_iter + 1):
            for i in range(self.pop_size):
                # Sample 3 distinct candidates different from current index i
                candidates = [idx for idx in range(self.pop_size) if idx != i]
                r1, r2, r3 = self.rng.sample(candidates, 3)

                # Mutation: mutant = r1 + F * (r2 - r3)
                donor = [
                    pop[r1][d] + self.f_mut * (pop[r2][d] - pop[r3][d])
                    for d in range(self.dim)
                ]
                donor = self._clamp(donor)

                # Binomial crossover
                # Ensure at least one dimension is inherited from donor (j_rand)
                j_rand = self.rng.randrange(self.dim)
                trial = [
                    donor[d] if self.rng.random() < self.cr or d == j_rand else pop[i][d]
                    for d in range(self.dim)
                ]

                trial_fit = func(trial)
                n_evals += 1

                # Selection: greedy replacement
                if trial_fit <= fitness[i]:
                    pop[i] = trial
                    fitness[i] = trial_fit
                    if trial_fit < best_score:
                        best_score = trial_fit
                        best_x = list(trial)

            history.append(best_score)
            if best_score <= self.tol:
                return OptimizeResult(best_x, best_score, gen, n_evals, True, history)

        return OptimizeResult(best_x, best_score, self.max_iter, n_evals, best_score <= self.tol, history)


# --- Benchmark Functions ---

def rastrigin(x: Sequence[float]) -> float:
    """Multimodal test function with widespread local minima; global min at origin."""
    d = len(x)
    return 10.0 * d + sum(xi ** 2 - 10.0 * math.cos(2.0 * math.pi * xi) for xi in x)


def rosenbrock(x: Sequence[float]) -> float:
    """Valley-shaped non-convex banana function; global min at (1, ..., 1)."""
    return sum(100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2 for i in range(len(x) - 1))


def ackley(x: Sequence[float]) -> float:
    """Nearly flat multimodal surface with steep global well at origin."""
    d = len(x)
    sum1 = sum(xi ** 2 for xi in x)
    sum2 = sum(math.cos(2.0 * math.pi * xi) for xi in x)
    term1 = -20.0 * math.exp(-0.2 * math.sqrt(sum1 / d))
    term2 = -math.exp(sum2 / d)
    return term1 + term2 + 20.0 + math.e


def main() -> None:
    benchmarks = [
        ("Rastrigin (5D)", rastrigin, [(-5.12, 5.12)] * 5, [0.0] * 5, 0.0),
        ("Rosenbrock (4D)", rosenbrock, [(-3.0, 3.0)] * 4, [1.0] * 4, 0.0),
        ("Ackley (3D)", ackley, [(-32.0, 32.0)] * 3, [0.0] * 3, 0.0),
    ]

    print("=== Differential Evolution (DE/rand/1/bin) Optimizer ===\n")
    for name, fn, bounds, true_opt, true_min in benchmarks:
        dim = len(bounds)
        de = DifferentialEvolution(bounds=bounds, pop_size=40, f_mut=0.8, cr=0.85, max_iter=250, seed=123)
        res = de.minimize(fn)

        print(f"Problem: {name}")
        print(f"  Target min value : {true_min:.6f} at {true_opt}")
        print(f"  Generations      : {res.nit} (Evaluations: {res.n_evals})")
        print(f"  Best value found : {res.fun:.8e}")
        formatted_x = [f"{xi:+.5f}" for xi in res.x]
        print(f"  Best coordinates : [{', '.join(formatted_x)}]")

        # Convergence summary (sample 5 progress steps)
        step = max(1, len(res.history) // 4)
        milestones = [res.history[i] for i in range(0, len(res.history), step)][:5]
        history_str = " -> ".join(f"{h:.2e}" for h in milestones)
        print(f"  Convergence trail: {history_str}")
        print("-" * 60)


if __name__ == "__main__":
    main()
