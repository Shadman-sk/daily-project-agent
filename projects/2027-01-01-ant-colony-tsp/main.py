"""Ant Colony Optimization (ACO) algorithm for the Traveling Salesperson Problem (TSP)."""

import math
import random
from typing import List, Tuple


class AntColonyTSP:
    """Solves symmetric Traveling Salesperson Problem using Ant System metaheuristic."""

    def __init__(
        self,
        coords: List[Tuple[float, float]],
        n_ants: int = 20,
        n_iterations: int = 50,
        alpha: float = 1.0,
        beta: float = 3.0,
        rho: float = 0.4,
        q: float = 100.0,
        seed: int = 42,
    ):
        self.coords = coords
        self.n_cities = len(coords)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha  # Pheromone weight
        self.beta = beta    # Distance heuristic weight (visibility)
        self.rho = rho      # Evaporation rate (0 < rho < 1)
        self.q = q          # Pheromone deposit factor
        self.rng = random.Random(seed)

        # Compute distance matrix and visibility matrix (eta = 1 / d)
        self.dist = [
            [
                math.hypot(coords[i][0] - coords[j][0], coords[i][1] - coords[j][1])
                for j in range(self.n_cities)
            ]
            for i in range(self.n_cities)
        ]
        self.eta = [
            [
                (1.0 / self.dist[i][j]) if i != j and self.dist[i][j] > 0 else 0.0
                for j in range(self.n_cities)
            ]
            for i in range(self.n_cities)
        ]
        # Initialize pheromone matrix to a baseline value
        self.tau = [[1.0 for _ in range(self.n_cities)] for _ in range(self.n_cities)]

    def tour_length(self, tour: List[int]) -> float:
        """Calculates total round-trip Euclidean distance of a tour."""
        length = sum(self.dist[tour[i]][tour[(i + 1) % self.n_cities]] for i in range(self.n_cities))
        return length

    def _construct_tour(self) -> List[int]:
        """Constructs a tour for a single ant using roulette-wheel selection."""
        start = self.rng.randrange(self.n_cities)
        tour = [start]
        unvisited = set(range(self.n_cities)) - {start}

        current = start
        while unvisited:
            weights = []
            candidates = list(unvisited)
            for nxt in candidates:
                p = (self.tau[current][nxt] ** self.alpha) * (self.eta[current][nxt] ** self.beta)
                weights.append(p)

            # Weighted random selection based on pheromone and visibility
            chosen = self.rng.choices(candidates, weights=weights, k=1)[0]
            tour.append(chosen)
            unvisited.remove(chosen)
            current = chosen

        return tour

    def solve(self) -> Tuple[List[int], float, List[float]]:
        """Runs the ACO optimization loop returning best tour, best length, and history."""
        best_tour: List[int] = []
        best_length = float("inf")
        history: List[float] = []

        for _ in range(self.n_iterations):
            all_tours = [self._construct_tour() for _ in range(self.n_ants)]
            tour_lengths = [self.tour_length(t) for t in all_tours]

            for t, l in zip(all_tours, tour_lengths):
                if l < best_length:
                    best_length = l
                    best_tour = t

            history.append(best_length)

            # Evaporate pheromones
            for i in range(self.n_cities):
                for j in range(self.n_cities):
                    self.tau[i][j] *= (1.0 - self.rho)

            # Deposit pheromones based on tours completed this iteration
            for tour, length in zip(all_tours, tour_lengths):
                delta = self.q / length
                for i in range(self.n_cities):
                    u, v = tour[i], tour[(i + 1) % self.n_cities]
                    self.tau[u][v] += delta
                    self.tau[v][u] += delta

        return best_tour, best_length, history


def main():
    # Generate 16 cities equally spaced on a circle of radius 100 centered at (100, 100)
    # Ground-truth optimal tour traverses the circle in order.
    n_cities = 16
    radius = 100.0
    true_order = list(range(n_cities))
    circle_coords = [
        (
            round(100.0 + radius * math.cos(2 * math.pi * k / n_cities), 2),
            round(100.0 + radius * math.sin(2 * math.pi * k / n_cities), 2),
        )
        for k in range(n_cities)
    ]

    # Optimal polygon perimeter: 2 * n * R * sin(pi / n)
    optimal_length = 2 * n_cities * radius * math.sin(math.pi / n_cities)

    # Shuffle cities to present an unsorted input to the solver
    perm = list(range(n_cities))
    random.Random(1337).shuffle(perm)
    shuffled_coords = [circle_coords[i] for i in perm]

    print(f"Solving TSP for {n_cities} cities arranged along a circular benchmark...")
    print(f"Theoretical optimal tour length: {optimal_length:.2f}\n")

    aco = AntColonyTSP(shuffled_coords, n_ants=24, n_iterations=40, alpha=1.0, beta=3.5, rho=0.35, seed=7)
    best_tour, best_length, history = aco.solve()

    # Display convergence milestones
    print("Iteration Progress:")
    print(f"  Iter  1: Best Length = {history[0]:.2f}")
    milestones = [5, 10, 20, 30, 40]
    for m in milestones:
        if m <= len(history):
            print(f"  Iter {m:2d}: Best Length = {history[m - 1]:.2f}")

    optimality_gap = ((best_length - optimal_length) / optimal_length) * 100.0
    print("\n--- Results ---")
    print(f"Discovered Tour Length:  {best_length:.2f}")
    print(f"Optimal Polygon Length:   {optimal_length:.2f}")
    print(f"Optimality Gap:           {optimality_gap:+.2f}%")
    print(f"Tour Sequence:            {' -> '.join(map(str, best_tour[:8]))} -> ... (total {len(best_tour)} stops)")


if __name__ == "__main__":
    main()
