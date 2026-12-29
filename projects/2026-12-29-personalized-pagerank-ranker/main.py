from collections import defaultdict
from typing import Dict, Hashable, List, Optional, Set


class PersonalizedPageRank:
    """Personalized PageRank (Random Walk with Restart) on directed graphs."""

    def __init__(self, damping: float = 0.85, tol: float = 1e-7, max_iter: int = 100):
        self.damping = damping
        self.tol = tol
        self.max_iter = max_iter
        self.adj: Dict[Hashable, Dict[Hashable, float]] = defaultdict(dict)
        self.nodes: Set[Hashable] = set()

    def add_edge(self, u: Hashable, v: Hashable, weight: float = 1.0, bidirectional: bool = False) -> None:
        self.nodes.add(u)
        self.nodes.add(v)
        self.adj[u][v] = self.adj[u].get(v, 0.0) + weight
        if bidirectional:
            self.adj[v][u] = self.adj[v].get(u, 0.0) + weight

    def rank(self, seeds: Optional[Dict[Hashable, float]] = None) -> Dict[Hashable, float]:
        """Compute stationary distribution. If seeds is None, performs standard PageRank."""
        if not self.nodes:
            return {}

        n = len(self.nodes)
        # Normalize seed / teleportation distribution
        if seeds is None:
            p_vector = {node: 1.0 / n for node in self.nodes}
        else:
            total_seed_weight = sum(seeds.values())
            p_vector = {node: seeds.get(node, 0.0) / total_seed_weight for node in self.nodes}

        # Out-degree sums and dangling node identification
        out_weights = {u: sum(neighbors.values()) for u, neighbors in self.adj.items()}
        dangling = [u for u in self.nodes if out_weights.get(u, 0.0) == 0.0]

        # Initialize ranks uniformly with the personalization vector
        rank = dict(p_vector)

        for _ in range(self.max_iter):
            # Mass leaked from nodes with no outgoing edges
            dangling_mass = sum(rank[u] for u in dangling)
            teleport_pool = (1.0 - self.damping) + (self.damping * dangling_mass)

            # Redistribute base teleportation pool
            new_rank = {u: teleport_pool * p_vector[u] for u in self.nodes}

            # Propagate probability mass across outgoing transitions
            for u, neighbors in self.adj.items():
                w_sum = out_weights[u]
                if w_sum > 0:
                    flow = self.damping * rank[u] / w_sum
                    for v, w in neighbors.items():
                        new_rank[v] += flow * w

            # Check L1 convergence
            delta = sum(abs(new_rank[u] - rank[u]) for u in self.nodes)
            rank = new_rank
            if delta < self.tol:
                break

        return rank

    def top_k(self, seeds: Optional[Dict[Hashable, float]] = None, k: int = 5, exclude_seeds: bool = False) -> List[tuple]:
        scores = self.rank(seeds)
        if exclude_seeds and seeds:
            scores = {node: score for node, score in scores.items() if node not in seeds}
        sorted_nodes = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return sorted_nodes[:k]


if __name__ == "__main__":
    # Demo: Tech community graph with developers, repositories, and skill tags
    ppr = PersonalizedPageRank(damping=0.85)

    # Graph edges: (entity, entity, weight, bidirectional)
    edges = [
        # Alice is deeply connected to ML & Python
        ("Alice", "PyTorch", 3.0, True),
        ("Alice", "repo:transformer", 2.0, True),
        ("repo:transformer", "PyTorch", 2.0, True),
        ("repo:transformer", "Python", 1.0, True),
        # Bob is focused on Web frontend
        ("Bob", "React", 3.0, True),
        ("Bob", "repo:dashboard", 2.0, True),
        ("repo:dashboard", "React", 2.0, True),
        ("repo:dashboard", "TypeScript", 1.0, True),
        # Carol bridges ML and Backend with Python & FastAPI
        ("Carol", "Python", 2.0, True),
        ("Carol", "FastAPI", 2.0, True),
        ("Carol", "repo:inference-api", 2.0, True),
        ("repo:inference-api", "FastAPI", 2.0, True),
        ("repo:inference-api", "PyTorch", 1.0, True),
        # Dave connects Backend and Frontend
        ("Dave", "FastAPI", 2.0, True),
        ("Dave", "repo:dashboard", 1.0, True),
    ]

    for u, v, w, bi in edges:
        ppr.add_edge(u, v, weight=w, bidirectional=bi)

    print("=" * 62)
    print("1. GLOBAL PAGERANK (Overall Graph Authority)")
    print("=" * 62)
    for node, score in ppr.top_k(seeds=None, k=6):
        print(f"  {node:<22} Score: {score:.5f}")

    print("\n" + "=" * 62)
    print("2. PERSONALIZED PAGERANK: Seeded at 'Alice' (ML Focus)")
    print("=" * 62)
    alice_recs = ppr.top_k(seeds={"Alice": 1.0}, k=5, exclude_seeds=True)
    for node, score in alice_recs:
        print(f"  {node:<22} Relevance: {score:.5f}")

    print("\n" + "=" * 62)
    print("3. PERSONALIZED PAGERANK: Seeded at 'Bob' (Frontend Focus)")
    print("=" * 62)
    bob_recs = ppr.top_k(seeds={"Bob": 1.0}, k=5, exclude_seeds=True)
    for node, score in bob_recs:
        print(f"  {node:<22} Relevance: {score:.5f}")

    print("\n" + "=" * 62)
    print("4. COLLABORATOR RECOMMENDATION FOR ALICE (People only)")
    print("=" * 62)
    scores_alice = ppr.rank(seeds={"Alice": 1.0})
    people = ["Bob", "Carol", "Dave"]
    ranked_people = sorted([(p, scores_alice[p]) for p in people], key=lambda x: x[1], reverse=True)
    for person, score in ranked_people:
        print(f"  {person:<22} Affiliation Score: {score:.5f}")
