from collections import defaultdict
import math

class HarmonicLabelPropagator:
    """
    Semi-supervised node classification on graphs using the Harmonic Function formulation
    (Zhu & Ghahramani, 2002). Clamps known labels and diffuses label probabilities
    across weighted edges until convergence.
    """
    def __init__(self, max_iter: int = 100, tol: float = 1e-5):
        self.max_iter = max_iter
        self.tol = tol
        self.adj = defaultdict(dict)
        self.classes = []
        self.distributions = {}
        self.labeled_nodes = {}

    def add_edge(self, u, v, weight: float = 1.0):
        self.adj[u][v] = self.adj[u].get(v, 0.0) + weight
        self.adj[v][u] = self.adj[v].get(u, 0.0) + weight

    def fit(self, labeled_seeds: dict):
        self.labeled_nodes = dict(labeled_seeds)
        self.classes = sorted(list(set(labeled_seeds.values())))
        all_nodes = set(self.adj.keys()).union(self.labeled_nodes.keys())
        k = len(self.classes)

        # Initialize probability distributions
        self.distributions = {}
        for node in all_nodes:
            if node in self.labeled_nodes:
                c = self.labeled_nodes[node]
                self.distributions[node] = {cls: (1.0 if cls == c else 0.0) for cls in self.classes}
            else:
                self.distributions[node] = {cls: 1.0 / k for cls in self.classes}

        # Iterative harmonic propagation
        for it in range(1, self.max_iter + 1):
            max_delta = 0.0
            new_dist = {}

            for node in all_nodes:
                if node in self.labeled_nodes:
                    new_dist[node] = self.distributions[node]
                    continue

                neighbors = self.adj.get(node, {})
                total_weight = sum(neighbors.values())
                if total_weight == 0:
                    new_dist[node] = self.distributions[node]
                    continue

                # P(c|node) = sum_{v in N(node)} (w_nv / total_weight) * P(c|v)
                node_dist = {cls: 0.0 for cls in self.classes}
                for nbr, w in neighbors.items():
                    nbr_dist = self.distributions[nbr]
                    for cls in self.classes:
                        node_dist[cls] += (w / total_weight) * nbr_dist[cls]

                delta = max(abs(node_dist[cls] - self.distributions[node][cls]) for cls in self.classes)
                max_delta = max(max_delta, delta)
                new_dist[node] = node_dist

            self.distributions = new_dist
            if max_delta < self.tol:
                return it
        return self.max_iter

    def predict(self) -> dict:
        preds = {}
        for node, dist in self.distributions.items():
            preds[node] = max(dist.items(), key=lambda item: item[1])[0]
        return preds

    def entropy(self) -> dict:
        """Shannon entropy of class distributions; high entropy marks ambiguous boundary nodes."""
        ent = {}
        for node, dist in self.distributions.items():
            h = 0.0
            for p in dist.values():
                if p > 1e-12:
                    h -= p * math.log2(p)
            ent[node] = h
        return ent


def build_demo_network():
    """Generates a modular network across 3 domains: AI, Biotech, and Fintech with cross-boundary ties."""
    import random
    random.seed(42)
    clusters = {
        "AI": [f"AI_{i}" for i in range(1, 9)],
        "Bio": [f"Bio_{i}" for i in range(1, 9)],
        "Fin": [f"Fin_{i}" for i in range(1, 9)]
    }
    ground_truth = {}
    edges = []

    # Dense intra-cluster edges
    for label, nodes in clusters.items():
        for n in nodes:
            ground_truth[n] = label
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if random.random() < 0.55:
                    edges.append((nodes[i], nodes[j], 1.0))

    # Sparse inter-cluster bridge edges
    bridges = [("AI_7", "Bio_1"), ("AI_8", "Fin_1"), ("Bio_8", "Fin_7")]
    for u, v in bridges:
        edges.append((u, v, 0.6))

    return edges, ground_truth


def main():
    print("=" * 65)
    print(" Harmonic Label Propagation: Semi-Supervised Node Classifier")
    print("=" * 65)

    edges, ground_truth = build_demo_network()
    propagator = HarmonicLabelPropagator(max_iter=200, tol=1e-6)
    for u, v, w in edges:
        propagator.add_edge(u, v, w)

    # Seed with only 1 labeled node per community (3 labeled out of 24 total)
    seeds = {"AI_1": "AI", "Bio_1": "Bio", "Fin_1": "Fin"}
    unlabeled_count = len(ground_truth) - len(seeds)
    print(f"Total nodes: {len(ground_truth)} | Labeled seeds: {len(seeds)} | Unlabeled: {unlabeled_count}")
    print(f"Seeds provided: {seeds}\n")

    converged_iter = propagator.fit(seeds)
    print(f"Propagation converged in {converged_iter} iterations.\n")

    predictions = propagator.predict()
    entropies = propagator.entropy()

    # Evaluate accuracy on strictly unlabeled nodes
    correct = sum(1 for n in ground_truth if n not in seeds and predictions[n] == ground_truth[n])
    acc = (correct / unlabeled_count) * 100

    print("Sample Inferred Node Distributions:")
    print(f"{'Node':<10} {'True':<7} {'Pred':<7} {'Confidence (Distribution)':<32} {'Entropy'}")
    print("-" * 68)

    sample_nodes = ["AI_2", "AI_8", "Bio_3", "Bio_8", "Fin_2", "Fin_7"]
    for n in sample_nodes:
        dist_str = " ".join(f"{k}:{v:.2f}" for k, v in sorted(propagator.distributions[n].items()))
        print(f"{n:<10} {ground_truth[n]:<7} {predictions[n]:<7} {dist_str:<32} {entropies[n]:.3f}")

    print("-" * 68)
    print(f"Test Accuracy on unannotated nodes: {correct}/{unlabeled_count} ({acc:.1f}%)\n")

    # Identify highest-entropy nodes (structural boundary / bridging nodes)
    top_ambiguous = sorted(entropies.items(), key=lambda x: x[1], reverse=True)[:3]
    print("Detected Community Bridge Nodes (Highest Uncertainty):")
    for n, h in top_ambiguous:
        print(f"  Node {n} (True: {ground_truth[n]}): Entropy = {h:.4f} bits (boundary connector)")
    print("=" * 65)


if __name__ == "__main__":
    main()
