from collections import defaultdict
from typing import Dict, List, Set, Tuple


class LouvainCommunityDetector:
    """Multi-level community detector maximizing Newman-Girvan modularity."""

    def __init__(self, edges: List[Tuple[int, int, float]]):
        self.original_adj: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))
        for u, v, w in edges:
            self.original_adj[u][v] += w
            if u != v:
                self.original_adj[v][u] += w
        self.nodes = sorted(self.original_adj.keys())

    def compute_modularity(self, partition: Dict[int, int]) -> float:
        """Calculates Newman-Girvan modularity Q for a given node partition."""
        m2 = sum(sum(nbrs.values()) for nbrs in self.original_adj.values())
        if m2 == 0:
            return 0.0
        degrees = {u: sum(nbrs.values()) for u, nbrs in self.original_adj.items()}
        q = 0.0
        for u, nbrs in self.original_adj.items():
            for v, w in nbrs.items():
                if partition[u] == partition[v]:
                    q += w - (degrees[u] * degrees[v]) / m2
        return q / m2

    def fit(self, max_levels: int = 10) -> Tuple[Dict[int, int], float]:
        """Runs Louvain multi-level optimization, returning partition and modularity."""
        current_adj = {u: dict(nbrs) for u, nbrs in self.original_adj.items()}
        node_map = {n: n for n in self.nodes}  # tracks original_node -> aggregated_node

        for _ in range(max_levels):
            comm, improved = self._optimize_level(current_adj)
            if not improved:
                break

            # Update mapping from original nodes to current aggregated community
            node_map = {n: comm[node_map[n]] for n in self.nodes}

            # Stop if no nodes merged into fewer communities
            if len(set(comm.values())) == len(current_adj):
                break

            # Contract graph into super-nodes (communities)
            current_adj = self._aggregate_graph(current_adj, comm)

        # Re-index community labels to contiguous integers 0..K-1
        unique_comms = sorted(set(node_map.values()))
        label_map = {c: idx for idx, c in enumerate(unique_comms)}
        final_partition = {n: label_map[node_map[n]] for n in self.nodes}
        final_q = self.compute_modularity(final_partition)
        return final_partition, final_q

    def _optimize_level(self, adj: Dict[int, Dict[int, float]]) -> Tuple[Dict[int, int], bool]:
        """Phase 1: Greedily move nodes to neighboring communities that maximize modularity gain."""
        nodes = list(adj.keys())
        degrees = {u: sum(adj[u].values()) for u in nodes}
        m2 = sum(degrees.values())
        if m2 == 0:
            return {u: u for u in nodes}, False

        comm = {u: u for u in nodes}
        sigma_tot = {u: degrees[u] for u in nodes}
        improved = False

        for _ in range(50):  # Maximum passes per level
            moved_in_pass = False
            for u in nodes:
                c_orig = comm[u]
                k_u = degrees[u]

                # Tally weights to each neighbor community
                comm_weights = defaultdict(float)
                for v, w in adj[u].items():
                    comm_weights[comm[v]] += w

                # Temporarily detach node u from current community
                sigma_tot[c_orig] -= k_u

                # Find community giving maximum positive modularity delta: ΔQ ~ k_in - (sigma_tot * k_u / 2m)
                best_comm = c_orig
                best_gain = comm_weights[c_orig] - (sigma_tot[c_orig] * k_u) / m2

                for c_cand, k_in in comm_weights.items():
                    gain = k_in - (sigma_tot[c_cand] * k_u) / m2
                    if gain > best_gain:
                        best_gain = gain
                        best_comm = c_cand

                # Re-assign node u
                comm[u] = best_comm
                sigma_tot[best_comm] += k_u

                if best_comm != c_orig:
                    moved_in_pass = True
                    improved = True

            if not moved_in_pass:
                break

        return comm, improved

    def _aggregate_graph(self, adj: Dict[int, Dict[int, float]], comm: Dict[int, int]) -> Dict[int, Dict[int, float]]:
        """Phase 2: Compress communities into super-nodes, accumulating internal and external weights."""
        new_adj = defaultdict(lambda: defaultdict(float))
        for u, nbrs in adj.items():
            cu = comm[u]
            for v, w in nbrs.items():
                cv = comm[v]
                new_adj[cu][cv] += w
        return {u: dict(nbrs) for u, nbrs in new_adj.items()}


def demo():
    print("=" * 65)
    print("LOUVAIN MODULARITY COMMUNITY DETECTION DEMO")
    print("=" * 65)

    # Construct a synthetic network with 3 dense clusters linked by bridges
    edges = []
    clusters = [
        ("Tech", [0, 1, 2, 3, 4]),
        ("Finance", [5, 6, 7, 8, 9]),
        ("Healthcare", [10, 11, 12, 13, 14]),
    ]

    # Intra-cluster dense connections (weight = 2.0)
    for _, members in clusters:
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                edges.append((members[i], members[j], 2.0))

    # Inter-cluster weak bridges (weight = 0.5)
    edges.append((4, 5, 0.5))    # Tech <-> Finance bridge
    edges.append((9, 10, 0.5))   # Finance <-> Healthcare bridge
    edges.append((14, 0, 0.5))   # Healthcare <-> Tech bridge

    detector = LouvainCommunityDetector(edges)
    partition, q_score = detector.fit()

    print(f"Total Nodes: {len(detector.nodes)} | Total Edges: {len(edges)}")
    print(f"Global Modularity (Q): {q_score:.4f} (strong community structure > 0.3)\n")

    # Group members by detected community
    detected_groups = defaultdict(list)
    for node, comm_id in partition.items():
        detected_groups[comm_id].append(node)

    print("Detected Communities:")
    print("-" * 65)
    for comm_id, members in sorted(detected_groups.items()):
        print(f"  Community {comm_id} (size {len(members):2d}): Nodes {members}")

    # Node-level partition preview
    print("\nNode Assignment Sample:")
    print("  Node ID  | Assigned Community")
    print("  " + "-" * 30)
    for node in sorted(partition.keys())[:8]:
        print(f"    {node:4d}   |       {partition[node]}")
    print("    ...")
    print("=" * 65)


if __name__ == "__main__":
    demo()
