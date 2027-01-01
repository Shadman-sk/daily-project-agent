"""Tarjan's Strongly Connected Components (SCC) and Condensation Graph.

Identifies cyclic dependencies in directed graphs in linear O(V + E) time,
contracts components into a Directed Acyclic Graph (DAG), and computes
parallel execution stages.
"""

from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple


class DirectedGraph:
    def __init__(self) -> None:
        self.adj: Dict[str, List[str]] = defaultdict(list)
        self.nodes: Set[str] = set()

    def add_edge(self, u: str, v: str) -> None:
        """Adds a directed edge u -> v (meaning u depends on or leads to v)."""
        self.nodes.add(u)
        self.nodes.add(v)
        self.adj[u].append(v)

    def tarjan_scc(self) -> List[List[str]]:
        """Computes SCCs using Tarjan's depth-first search algorithm.
        
        Returns SCCs in reverse topological order of the condensation DAG.
        """
        index = 0
        indices: Dict[str, int] = {}
        lowlink: Dict[str, int] = {}
        stack: List[str] = []
        on_stack: Set[str] = set()
        sccs: List[List[str]] = []

        def strongconnect(v: str) -> None:
            nonlocal index
            indices[v] = lowlink[v] = index
            index += 1
            stack.append(v)
            on_stack.add(v)

            for w in self.adj[v]:
                if w not in indices:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])

            if lowlink[v] == indices[v]:
                scc: List[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    scc.append(w)
                    if w == v:
                        break
                sccs.append(scc)

        for node in sorted(self.nodes):
            if node not in indices:
                strongconnect(node)

        return sccs

    def condensation_dag(self) -> Tuple[List[List[str]], Dict[int, Set[int]]]:
        """Condenses each SCC into a single super-node, yielding a DAG.
        
        Returns:
            components: list of SCC lists in topological order.
            dag_adj: adjacency mapping component_idx -> set of downstream component_idx.
        """
        raw_sccs = self.tarjan_scc()
        # Tarjan produces components in reverse topological order, so reverse for top-sort
        components = list(reversed(raw_sccs))

        node_to_comp: Dict[str, int] = {}
        for comp_id, comp in enumerate(components):
            for node in comp:
                node_to_comp[node] = comp_id

        dag_adj: Dict[int, Set[int]] = {i: set() for i in range(len(components))}
        for u in self.nodes:
            u_comp = node_to_comp[u]
            for v in self.adj[u]:
                v_comp = node_to_comp[v]
                if u_comp != v_comp:
                    dag_adj[u_comp].add(v_comp)

        return components, dag_adj

    def compute_execution_stages(self) -> List[List[List[str]]]:
        """Groups condensed components into parallel execution stages (Kahn's level-by-level)."""
        components, dag_adj = self.condensation_dag()
        num_comps = len(components)
        in_degree = [0] * num_comps

        for u in range(num_comps):
            for v in dag_adj[u]:
                in_degree[v] += 1

        queue = deque([i for i, deg in enumerate(in_degree) if deg == 0])
        stages: List[List[List[str]]] = []

        while queue:
            stage_nodes = list(queue)
            queue.clear()
            stages.append([components[idx] for idx in stage_nodes])

            for u in stage_nodes:
                for v in dag_adj[u]:
                    in_degree[v] -= 1
                    if in_degree[v] == 0:
                        queue.append(v)

        return stages


def main() -> None:
    print("=" * 65)
    print("Tarjan's SCC & Condensation Graph: Dependency Pipeline Demo")
    print("=" * 65)

    graph = DirectedGraph()
    # Edge u -> v represents: task u produces output needed by task v
    edges = [
        ("core-types", "db-client"),
        ("core-types", "crypto-utils"),
        ("crypto-utils", "auth-service"),
        ("db-client", "auth-service"),
        # Circular dependency microservice cluster: inventory <-> billing <-> order
        ("auth-service", "order-service"),
        ("order-service", "billing-service"),
        ("billing-service", "inventory-service"),
        ("inventory-service", "order-service"),  # Cycle completed
        # Downstream services
        ("billing-service", "analytics-pipeline"),
        ("order-service", "notification-worker"),
        ("analytics-pipeline", "dashboard-ui"),
        ("notification-worker", "dashboard-ui"),
    ]

    for u, v in edges:
        graph.add_edge(u, v)

    print(f"Loaded dependency graph with {len(graph.nodes)} services and {len(edges)} links.\n")

    # 1. Detect SCCs
    raw_sccs = graph.tarjan_scc()
    cycles = [scc for scc in raw_sccs if len(scc) > 1 or scc[0] in graph.adj[scc[0]]]

    print("--- Strongly Connected Components (SCCs) ---")
    for i, scc in enumerate(raw_sccs):
        status = "[CYCLE DETECTED]" if len(scc) > 1 else "[Acyclic]"
        print(f"  SCC #{i + 1:02d} {status:18s}: {', '.join(sorted(scc))}")

    print(f"\nTotal SCCs found: {len(raw_sccs)} (Cyclic clusters: {len(cycles)})")
    for cycle in cycles:
        print(f"  Mutual dependency cycle: {' -> '.join(cycle)} -> {cycle[0]}")

    # 2. Condensation and Parallel Execution Stages
    stages = graph.compute_execution_stages()
    print("\n--- Topological Parallel Execution Schedule (DAG Stages) ---")
    for step, stage in enumerate(stages, 1):
        formatted_units = []
        for comp in stage:
            if len(comp) > 1:
                formatted_units.append(f"BUNDLE({'+'.join(sorted(comp))})")
            else:
                formatted_units.append(comp[0])
        print(f"  Stage {step}: {', '.join(formatted_units)}")

    print("\nDone. Graph successfully condensed and scheduled.")


if __name__ == "__main__":
    main()
