from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple


class FlowNetwork:
    """Directed capacity network with Edmonds-Karp max-flow and min-cut computation."""

    def __init__(self) -> None:
        self.capacity: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.nodes: Set[str] = set()

    def add_edge(self, u: str, v: str, cap: float) -> None:
        """Add directed edge with capacity. Also initializes reverse residual edge."""
        self.nodes.update((u, v))
        self.capacity[u][v] += cap
        if v not in self.capacity or u not in self.capacity[v]:
            self.capacity[v][u] += 0.0

    def compute_max_flow_min_cut(self, source: str, sink: str) -> dict:
        """Runs Edmonds-Karp algorithm (BFS augmenting paths) to compute maximum flow
        and extracts the corresponding minimum s-t cut bottlenecks."""
        if source not in self.nodes or sink not in self.nodes:
            raise ValueError("Source and sink must exist in the network.")

        # Initialize residual capacities and net flows
        residual: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        flow: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for u in self.capacity:
            for v, cap in self.capacity[u].items():
                residual[u][v] = cap

        max_flow = 0.0

        while True:
            # BFS for the shortest augmenting path in terms of edge count
            parent: Dict[str, str] = {}
            visited: Set[str] = {source}
            queue: deque = deque([source])

            while queue and sink not in visited:
                curr = queue.popleft()
                for neighbor, res_cap in residual[curr].items():
                    if neighbor not in visited and res_cap > 1e-9:
                        visited.add(neighbor)
                        parent[neighbor] = curr
                        queue.append(neighbor)

            # If sink is not reachable, optimal flow has been reached
            if sink not in visited:
                break

            # Find bottleneck residual capacity along augmenting path
            path_bottleneck = float("inf")
            curr = sink
            while curr != source:
                prev = parent[curr]
                path_bottleneck = min(path_bottleneck, residual[prev][curr])
                curr = prev

            # Augment residual graph and update net flow
            curr = sink
            while curr != source:
                prev = parent[curr]
                residual[prev][curr] -= path_bottleneck
                residual[curr][prev] += path_bottleneck
                flow[prev][curr] += path_bottleneck
                flow[curr][prev] -= path_bottleneck
                curr = prev

            max_flow += path_bottleneck

        # Identify minimum cut via nodes reachable from source in residual graph
        reachable: Set[str] = {source}
        queue = deque([source])
        while queue:
            curr = queue.popleft()
            for neighbor, res_cap in residual[curr].items():
                if neighbor not in reachable and res_cap > 1e-9:
                    reachable.add(neighbor)
                    queue.append(neighbor)

        non_reachable = self.nodes - reachable

        # Cut edges cross from reachable (S) to non-reachable (T) with original capacity
        bottlenecks: List[Tuple[str, str, float, float]] = []
        for u in reachable:
            for v in self.capacity[u]:
                if v in non_reachable and self.capacity[u][v] > 0:
                    bottlenecks.append((u, v, self.capacity[u][v], flow[u][v]))

        # Filter clean positive flows for reporting
        active_flows = {
            u: {v: round(f, 3) for v, f in targets.items() if f > 1e-6}
            for u, targets in flow.items()
        }
        active_flows = {u: f for u, f in active_flows.items() if f}

        return {
            "max_flow": round(max_flow, 3),
            "min_cut_capacity": round(sum(cap for _, _, cap, _ in bottlenecks), 3),
            "source_partition": sorted(reachable),
            "sink_partition": sorted(non_reachable),
            "bottleneck_edges": bottlenecks,
            "active_flows": active_flows,
        }


if __name__ == "__main__":
    # Demo: Cloud Data Ingestion Network Pipeline
    # Ingest data from 'client_gateway' to 'data_lake'
    net = FlowNetwork()
    edges = [
        ("client_gateway", "edge_ingest_1", 14.0),
        ("client_gateway", "edge_ingest_2", 12.0),
        ("edge_ingest_1", "kafka_broker_a", 8.0),
        ("edge_ingest_1", "kafka_broker_b", 7.0),
        ("edge_ingest_2", "kafka_broker_b", 6.0),
        ("edge_ingest_2", "kafka_broker_c", 7.0),
        ("kafka_broker_a", "stream_worker_1", 10.0),
        ("kafka_broker_b", "stream_worker_1", 5.0),
        ("kafka_broker_b", "stream_worker_2", 6.0),
        ("kafka_broker_c", "stream_worker_2", 8.0),
        ("stream_worker_1", "data_lake", 11.0),
        ("stream_worker_2", "data_lake", 12.0),
    ]

    for u, v, cap in edges:
        net.add_edge(u, v, cap)

    source, sink = "client_gateway", "data_lake"
    result = net.compute_max_flow_min_cut(source, sink)

    print("=" * 60)
    print(" NETWORK FLOW & MIN-CUT BOTTLENECK ANALYSIS")
    print("=" * 60)
    print(f"Source: {source} -> Sink: {sink}")
    print(f"Maximum Network Throughput : {result['max_flow']} Gbps")
    print(f"Minimum Cut Capacity       : {result['min_cut_capacity']} Gbps")
    print("-" * 60)
    print("Partitions defined by Min-Cut:")
    print(f"  S (Source side): {', '.join(result['source_partition'])}")
    print(f"  T (Sink side)  : {', '.join(result['sink_partition'])}")
    print("-" * 60)
    print("Critical Bottleneck Edges (S -> T saturation):")
    for u, v, cap, used in result["bottleneck_edges"]:
        utilization = (used / cap) * 100
        print(f"  * {u} -> {v}: flow={used:.1f}/{cap:.1f} Gbps ({utilization:.0f}% utilized)")
    print("-" * 60)
    print("Active Flow Allocation:")
    for u, flows in sorted(result["active_flows"].items()):
        for v, f in sorted(flows.items()):
            print(f"  {u:16} -> {v:16} : {f:5.1f} Gbps")
    print("=" * 60)
