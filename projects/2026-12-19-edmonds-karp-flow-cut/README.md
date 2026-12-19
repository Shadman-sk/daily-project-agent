# Edmonds-Karp Max-Flow and Min-Cut Analyzer

A lightweight, self-contained implementation of the classic **Edmonds-Karp algorithm** ($O(V E^2)$) using standard Python.

It computes the maximum flow through any directed network and identifies the **minimum s-t cut**—the exact bottleneck edges where increasing capacity yields the highest throughput gain.

## Features

- **Pure Standard Library**: Zero external dependencies (`collections.deque` and `collections.defaultdict`).
- **Max-Flow & Min-Cut Equivalence**: Computes max flow and extracts the reachable partition $S$ and non-reachable partition $T$.
- **Bottleneck Detection**: Pinpoints fully saturated boundary edges limiting total throughput.
- **Clean Flow Routing**: Produces edge-level flow routing tables.

## How to Run

```bash
python main.py
```

## Example Output

```text
============================================================
 NETWORK FLOW & MIN-CUT BOTTLENECK ANALYSIS
============================================================
Source: client_gateway -> Sink: data_lake
Maximum Network Throughput : 20.0 Gbps
Minimum Cut Capacity       : 20.0 Gbps
------------------------------------------------------------
Partitions defined by Min-Cut:
  S (Source side): client_gateway, edge_ingest_1, edge_ingest_2, kafka_broker_a
  T (Sink side)  : data_lake, kafka_broker_b, kafka_broker_c, stream_worker_1, stream_worker_2
------------------------------------------------------------
Critical Bottleneck Edges (S -> T saturation):
  * edge_ingest_1 -> kafka_broker_b: flow=7.0/7.0 Gbps (100% utilized)
  * edge_ingest_2 -> kafka_broker_b: flow=6.0/6.0 Gbps (100% utilized)
  * edge_ingest_2 -> kafka_broker_c: flow=7.0/7.0 Gbps (100% utilized)
------------------------------------------------------------
Active Flow Allocation:
  client_gateway   -> edge_ingest_1    :   8.0 Gbps
  client_gateway   -> edge_ingest_2    :  12.0 Gbps
  edge_ingest_1    -> kafka_broker_a   :   1.0 Gbps
  edge_ingest_1    -> kafka_broker_b   :   7.0 Gbps
  edge_ingest_2    -> kafka_broker_b   :   6.0 Gbps
  edge_ingest_2    -> kafka_broker_c   :   7.0 Gbps
  kafka_broker_a   -> stream_worker_1  :   1.0 Gbps
  kafka_broker_b   -> stream_worker_1  :   7.0 Gbps
  kafka_broker_b   -> stream_worker_2  :   6.0 Gbps
  kafka_broker_c   -> stream_worker_2  :   6.0 Gbps
  stream_worker_1  -> data_lake        :   8.0 Gbps
  stream_worker_2  -> data_lake        :  12.0 Gbps
============================================================
```
