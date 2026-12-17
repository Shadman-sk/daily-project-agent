# JSON Schema & Data Profiler

A zero-dependency, streaming data profiler for heterogeneous JSON records. It analyzes raw, semi-structured records on the fly to infer structural paths, type distributions, field nullability, value boundaries, and enum candidates.

## Why It Matters

When consuming undocumented third-party webhooks, event logs, or ETL pipelines, schemas often drift or contain hidden optional keys and mixed types. This tool profiles the payload stream to produce immediate contract visibility before defining formal database tables or API validations.

## Features

- **Zero External Dependencies**: Implemented entirely with Python's standard library.
- **Path Unrolling**: Flattens nested objects (`user.tier`) and collections (`tags[]`).
- **Presence & Nullability Rates**: Tracks both missing keys across records and explicit `null` occurrences.
- **Constraint Deduction**: Derives numeric ranges (`[min, max]`), string length ranges, and potential enum values.
- **Streaming Architecture**: O(1) memory per field key (not per document).

## Quick Start

Run the demo script:

```bash
python main.py
```

## Example Output

```text
============================================================================================
 JSON DATASET PROFILE (6 records sampled)
============================================================================================
FIELD PATH                     | TYPES           | PRESENCE   | NULL %   | CONSTRAINTS / ENUM
--------------------------------------------------------------------------------------------
action                         | string(6)       | 100%       | 0%       | len: [5, 6]; enum: {export, login, upload}
duration_ms                    | number(5),null(1)| 100%       | 17%      | range: [42, 1205.5]
event_id                       | string(6)       | 100%       | 0%       | len: [7, 7]; enum: {evt_101, evt_102, evt_103, evt_104}
metadata.export_type           | string(2)       | 33%        | 0%       | len: [3, 4]; enum: {csv, json}
tags[]                         | string(4),empty_list(1)| 67%        | 0%       | len: [3, 6]; enum: {api, mobile, prod, web}
user.id                        | number(6)       | 100%       | 0%       | range: [1, 6]
user.tier                      | string(6)       | 100%       | 0%       | len: [3, 10]; enum: {enterprise, free, pro}
============================================================================================
```
