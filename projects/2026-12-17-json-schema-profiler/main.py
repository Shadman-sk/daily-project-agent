import json
from collections import defaultdict
from typing import Any, Dict, List


class JSONProfiler:
    """Profiles heterogeneous JSON streams to deduce schemas and statistical properties."""

    def __init__(self, enum_threshold: int = 5):
        self.total_records = 0
        self.enum_threshold = enum_threshold
        # path -> stats mapping
        self.fields: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
            "count": 0,
            "null_count": 0,
            "types": defaultdict(int),
            "values": set(),
            "min_num": None,
            "max_num": None,
            "min_len": None,
            "max_len": None,
        })

    def _record_scalar(self, path: str, val: Any) -> None:
        stat = self.fields[path]
        stat["count"] += 1
        if val is None:
            stat["null_count"] += 1
            stat["types"]["null"] += 1
            return

        t_name = type(val).__name__
        if isinstance(val, bool):
            t_name = "boolean"
        elif isinstance(val, (int, float)):
            t_name = "number"
            stat["min_num"] = val if stat["min_num"] is None else min(stat["min_num"], val)
            stat["max_num"] = val if stat["max_num"] is None else max(stat["max_num"], val)
        elif isinstance(val, str):
            t_name = "string"
            l = len(val)
            stat["min_len"] = l if stat["min_len"] is None else min(stat["min_len"], l)
            stat["max_len"] = l if stat["max_len"] is None else max(stat["max_len"], l)

        stat["types"][t_name] += 1
        if len(stat["values"]) <= self.enum_threshold:
            try:
                stat["values"].add(val)
            except TypeError:
                pass

    def _traverse(self, obj: Any, prefix: str = "") -> None:
        if isinstance(obj, dict):
            if not obj and prefix:
                self.fields[prefix]["types"]["object"] += 1
                self.fields[prefix]["count"] += 1
            for k, v in obj.items():
                new_path = f"{prefix}.{k}" if prefix else k
                self._traverse(v, new_path)
        elif isinstance(obj, list):
            list_path = f"{prefix}[]"
            if not obj:
                self.fields[list_path]["types"]["empty_list"] += 1
                self.fields[list_path]["count"] += 1
            for item in obj:
                self._traverse(item, list_path)
        else:
            self._record_scalar(prefix, obj)

    def feed(self, record: Dict[str, Any]) -> None:
        self.total_records += 1
        self._traverse(record)

    def print_report(self) -> None:
        print(f"\n{'=' * 92}")
        print(f" JSON DATASET PROFILE ({self.total_records} records sampled)")
        print(f"{'=' * 92}")
        header = f"{'FIELD PATH':<30} | {'TYPES':<15} | {'PRESENCE':<10} | {'NULL %':<8} | {'CONSTRAINTS / ENUM'}"
        print(header)
        print("-" * 92)

        for path in sorted(self.fields.keys()):
            data = self.fields[path]
            types_str = ",".join(f"{k}({v})" for k, v in data["types"].items())
            presence_pct = f"{(data['count'] / self.total_records) * 100:.0f}%"
            null_pct = f"{(data['null_count'] / data['count'] * 100) if data['count'] else 0:.0f}%"

            constraints = []
            if data["min_num"] is not None:
                constraints.append(f"range: [{data['min_num']}, {data['max_num']}]")
            if data["min_len"] is not None:
                constraints.append(f"len: [{data['min_len']}, {data['max_len']}]")
            if 0 < len(data["values"]) <= self.enum_threshold:
                vals = sorted(str(v) for v in data["values"])
                constraints.append("enum: {" + ", ".join(vals) + "}")

            constraint_str = "; ".join(constraints) if constraints else "-"
            print(f"{path:<30} | {types_str:<15} | {presence_pct:<10} | {null_pct:<8} | {constraint_str}")
        print(f"{'=' * 92}\n")


def demo() -> None:
    # Heterogeneous webhook events with missing fields, type shifts, and nested items
    sample_events = [
        {"event_id": "evt_101", "user": {"id": 1, "tier": "free"}, "action": "login", "duration_ms": 42, "tags": ["web", "prod"]},
        {"event_id": "evt_102", "user": {"id": 2, "tier": "pro"}, "action": "upload", "duration_ms": 1205.5, "tags": ["api"]},
        {"event_id": "evt_103", "user": {"id": 3, "tier": "enterprise"}, "action": "export", "duration_ms": 890, "metadata": {"export_type": "csv"}},
        {"event_id": "evt_104", "user": {"id": 4, "tier": "free"}, "action": "login", "duration_ms": None, "tags": []},
        {"event_id": "evt_105", "user": {"id": 5, "tier": "pro"}, "action": "upload", "duration_ms": 310, "tags": ["mobile"]},
        {"event_id": "evt_106", "user": {"id": 6, "tier": "pro"}, "action": "login", "duration_ms": 55, "metadata": {"export_type": "json"}}
    ]

    profiler = JSONProfiler(enum_threshold=4)
    for record in sample_events:
        profiler.feed(record)

    profiler.print_report()


if __name__ == "__main__":
    demo()
