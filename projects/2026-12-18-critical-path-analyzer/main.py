from collections import defaultdict, deque
from typing import Dict, List, Set, Tuple


class Task:
    def __init__(self, task_id: str, duration: int, predecessors: List[str] = None):
        self.id = task_id
        self.duration = duration
        self.predecessors = predecessors or []
        self.es = 0   # Early Start
        self.ef = 0   # Early Finish
        self.ls = 0   # Late Start
        self.lf = 0   # Late Finish
        self.slack = 0


class CriticalPathAnalyzer:
    def __init__(self, tasks: List[Task]):
        self.tasks: Dict[str, Task] = {t.id: t for t in tasks}
        self.adj: Dict[str, List[str]] = defaultdict(list)        # u -> v (successors)
        self.in_degree: Dict[str, int] = {t.id: 0 for t in tasks}
        self._build_graph()

    def _build_graph(self):
        for task in self.tasks.values():
            for pred in task.predecessors:
                if pred not in self.tasks:
                    raise ValueError(f"Unknown predecessor '{pred}' for task '{task.id}'")
                self.adj[pred].append(task.id)
                self.in_degree[task.id] += 1

    def _topological_sort(self) -> List[str]:
        in_deg = dict(self.in_degree)
        queue = deque([tid for tid, deg in in_deg.items() if deg == 0])
        order = []
        while queue:
            u = queue.popleft()
            order.append(u)
            for v in self.adj[u]:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    queue.append(v)
        if len(order) != len(self.tasks):
            raise ValueError("Cycle detected in task dependencies (must be a DAG).")
        return order

    def solve(self) -> Tuple[int, List[str]]:
        topo_order = self._topological_sort()

        # 1. Forward Pass: compute Early Start (ES) and Early Finish (EF)
        for tid in topo_order:
            task = self.tasks[tid]
            if not task.predecessors:
                task.es = 0
            else:
                task.es = max(self.tasks[p].ef for p in task.predecessors)
            task.ef = task.es + task.duration

        total_project_duration = max(t.ef for t in self.tasks.values()) if self.tasks else 0

        # 2. Backward Pass: compute Late Finish (LF) and Late Start (LS)
        rev_order = list(reversed(topo_order))
        for tid in rev_order:
            task = self.tasks[tid]
            successors = self.adj[tid]
            if not successors:
                task.lf = total_project_duration
            else:
                task.lf = min(self.tasks[s].ls for s in successors)
            task.ls = task.lf - task.duration
            task.slack = task.ls - task.es

        critical_path = [tid for tid in topo_order if self.tasks[tid].slack == 0]
        return total_project_duration, critical_path

    def print_schedule(self):
        print(f"{'Task':<8}{'Dur':<6}{'ES':<6}{'EF':<6}{'LS':<6}{'LF':<6}{'Slack':<8}{'Critical':<10}")
        print("-" * 56)
        for task in sorted(self.tasks.values(), key=lambda t: (t.es, t.id)):
            is_crit = "YES *" if task.slack == 0 else "No"
            print(f"{task.id:<8}{task.duration:<6}{task.es:<6}{task.ef:<6}{task.ls:<6}{task.lf:<6}{task.slack:<8}{is_crit:<10}")

    def print_gantt(self, total_duration: int):
        print("\n--- Visual Gantt Chart (* = Critical Path) ---")
        header_scale = " ".join(f"{i:2d}" for i in range(total_duration + 1))
        print(f"{'Task':<8} Timeline (0 to {total_duration})\n{'':<8} 0  " + " ".join(f"{i:02d}" for i in range(1, total_duration + 1)))
        for task in sorted(self.tasks.values(), key=lambda t: (t.es, t.id)):
            char = "#" if task.slack == 0 else "="
            prefix = "   " * task.es
            bar = (f"[{char}]" * task.duration)[: task.duration * 3]
            marker = "*" if task.slack == 0 else " "
            print(f"{task.id:<6}{marker} {prefix}{bar}")


def main():
    # Realistic Software Release Pipeline
    pipeline = [
        Task("SPEC", duration=2, predecessors=[]),
        Task("DB_MIG", duration=3, predecessors=["SPEC"]),
        Task("BACKEND", duration=5, predecessors=["DB_MIG"]),
        Task("FRONTEND", duration=4, predecessors=["SPEC"]),
        Task("E2E_TEST", duration=3, predecessors=["BACKEND", "FRONTEND"]),
        Task("DOCS", duration=2, predecessors=["SPEC"]),
        Task("DEPLOY", duration=1, predecessors=["E2E_TEST", "DOCS"]),
    ]

    print("=========================================================")
    print("  Critical Path Method (CPM) DAG Pipeline Analyzer")
    print("=========================================================\n")

    analyzer = CriticalPathAnalyzer(pipeline)
    total_duration, crit_path = analyzer.solve()

    analyzer.print_schedule()
    analyzer.print_gantt(total_duration)

    print(f"\nTotal Project Duration: {total_duration} days / units")
    print(f"Critical Path Sequence : {' -> '.join(crit_path)}")
    print("Any delay on critical tasks will delay the entire completion.\n")


if __name__ == "__main__":
    main()
