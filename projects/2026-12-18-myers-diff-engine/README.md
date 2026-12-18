# Myers Diff Engine

A zero-dependency Python implementation of Eugene W. Myers' $O(ND)$ difference algorithm—the foundational algorithm powering `git diff`.

## What It Does

- Computes the Shortest Edit Script (SES) between two sequences of lines.
- Navigates the edit graph along diagonals to discover the minimal number of insertions and deletions.
- Backtracks through the diagonal history trace to generate exact edit operations (`keep`, `insert`, `delete`).
- Groups changes with configurable context windows and formats standard unified diff patches (`---`, `+++`, `@@ -old +new @@`).

## How to Run

No external packages are required. Run directly with Python 3.10+:

```bash
python main.py
```

## Example Output

```text
=== Myers Diff Engine Demo ===

--- service_v1.py
+++ service_v2.py
@@ -1,5 +1,8 @@
 def calculate_metrics(values):
+     if not values:
+         return {'mean': 0.0, 'variance': 0.0}
     total = sum(values)
     count = len(values)
     mean = total / count
+     variance = sum((x - mean) ** 2 for x in values) / count
-     return {'mean': mean}
+     return {'mean': mean, 'variance': variance}

--- Edit Statistics ---
Keep: 4 | Additions (+): 4 | Deletions (-): 1
Minimal Edit Distance (D): 5
```
