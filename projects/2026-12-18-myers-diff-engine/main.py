"""Myers Diff Engine: Computes minimal edit scripts and unified diffs."""

from typing import NamedTuple


class Edit(NamedTuple):
    operation: str  # 'keep', 'insert', or 'delete'
    text: str
    old_line: int | None
    new_line: int | None


def myers_diff(a: list[str], b: list[str]) -> list[Edit]:
    """Compute the shortest edit script from sequence a to b using Myers' algorithm."""
    n, m = len(a), len(b)
    max_d = n + m
    v = {1: 0}
    trace: list[dict[int, int]] = []

    # Forward search to find minimal edit distance D
    target_d = 0
    target_k = 0
    for d in range(max_d + 1):
        v_copy = dict(v)
        trace.append(v_copy)
        for k in range(-d, d + 1, 2):
            down = (k == -d) or (k != d and v_copy.get(k - 1, -1) < v_copy.get(k + 1, -1))
            k_prev = k + 1 if down else k - 1
            x_start = v_copy.get(k_prev, 0)
            x_mid = x_start if down else x_start + 1
            y_mid = x_mid - k

            x_end, y_end = x_mid, y_mid
            while x_end < n and y_end < m and a[x_end] == b[y_end]:
                x_end += 1
                y_end += 1

            v[k] = x_end
            if x_end >= n and y_end >= m:
                target_d, target_k = d, k
                break
        else:
            continue
        break

    # Backtrack through trace to reconstruct edit sequence
    edits: list[Edit] = []
    x, y = n, m
    k = target_k

    for step_d in range(target_d, 0, -1):
        v_prev = trace[step_d]
        down = (k == -step_d) or (k != step_d and v_prev.get(k - 1, -1) < v_prev.get(k + 1, -1))
        k_prev = k + 1 if down else k - 1
        prev_x = v_prev.get(k_prev, 0)
        prev_y = prev_x - k_prev

        # Snake diagonal (identical lines)
        while x > (prev_x if down else prev_x + 1) and y > (prev_y + 1 if down else prev_y):
            x -= 1
            y -= 1
            edits.append(Edit("keep", a[x], x + 1, y + 1))

        if down:
            y -= 1
            edits.append(Edit("insert", b[y], None, y + 1))
        else:
            x -= 1
            edits.append(Edit("delete", a[x], x + 1, None))

        x, y, k = prev_x, prev_y, k_prev

    while x > 0 and y > 0:
        x -= 1
        y -= 1
        edits.append(Edit("keep", a[x], x + 1, y + 1))

    edits.reverse()
    return edits


def format_unified_diff(
    a: list[str], b: list[str], fromfile: str = "original.py", tofile: str = "modified.py", context: int = 2
) -> str:
    """Produce unified diff output with hunk headers from edit script."""
    edits = myers_diff(a, b)
    diff_lines = [f"--- {fromfile}", f"+++ {tofile}"]

    # Locate contiguous modified regions
    change_indices = [i for i, edit in enumerate(edits) if edit.operation != "keep"]
    if not change_indices:
        return "No differences found."

    # Group changes within context window into hunks
    groups: list[list[int]] = []
    for idx in change_indices:
        if not groups or idx > groups[-1][-1] + 2 * context + 1:
            groups.append([idx])
        else:
            groups[-1].append(idx)

    for group in groups:
        start_idx = max(0, group[0] - context)
        end_idx = min(len(edits), group[-1] + context + 1)
        hunk_edits = edits[start_idx:end_idx]

        old_lines = [e for e in hunk_edits if e.operation in ("keep", "delete")]
        new_lines = [e for e in hunk_edits if e.operation in ("keep", "insert")]

        old_start = old_lines[0].old_line if old_lines else 0
        new_start = new_lines[0].new_line if new_lines else 0
        diff_lines.append(f"@@ -{old_start},{len(old_lines)} +{new_start},{len(new_lines)} @@")

        for edit in hunk_edits:
            prefix = {"keep": " ", "insert": "+", "delete": "-"}[edit.operation]
            diff_lines.append(f"{prefix} {edit.text}")

    return "\n".join(diff_lines)


def main() -> None:
    file_v1 = [
        "def calculate_metrics(values):",
        "    total = sum(values)",
        "    count = len(values)",
        "    mean = total / count",
        "    return {'mean': mean}",
    ]

    file_v2 = [
        "def calculate_metrics(values):",
        "    if not values:",
        "        return {'mean': 0.0, 'variance': 0.0}",
        "    total = sum(values)",
        "    count = len(values)",
        "    mean = total / count",
        "    variance = sum((x - mean) ** 2 for x in values) / count",
        "    return {'mean': mean, 'variance': variance}",
    ]

    print("=== Myers Diff Engine Demo ===\n")
    diff_output = format_unified_diff(file_v1, file_v2, fromfile="service_v1.py", tofile="service_v2.py")
    print(diff_output)

    raw_edits = myers_diff(file_v1, file_v2)
    deletions = sum(1 for e in raw_edits if e.operation == "delete")
    insertions = sum(1 for e in raw_edits if e.operation == "insert")
    keeps = sum(1 for e in raw_edits if e.operation == "keep")

    print("\n--- Edit Statistics ---")
    print(f"Keep: {keeps} | Additions (+): {insertions} | Deletions (-): {deletions}")
    print(f"Minimal Edit Distance (D): {insertions + deletions}")


if __name__ == "__main__":
    main()
