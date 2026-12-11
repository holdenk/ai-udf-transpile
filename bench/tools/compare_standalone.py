"""Compare a standalone run with its local-mode counterpart: net rows/s per (function, arm) and ratios.

Usage: compare_standalone.py <run_name>=<results.jsonl>[#arm,arm] ...
(medians over timed repeats, net of the baseline arm). Prints one markdown table per run: function, arm,
net rows/s, vs python (same run), vs arrow (same run, if present).
"""

import json
import statistics
import sys


def load(path):
    rs = [json.loads(line) for line in open(path)]
    failed = {
        (d["bench"], d["function"], d["arm"]) for d in rs if d.get("status") in ("runtime_error", "timeout")
    }
    rows = {}
    for d in rs:
        if d.get("kind") == "timed" and d.get("rows_per_s") and d.get("status") == "ok":
            if (d["bench"], d["function"], d["arm"]) not in failed:
                rows.setdefault((d["function"], d["arm"]), []).append(d["rows_per_s"])
    return {k: statistics.median(v) for k, v in rows.items()}


def table(name, path, arms=None):
    m = load(path)
    print(f"\n**{name}**\n")
    print("| function | arm | net rows/s (M) | vs python | vs arrow |")
    print("|---|---|---:|---:|---:|")
    for f, a in sorted(k for k in m if arms is None or k[1] in arms):
        suffix = a.partition("@")[2]
        py = m.get((f, f"python@{suffix}" if suffix else "python"))  # the same UDF type's baseline
        ar = m.get((f, "arrow")) or m.get((f, "python@arrow"))
        vs_py = f"{m[(f, a)] / py:.1f}x" if py else "-"
        vs_ar = f"{m[(f, a)] / ar:.1f}x" if ar and a not in ("arrow", "python@arrow") else "-"
        print(f"| {f} | {a} | {m[(f, a)] / 1e6:.1f} | {vs_py} | {vs_ar} |")


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        name, path = spec.split("=", 1)
        arms = None
        if "#" in path:  # path#arm1,arm2 keeps only those arms
            path, keep = path.split("#", 1)
            arms = set(keep.split(","))
        table(name, path, arms)
