"""One-time rewrite cost versus per-row savings: when does an AI rewrite pay back, in time?

  python tools/breakeven.py OUT_DIR CATALOGS_DIR RESULTS.jsonl [RESULTS.jsonl ...]

CATALOGS_DIR is searched recursively for the fill-*.jsonl records written by `python -m aibench.fill`.
RESULTS.jsonl are runs that timed the python arm and the ai_sql / ai_java arms (python -m aibench run).

Per (function, kind): fill wall time (seconds, the one-time cost), attempts, status, and the net rows/s of
the python and AI arms (setup excluded, baseline subtracted). Then
  saved_s_per_row   = 1 / python_rows_per_s - 1 / ai_rows_per_s
  breakeven_rows    = fill_wall_s / saved_s_per_row
  breakeven_python_s = breakeven_rows / python_rows_per_s   (Python UDF run time after which the
                                                              rewrite has paid for its own fill)
A rewrite that is slower than Python never breaks even (breakeven_* empty, slower_than_python true).
Writes OUT_DIR/breakeven.csv and OUT_DIR/summary.json.
"""

import csv
import json
import os
import statistics as st
import sys
from collections import defaultdict

ARM_KIND = {"ai_sql": "catalyst", "ai_java": "java_udf"}


def main(out_dir, catalogs, *results) -> int:
    fills = {}
    for root, _d, files in sorted(os.walk(catalogs)):
        for f in sorted(files):
            if f.startswith("fill-") and f.endswith(".jsonl"):
                for line in open(os.path.join(root, f)):
                    r = json.loads(line)
                    fills[r["tag"]] = r  # last record wins (resumed fills)
    rate = defaultdict(list)
    for p in results:
        for line in open(p):
            r = json.loads(line)
            if r.get("kind") == "timed" and r.get("rows_per_s"):
                rate[(r["function"], r["arm"])].append(r["rows_per_s"])
    rows = []
    for tag, f in sorted(fills.items()):
        kind, fn = f["kind"], f["function"]
        arm = next((a for a, k in ARM_KIND.items() if k == kind), None)
        py = st.median(rate[(fn, "python")]) if rate.get((fn, "python")) else None
        ai = st.median(rate[(fn, arm)]) if rate.get((fn, arm)) else None
        saved = (1 / py - 1 / ai) if (py and ai) else None
        be = (f["wall_s"] / saved) if (saved and saved > 0) else None
        rows.append(
            {
                "repr": f["repr"],
                "kind": kind,
                "function": fn,
                "status": f["status"],
                "attempts": f.get("attempts"),
                "fill_wall_s": f["wall_s"],
                "python_rows_per_s": py,
                "ai_rows_per_s": ai,
                "speedup": round(ai / py, 2) if (py and ai) else None,
                "breakeven_rows": round(be) if be else None,
                "breakeven_python_s": round(be / py, 1) if (be and py) else None,
                "slower_than_python": (ai < py) if (py and ai) else None,
            }
        )
    if not rows:
        print("no fill records found", file=sys.stderr)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "breakeven.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    acc = [r for r in rows if r["status"] == "success"]
    be = [r["breakeven_rows"] for r in acc if r["breakeven_rows"]]
    bs = [r["breakeven_python_s"] for r in acc if r["breakeven_python_s"]]
    summ = {
        "fills": len(rows),
        "accepted": len(acc),
        "median_fill_wall_s": st.median([r["fill_wall_s"] for r in rows]),
        "median_breakeven_rows": st.median(be) if be else None,
        "median_breakeven_python_s": st.median(bs) if bs else None,
        "slower_than_python": sum(1 for r in acc if r["slower_than_python"]),
        "with_perf": sum(1 for r in acc if r["speedup"] is not None),
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
