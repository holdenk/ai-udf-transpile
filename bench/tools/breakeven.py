"""One-time rewrite cost versus per-row savings: when does an AI rewrite pay back, in time?

  python tools/breakeven.py OUT_DIR CATALOGS_DIR RESULTS.jsonl [RESULTS.jsonl ...]

CATALOGS_DIR is searched recursively for the fill-*.jsonl records written by `python -m aibench.fill`.
RESULTS.jsonl are runs that timed the python arm and the ai_sql / ai_java arms (python -m aibench run)
in the same run. A fill is paired only with rates measured against its own catalog (the run's
ai.catalog_dir), per UDF type (`ai_sql@arrow` against `python@arrow`). Arms that raised at run time
and timings from runs under --min-rows (default 5M: smaller runs are coverage-only) are ignored.

Per (function, kind): fill wall time (seconds, the one-time cost), attempts, status, and the net rows/s of
the python and AI arms (setup excluded, baseline subtracted). Then
  saved_s_per_row   = 1 / python_rows_per_s - 1 / ai_rows_per_s
  breakeven_rows    = fill_wall_s / saved_s_per_row
  breakeven_python_s = breakeven_rows / python_rows_per_s   (Python UDF run time after which the
                                                              rewrite has paid for its own fill)
A rewrite that is slower than Python never breaks even (breakeven_* empty, slower_than_python true).
One row per fill and UDF type. Writes OUT_DIR/breakeven.csv and OUT_DIR/summary.json.
"""

import argparse
import csv
import json
import os
import statistics as st
import sys
from collections import defaultdict

ARM_KIND = {"ai_sql": "catalyst", "ai_java": "java_udf"}
MIN_ROWS = 5_000_000
BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _suffix(utype):
    return "" if utype == "plain" else f"@{utype}"


def _load_rates(results, min_rows):
    """(catalog dir, function, arm) -> net rows/s. Failed arms, coverage-only runs and arms whose
    median is not above the baseline are excluded."""
    net = defaultdict(list)  # net seconds per row
    for p in results:
        rs = [json.loads(line) for line in open(p)]
        failed = {
            (r["bench"], r["function"], r["arm"])
            for r in rs
            if r.get("status") in ("runtime_error", "timeout")
        }
        for r in rs:
            if r.get("kind") != "timed" or r.get("net_seconds") is None or r.get("status") != "ok":
                continue
            if r["rows"] < min_rows or (r["bench"], r["function"], r["arm"]) in failed:
                continue
            cdir = r["env"]["config"]["ai"].get("catalog_dir", "")
            cdir = (
                os.path.realpath(os.path.join(BENCH, cdir)) if cdir else ""
            )  # relative to bench/, as in a run
            net[(cdir, r["function"], r["arm"])].append(r["net_seconds"] / r["rows"])
    return {k: 1 / m for k, xs in net.items() if (m := st.median(xs)) > 0}


def main(out_dir, catalogs, *results, min_rows=MIN_ROWS) -> int:
    fills = {}
    for root, _d, files in sorted(os.walk(catalogs)):
        for f in sorted(files):
            if f.startswith("fill-") and f.endswith(".jsonl"):
                for line in open(os.path.join(root, f)):
                    r = json.loads(line)
                    fills[(os.path.realpath(root), r["tag"])] = r  # last record wins (resumed fills)
    rate = _load_rates(results, min_rows)
    rows = []
    for (cdir, tag), f in sorted(fills.items()):
        kind, fn = f["kind"], f["function"]
        arm = next((a for a, k in ARM_KIND.items() if k == kind), None)
        have = {a.partition("@")[2] or "plain" for (d, n, a) in rate if (d, n) == (cdir, fn)}
        for ut in sorted(u for u in have if (cdir, fn, arm + _suffix(u)) in rate) or ["plain"]:
            py = rate.get((cdir, fn, f"python{_suffix(ut)}"))
            ai = rate.get((cdir, fn, f"{arm}{_suffix(ut)}"))
            saved = (1 / py - 1 / ai) if (py and ai) else None
            be = (f["wall_s"] / saved) if (saved and saved > 0) else None
            rows.append(
                {
                    "repr": f["repr"],
                    "kind": kind,
                    "function": fn,
                    "udf_type": ut,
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

    def fills_where(pred):  # count fills, not (fill, UDF type) rows
        return len({(r["repr"], r["kind"], r["function"]) for r in acc if pred(r)})

    summ = {
        "fills": len(fills),
        "accepted": sum(1 for f in fills.values() if f["status"] == "success"),
        "median_fill_wall_s": st.median([f["wall_s"] for f in fills.values()]),
        "median_breakeven_rows": st.median(be) if be else None,
        "median_breakeven_python_s": st.median(bs) if bs else None,
        "slower_than_python": fills_where(lambda r: r["slower_than_python"]),
        "with_perf": fills_where(lambda r: r["speedup"] is not None),
    }
    if not summ["with_perf"]:
        print("warning: no timings matched a fill's catalog dir (ai.catalog_dir)", file=sys.stderr)
    with open(os.path.join(out_dir, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("catalogs")
    ap.add_argument("results", nargs="+")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    a = ap.parse_args()
    raise SystemExit(main(a.out_dir, a.catalogs, *a.results, min_rows=a.min_rows))
