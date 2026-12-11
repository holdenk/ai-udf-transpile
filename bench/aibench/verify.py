"""Verify a finished run before trusting it. Prints a JSON verdict; exit 1 on failure.

python -m aibench.verify out/<run>/results.jsonl
"""

import json
import statistics as st
import sys
from collections import Counter, defaultdict


def main(path: str) -> int:
    rs = [json.loads(line) for line in open(path)]
    prep = [r for r in rs if r.get("kind") == "prep"]
    timed = [r for r in rs if r.get("kind") == "timed"]
    setup = [r for r in rs if r.get("kind") == "setup"]
    try:
        repeats = int(setup[0]["env"]["config"]["run"]["repeats"])
    except (IndexError, KeyError, TypeError, ValueError):
        print(json.dumps({"ok": False, "error": "no setup record with run metadata"}))
        return 1
    # an arm that raised at run time (e.g. the Python body on generated input) is an explained exclusion
    rt_err = {(r["bench"], r["function"], r["arm"]) for r in prep if r["status"] == "runtime_error"}
    runnable = [
        r for r in prep if r["status"] == "ok" and (r["bench"], r["function"], r["arm"]) not in rt_err
    ]
    n_bench = len({r["bench"] for r in prep}) or 1
    expected = {(r["bench"], r["function"], r["arm"], i) for r in runnable for i in range(repeats)}
    errors = [
        (r["function"], r["arm"], r["status"], r["plan_note"][:120])
        for r in prep
        if r["status"] in ("error", "plan_mismatch", "not_implemented", "timeout")
    ]
    timed = [r for r in timed if (r["bench"], r["function"], r["arm"]) not in rt_err]
    cells = Counter((r["bench"], r["function"], r["arm"], r["repeat"]) for r in timed)
    missing = sorted(expected - cells.keys())
    unexpected = sorted(cells.keys() - expected)
    duplicated = sorted(k for k, n in cells.items() if n > 1)
    bad_timed = [r for r in timed if r["status"] != "ok" or not r["plan_ok"]]
    groups = defaultdict(list)
    for r in timed:
        groups[(r["function"], r["arm"])].append(r["seconds"])
    spreads = {
        f"{k[0]}/{k[1]}": round((st.quantiles(v, n=4)[2] - st.quantiles(v, n=4)[0]) / st.median(v), 3)
        for k, v in groups.items()
        if len(v) >= 2
    }
    high = {k: v for k, v in spreads.items() if v > 0.15}
    declines = sum(1 for r in prep if r["status"] == "declined")
    ok = not (missing or unexpected or duplicated or bad_timed or errors)
    print(
        json.dumps(
            {
                "ok": ok,
                "cells_ok": len(timed) - len(bad_timed),
                "cells_expected": len(expected),
                "missing": missing[:10],
                "unexpected": unexpected[:10],
                "duplicated": duplicated[:10],
                "declines": declines,
                "runtime_errors": sorted(f"{a}/{b}/{c}" for a, b, c in rt_err)[:20],
                "errors": errors[:10],
                "n_bench": n_bench,
                "spread_min": min(spreads.values(), default=None),
                "spread_max": max(spreads.values(), default=None),
                "high_spread": high,
            }
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
