"""Summary of timed rows (phase 4): raw and net (raw - baseline) medians, spread, rows/s and ratio vs python.

Setup and prep rows (kind=setup/prep) are one-time costs and are printed separately, never in throughput.
"""

import argparse
import json
import statistics as st
from collections import defaultdict


def _iqr(xs):
    if len(xs) < 4:
        return max(xs) - min(xs)
    q = st.quantiles(xs, n=4)
    return q[2] - q[0]


def _med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def _net(xs):
    """Median net seconds; None when the arm is not distinguishable from the baseline (no rate, no ratio)."""
    m = _med(xs or [])
    return m if m and m > 0 else None


def _cell(v):
    return f"{v:8.2f}" if v is not None else f"{'':8}"


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="aibench summarize")
    ap.add_argument("results")
    ap.add_argument("--plot", metavar="PNG")
    args = ap.parse_args(argv)
    raw, net, exr, exc = (defaultdict(list) for _ in range(4))
    status, rows, prep = {}, {}, {}
    setup = None
    for line in open(args.results):
        r = json.loads(line)
        kind = r.get("kind", "timed")
        k = (r["bench"], r["function"], r["arm"])
        if kind == "setup":
            setup = r
        elif kind == "prep":
            prep[k] = r
            status[k] = r["status"]
            rows[k] = r["rows"]
        else:
            raw[k].append(r["seconds"])
            if r.get("net_seconds") is not None:
                net[k].append(r["net_seconds"])
            exr[k].append(r.get("executor_run_s"))
            exc[k].append(r.get("executor_cpu_s"))
            rows[k] = r["rows"]
    failed = {k for k, v in status.items() if v in ("runtime_error", "timeout")}
    for k in failed:  # partial samples stay in the JSONL but feed no ratio
        net.pop(k, None)
    if setup:
        print(
            f"[one-time] setup_s={setup['setup_s']:.2f} (session {setup['session_s']:.2f}, "
            f"data {setup['data_s']:.2f}), "
            f"prep_total_s={setup['prep_total_s']:.2f}, partitions={setup['partitions']}"
        )
    stats = {}
    cols = ["raw med", "net med", "spread", "exec s", "Mrows/s", "vs py", "vs arw", "prep s", "fill s"]
    widths = [9, 9, 8, 8, 9, 7, 7, 8, 8]
    hdr = f"{'function':16}{'arm':20}{'n':>3}" + "".join(f"{c:>{w}}" for c, w in zip(cols, widths))
    print(hdr)
    for k in sorted(status, key=lambda k: (k[1], k[2] != "baseline", k[2])):
        xs = raw.get(k)
        if not xs or k in failed:
            extra = f" (after {len(xs)} timed repeats)" if xs else ""
            print(f"{k[1]:16}{k[2]:20}  {status[k]}{extra}")
            continue
        p = prep.get(k, {})
        rm = st.median(xs)
        if k[2] == "baseline":
            print(
                f"{k[1]:16}{k[2]:20}{len(xs):>3}{rm:9.3f}{'':9}{_iqr(xs) / rm:8.2f}{_cell(_med(exr[k]))}"
                f"{'':9}{'':7}{_cell(p.get('prep_s'))}"
            )
            continue
        nm = _net(net.get(k))
        suffix = k[2].partition("@")[2]  # same UDF type's baseline: python or python@<type>
        base = _net(net.get((k[0], k[1], f"python@{suffix}" if suffix else "python")))
        ratio = base / nm if (base and nm) else float("nan")
        arw = _net(net.get((k[0], k[1], "python@arrow")) or net.get((k[0], k[1], "arrow")))
        ratio_a = arw / nm if (arw and nm) else float("nan")
        mr = rows[k] / nm / 1e6 if nm else float("nan")
        stats[k] = (nm, ratio, rows[k] / nm if nm else 0)
        print(
            f"{k[1]:16}{k[2]:20}{len(xs):>3}{rm:9.3f}{(nm if nm else float('nan')):9.3f}{_iqr(xs) / rm:8.2f}"
            f"{_cell(_med(exr[k]))}{mr:9.2f}{ratio:6.1f}x{ratio_a:6.1f}x{_cell(p.get('prep_s'))}{_cell(p.get('fill_s'))}"
        )
    if args.plot and stats:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        multi = len({k[0] for k in stats}) > 1
        cats = sorted({(k[0], k[1]) for k in stats})
        labels = [f"{b}/{f}" if multi else f for b, f in cats]
        arms = sorted({k[2] for k in stats})
        fig, ax = plt.subplots(figsize=(1.5 + 1.6 * len(cats), 4))
        w = 0.8 / len(arms)
        for i, a in enumerate(arms):
            ax.bar(
                [j + i * w for j in range(len(cats))],
                [stats.get((b, f, a), (0, 0, 0))[2] / 1e6 for b, f in cats],
                w,
                label=a,
            )
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(cats))], labels)
        ax.set_ylabel("M rows/s (median, net of baseline)")
        ax.set_yscale("log")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
    return 0
