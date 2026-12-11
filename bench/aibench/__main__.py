"""CLI: python -m aibench {run,summarize} ..."""

import sys


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "summarize", "standalone-args"):
        print("usage: python -m aibench {run|summarize|standalone-args} ...", file=sys.stderr)
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "standalone-args":  # prints "<mode> <worker cores> <worker memory>" for the job script
        import argparse

        from aibench import config as cfgmod

        ap = argparse.ArgumentParser()
        ap.add_argument("-c", "--config")
        ap.add_argument("--set", action="append", default=[])
        cfg = cfgmod.load(*[(a := ap.parse_args(rest)).config, a.set])
        if cfg["spark"]["master"] != "standalone":
            print("local")
        else:
            print("standalone", *cfgmod.standalone_resources(cfg))
        return 0
    if cmd == "run":
        from aibench.runner import main as run_main

        return run_main(rest)
    from aibench.summarize import main as sum_main

    return sum_main(rest)


raise SystemExit(main())
