"""Run status: append a state line to out/status.jsonl and re-render STATUS.md.

python -m aibench.status add <run_id> <state> [key=value ...]
"""

import datetime
import json
import os
import sys

DIR = "out"


def add(run_id: str, state: str, **kw) -> None:
    os.makedirs(DIR, exist_ok=True)
    rec = {
        "run_id": run_id,
        "state": state,
        "at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        **kw,
    }
    with open(os.path.join(DIR, "status.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    render()


def render() -> None:
    latest: dict = {}
    for line in open(os.path.join(DIR, "status.jsonl")):
        r = json.loads(line)
        latest.setdefault(r["run_id"], {}).update(r)
    keys = [
        "run_id",
        "state",
        "at_utc",
        "infra",
        "config_hash",
        "framework_commit",
        "start_utc",
        "end_utc",
        "cells_ok",
        "cells_expected",
        "notes",
    ]
    with open(os.path.join(DIR, "STATUS.md"), "w") as f:
        f.write("# Run status (generated from status.jsonl; do not edit)\n\n")
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in latest.values():
            f.write("| " + " | ".join(str(r.get(k, "")) for k in keys) + " |\n")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] != "add":
        print(__doc__)
        raise SystemExit(2)
    add(sys.argv[2], sys.argv[3], **dict(a.split("=", 1) for a in sys.argv[4:]))
