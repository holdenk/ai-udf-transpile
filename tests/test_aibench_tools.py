# SPDX-License-Identifier: Apache-2.0
"""bench/ harness pieces that need no Spark: config, verify, summarize, tools, catalog copy, deadline."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import sqlite3
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))

from aibench import arms, config, runner, summarize, verify  # noqa: E402


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"bench_tool_{name}", BENCH / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


breakeven = _tool("breakeven")


def _env(catalog_dir="", repeats=2):
    return {"config": {"run": {"repeats": repeats}, "ai": {"catalog_dir": catalog_dir}}}


def _row(kind, fn="f", arm="python", bench="b", repeat=-1, status="ok", rows=10_000_000, env=None, **kw):
    return {
        "kind": kind,
        "bench": bench,
        "function": fn,
        "arm": arm,
        "repeat": repeat,
        "rows": rows,
        "status": status,
        "plan_ok": True,
        "plan_note": "",
        "env": env or _env(),
        **kw,
    }


def _timed(arm, repeat, rate, **kw):
    r = _row("timed", arm=arm, repeat=repeat, seconds=1.0, **kw)
    return {**r, "net_seconds": r["rows"] / rate}


def _write(path, rs):
    path.write_text("".join(json.dumps(r) + "\n" for r in rs))
    return str(path)


def test_spark_conf_override_keeps_dotted_name():
    cfg = config.load(None, ["spark.conf.spark.sql.adaptive.enabled=false", "run.repeats=3"])
    assert cfg["spark"]["conf"] == {"spark.sql.adaptive.enabled": False}
    assert cfg["run"]["repeats"] == 3


def _verify(tmp_path, rs, capsys):
    code = verify.main(_write(tmp_path / "r.jsonl", rs))
    return code, json.loads(capsys.readouterr().out)


def _good_run():
    rs = [_row("setup", arm="", fn="", repeat=-1)]
    for arm in ("baseline", "python"):
        rs.append(_row("prep", arm=arm))
        rs += [_row("timed", arm=arm, repeat=i, seconds=1.0) for i in range(2)]
    return rs


def test_verify_accepts_complete_run(tmp_path, capsys):
    code, out = _verify(tmp_path, _good_run(), capsys)
    assert code == 0 and out["ok"] and out["cells_expected"] == 4


def test_verify_rejects_missing_setup(tmp_path, capsys):
    code, out = _verify(tmp_path, _good_run()[1:], capsys)
    assert code == 1 and not out["ok"]


def test_verify_rejects_duplicate_standing_in_for_missing(tmp_path, capsys):
    rs = _good_run()
    rs = [r for r in rs if not (r["kind"] == "timed" and r["arm"] == "python" and r["repeat"] == 1)]
    rs.append(_row("timed", arm="python", repeat=0, seconds=1.0))  # same count, wrong cells
    code, out = _verify(tmp_path, rs, capsys)
    assert code == 1
    assert out["missing"] == [["b", "f", "python", 1]] and out["duplicated"] == [["b", "f", "python", 0]]


def test_verify_runtime_error_is_scoped_to_its_bench(tmp_path, capsys):
    rs = _good_run()
    for r in list(rs):  # bench b2: the python arm raised
        if r["kind"] == "prep":
            rs.append({**r, "bench": "b2"})
    rs.append(_row("prep", arm="python", bench="b2", status="runtime_error"))
    rs += [_row("timed", arm="baseline", bench="b2", repeat=i, seconds=1.0) for i in range(2)]
    code, out = _verify(tmp_path, rs, capsys)
    assert code == 0 and out["cells_expected"] == 6  # b: 4 cells, b2: baseline only


def test_verify_fails_on_timeout(tmp_path, capsys):
    rs = _good_run() + [_row("prep", arm="python", status="timeout")]
    code, out = _verify(tmp_path, rs, capsys)
    assert code == 1 and out["errors"][0][2] == "timeout"


def _summary(tmp_path, rs, capsys, *args):
    summarize.main([_write(tmp_path / "r.jsonl", rs), *args])
    return capsys.readouterr().out


def test_summarize_uses_same_udf_type_baseline(tmp_path, capsys):
    def fn_rows(arm, net):
        return [
            _row("prep", arm=arm, udf_type="x"),
            _row("timed", arm=arm, repeat=0, seconds=1.0, net_seconds=net),
        ]

    rs = fn_rows("python", 40.0) + fn_rows("python@arrow", 20.0) + fn_rows("ai_sql@arrow", 10.0)
    out = _summary(tmp_path, rs, capsys)
    line = next(ln for ln in out.splitlines() if ln.startswith("f") and "ai_sql@arrow" in ln)
    assert "2.0x" in line and "4.0x" not in line  # against python@arrow (20), not python (40)


def test_summarize_shows_terminal_status_beside_partial_samples(tmp_path, capsys):
    rs = [
        _row("prep", arm="python"),
        _row("timed", arm="python", repeat=0, seconds=1.0, net_seconds=1.0),
        _row("prep", arm="python", status="runtime_error"),
    ]
    out = _summary(tmp_path, rs, capsys)
    assert "runtime_error (after 1 timed repeats)" in out


def _fill(root, fn, kind="catalyst", status="success", wall=10.0):
    root.mkdir(parents=True, exist_ok=True)
    rec = {"tag": f"source/{kind}/{fn}", "function": fn, "repr": "source", "kind": kind}
    rec |= {"status": status, "wall_s": wall, "attempts": 1}
    with open(root / f"fill-{kind}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def _breakeven(tmp_path, cats, *runs, **kw):
    assert breakeven.main(str(tmp_path / "out"), str(cats), *runs, **kw) == 0
    return json.loads((tmp_path / "out" / "summary.json").read_text()), (
        (tmp_path / "out" / "breakeven.csv").read_text()
    )


def test_breakeven_pairs_fill_with_its_own_catalog_and_udf_type(tmp_path):
    cats = tmp_path / "cats"
    _fill(cats / "source", "f")
    _fill(cats / "other", "f")
    run = [
        _timed("python", 0, 1e6, env=_env(str(cats / "source"))),
        _timed("ai_sql", 0, 1e7, env=_env(str(cats / "source"))),
        _timed("python@arrow", 0, 2e6, env=_env(str(cats / "source"))),
        _timed("ai_sql@arrow", 0, 4e6, env=_env(str(cats / "source"))),
    ]
    _, csv_text = _breakeven(tmp_path, cats, _write(tmp_path / "r.jsonl", run))
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    by_type = {r["udf_type"]: r for r in rows if r["speedup"]}
    assert set(by_type) == {"plain", "arrow"}
    assert by_type["plain"]["speedup"] == "10.0" and by_type["arrow"]["speedup"] == "2.0"
    assert len([r for r in rows if r["speedup"]]) == 2  # the "other" catalog got no rate


def test_breakeven_ignores_coverage_runs_and_failed_arms(tmp_path):
    cats = tmp_path / "cats"
    _fill(cats / "source", "f")
    env = _env(str(cats / "source"))
    run = [
        _timed("python", 0, 1e6, env=env, rows=100_000),  # coverage-only
        _timed("ai_sql", 0, 1e7, env=env, rows=100_000),
        _timed("python", 0, 1e6, env=env),
        _timed("ai_sql", 0, 1e7, env=env),
        _row("prep", arm="ai_sql", status="runtime_error", env=env),  # failed after repeat 0
    ]
    summ, _ = _breakeven(tmp_path, cats, _write(tmp_path / "r.jsonl", run))
    assert summ["with_perf"] == 0
    summ, _ = _breakeven(tmp_path, cats, _write(tmp_path / "r.jsonl", run[:4]), min_rows=1)
    assert summ["with_perf"] == 1


def test_repeats_at_or_below_the_baseline_count_in_the_median(tmp_path, capsys):
    cats = tmp_path / "cats"
    _fill(cats, "f")
    rs = [
        _row("timed", arm=arm, repeat=i, seconds=s, env=_env(str(cats)))
        for arm, seconds in (
            ("baseline", (0.9, 1.0, 1.1)),
            ("python", (5.0, 5.0, 5.0)),  # net 4
            ("ai_sql", (0.5, 2.0, 3.0)),  # net -0.5, 1, 2: 4x, not the survivors' 2.7x
            ("static", (0.5, 0.6, 3.0)),  # median below the baseline: no rate at all
        )
        for i, s in enumerate(seconds)
    ]
    runner._subtract_baseline(rs)
    preps = [_row("prep", arm=arm) for arm in ("baseline", "python", "ai_sql", "static")]
    lines = {ln.split()[1]: ln for ln in _summary(tmp_path, preps + rs, capsys).splitlines()[1:]}
    assert "4.0x" in lines["ai_sql"] and "nanx" in lines["static"]
    _, csv_text = _breakeven(tmp_path, cats, _write(tmp_path / "r.jsonl", rs))
    assert [r["speedup"] for r in csv.DictReader(io.StringIO(csv_text))] == ["4.0"]


def test_private_copy_includes_committed_wal_rows(tmp_path):
    src, dst = tmp_path / "src.sqlite", tmp_path / "dst.sqlite"
    conn = sqlite3.connect(src)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA wal_autocheckpoint=0")
    conn.execute("CREATE TABLE cache (k TEXT)")
    conn.execute("INSERT INTO cache VALUES ('row')")
    conn.commit()  # committed, still only in the -wal file; the writer stays open
    arms._private_copy(str(src), str(dst))
    assert (tmp_path / "src.sqlite-wal").stat().st_size > 0  # the source was only read
    conn.close()
    assert sqlite3.connect(dst).execute("SELECT k FROM cache").fetchall() == [("row",)]


class _Write:
    def __init__(self, block):
        self.block = block

    def format(self, _):
        return self

    def mode(self, _):
        return self

    def save(self):
        if self.block:
            self.block.wait(5)
            raise RuntimeError("Job 1 cancelled part of cancelled job group g")


def _fake_spark(cancelled):
    sc = SimpleNamespace(
        setJobGroup=lambda *a, **k: None,
        cancelJobGroup=lambda g: cancelled.set(),
    )
    return SimpleNamespace(sparkContext=sc)


def test_timed_cancels_the_group_at_the_deadline(monkeypatch):
    monkeypatch.setattr(runner, "_executor_times", lambda *_: (None, None))
    cancelled = threading.Event()
    df = SimpleNamespace(write=_Write(cancelled))
    with pytest.raises(TimeoutError, match="timeout_s=0.1"):
        runner._timed(_fake_spark(cancelled), df, "g", False, 0.1)
    assert cancelled.is_set()


def test_timed_without_deadline_runs_to_completion(monkeypatch):
    monkeypatch.setattr(runner, "_executor_times", lambda *_: (1.0, 2.0))
    secs, run, cpu = runner._timed(
        _fake_spark(threading.Event()), SimpleNamespace(write=_Write(None)), "g", False
    )
    assert secs >= 0 and (run, cpu) == (1.0, 2.0)
