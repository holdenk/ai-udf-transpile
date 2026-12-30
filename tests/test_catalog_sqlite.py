# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import partial

import pytest
from review_helpers import pending

from ai_udf_transpile import conf
from ai_udf_transpile.backends.fake import plus_one
from ai_udf_transpile.catalog import HIT, MISS, WAIT, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.targets import TranspileResult

_pending = partial(pending, key="k1", func=plus_one)


def test_insert_pending_rejects_missing_types(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    with pytest.raises(ValueError):
        cat.insert_pending(
            udf_key="k",
            source_text="def f(x): return x",
            param_names=["x"],
            input_types=[],
            input_categories=[],
            return_type="",
            spark_version="t",
            closure_fingerprint="",
            captures={},
        )


def test_cas_two_threads_one_winner(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    barrier = threading.Barrier(2)
    winners: list[bool] = []
    lock = threading.Lock()

    def claim() -> None:
        barrier.wait()
        won = cat.claim("k1", "fake")
        with lock:
            winners.append(bool(won))

    t1 = threading.Thread(target=claim)
    t2 = threading.Thread(target=claim)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert winners.count(True) == 1
    assert winners.count(False) == 1
    row = cat.get("k1")
    assert row is not None
    assert row.status == "running"
    assert row.attempt_count == 1


def test_failed_cooldown_does_not_requeue(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_failed("k1", "nope")
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None
    assert row.status == "failed"
    # Second lookup still wait (no extra pending insert from lookup)
    kind2, _ = cat.lookup("k1")
    assert kind2 == WAIT


def test_failed_after_cooldown_requeues_when_retries_remain(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_failed("k1", "nope")
    # Pretend the failure was yesterday and we still have retry budget.
    old = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT:%H:%M:%S")
    cat._conn.execute("UPDATE cache SET failed_at = ?, attempt_count = 1 WHERE udf_key = 'k1'", (old,))
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None
    assert row.status == "pending"


def test_max_retries_exhausted_stays_failed(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_failed("k1", "nope")
    old = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S")
    max_retries = int(conf.DEFAULTS[conf.MAX_RETRIES])
    cat._conn.execute(
        "UPDATE cache SET failed_at = ?, attempt_count = ? WHERE udf_key = 'k1'",
        (old, max_retries),
    )
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None
    assert row.status == "failed"


def test_infra_failure_requeues_without_waiting_for_cooldown(tmp_path):
    # A BackendError row (CLI crash/timeout/empty output) is transient: it
    # retries on the next claim without waiting out the decline cooldown.
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "coco")
    cat.mark_failed("k1", "BackendError: empty CLI output (no OUT.sql, OUT.java, or stdout)")
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None
    assert row.status == "pending"


def test_infra_failure_waits_for_cooldown_after_initial_retries(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    max_retries = int(conf.DEFAULTS[conf.MAX_RETRIES])
    assert cat.claim("k1", "coco")
    cat.mark_failed("k1", "BackendError: coco timed out after 300s")
    cat._conn.execute("UPDATE cache SET attempt_count = ? WHERE udf_key = 'k1'", (max_retries,))
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None
    assert row.status == "failed"


def test_infra_failure_requeues_after_cooldown_even_when_retries_exhausted(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    max_retries = int(conf.DEFAULTS[conf.MAX_RETRIES])
    assert cat.claim("k1", "coco")
    cat.mark_failed("k1", "BackendError: rate limited")
    old = (datetime.now(timezone.utc) - timedelta(days=2)).strftime("%Y-%m-%dT%H:%M:%S")
    cat._conn.execute(
        "UPDATE cache SET failed_at = ?, attempt_count = ? WHERE udf_key = 'k1'",
        (old, max_retries),
    )
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None
    assert row.status == "pending"


def test_success_is_a_hit(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_success(
        "k1",
        TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
        origin="fake",
    )
    kind, row = cat.lookup("k1")
    assert kind == HIT
    assert row is not None
    assert row.catalyst_sql == "_udf_param_0 + 1"


def test_miss_on_empty(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    kind, row = cat.lookup("missing")
    assert kind == MISS
    assert row is None


def test_model_recorded_on_success(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "claude")
    cat.mark_success(
        "k1",
        TranspileResult(kind="catalyst", sql="_udf_param_0 + 1", model="claude-x-1"),
        origin="claude",
    )
    row = cat.get("k1")
    assert row is not None
    assert row.model == "claude-x-1"
    assert row.origin == "claude"
    assert row.backend == "claude"


def test_failure_records_origin_and_model(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "coco")
    cat.mark_failed("k1", "hypothesis failed: mismatch", origin="coco", model="snow-x")
    row = cat.get("k1")
    assert row is not None
    assert row.status == "failed"
    assert row.error == "hypothesis failed: mismatch"
    assert row.origin == "coco"
    assert row.model == "snow-x"
    assert row.failed_at is not None


def test_mark_failed_keeps_rejected_candidate(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "coco")
    cat.mark_failed(
        "k1",
        "mismatch on (3,): python=True sql=False",
        origin="coco",
        result=TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
    )
    row = cat.get("k1")
    assert row is not None
    assert row.status == "failed"
    assert row.target_kind == "catalyst"
    assert row.catalyst_sql == "_udf_param_0 + 1"
    # a later failure with no candidate must not clobber it
    cat.mark_failed("k1", "again")
    row = cat.get("k1")
    assert row is not None
    assert row.error == "again"
    assert row.catalyst_sql == "_udf_param_0 + 1"
    # a retry failing with a different candidate replaces it
    cat.mark_failed("k1", "third", result=TranspileResult(kind="catalyst", sql="_udf_param_0 + 2"))
    row = cat.get("k1")
    assert row is not None
    assert row.catalyst_sql == "_udf_param_0 + 2"
    # safety: a failed row with a candidate is never a lookup HIT
    assert cat.lookup("k1")[0] is not HIT


def test_mark_failed_without_origin_keeps_existing(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "cursor")
    cat.mark_failed("k1", "first", origin="cursor", model="m1")
    cat.mark_failed("k1", "second")
    row = cat.get("k1")
    assert row is not None
    assert row.error == "second"
    assert row.origin == "cursor"  # COALESCE: not overwritten by NULL
    assert row.model == "m1"


def test_model_column_added_to_existing_db(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE cache (udf_key TEXT PRIMARY KEY, status TEXT NOT NULL, "
        "return_type TEXT NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0)"
    )
    conn.execute("INSERT INTO cache (udf_key, status, return_type) VALUES ('old', 'success', 'bigint')")
    conn.commit()
    conn.close()
    cat = SqliteCatalog(path)  # migration adds model
    cols = {r[1] for r in cat._conn.execute("PRAGMA table_info(cache)")}
    assert "model" in cols
    assert "publish_ready" in cols
    ready = cat._conn.execute("SELECT publish_ready FROM cache WHERE udf_key = 'old'").fetchone()
    assert ready is not None and ready[0] == 1
    tol = cat._conn.execute("SELECT tolerance FROM cache WHERE udf_key = 'old'").fetchone()
    assert tol is not None and tol[0] is None


def test_missing_tolerance_is_an_exact_check(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_success(
        "k1",
        TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
        origin="fake",
    )
    assert cat.get("k1").tolerance is None
    assert cat.lookup("k1")[0] == HIT


def test_looser_than_configured_tolerance_is_rechecked(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_success(
        "k1",
        TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
        origin="fake",
        tolerance=1.0,
    )
    assert cat.get("k1").tolerance == 1.0
    conf.set_value(conf.TOLERANCE, "1")
    assert cat.lookup("k1")[0] == HIT
    conf.set_value(conf.TOLERANCE, "0.5")
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None and row.status == "pending"


def test_provisional_is_hidden_until_promoted(tmp_path):
    import threading

    from ai_udf_transpile.catalog import expose_provisional

    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    assert cat.claim("k1", "fake")
    cat.mark_success(
        "k1",
        TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
        origin="fake",
        visible=False,
    )
    kind, row = cat.lookup("k1")
    assert kind == WAIT
    assert row is not None and row.status == "provisional"
    seen: dict[str, str] = {}

    def other() -> None:
        seen["kind"] = cat.lookup("k1")[0]

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert seen["kind"] == WAIT
    with expose_provisional():
        assert cat.lookup("k1")[0] == HIT
    assert cat.staged_successes() == []
    cat.promote_success("k1")
    assert cat.lookup("k1")[0] == HIT
    assert cat.staged_successes() == []
    cat.mark_publish_ready("k1")
    assert [r.udf_key for r in cat.staged_successes()] == ["k1"]


def test_a_failed_retry_replaces_the_whole_candidate_and_its_review(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    java = TranspileResult(
        kind="java_udf", java_source="class J {}", class_name="J", entry="e", binary=b"jar"
    )
    cat.mark_success("k1", java, "fake")
    cat.mark_awaiting_approval("k1")
    assert cat.reject("k1", "alice", expected_digest=payload_digest(cat.get("k1")))
    cat.mark_failed("k1", "declined")
    assert cat.get("k1").as_result() == java and cat.get("k1").reviewed_by == "alice", "nothing new to store"
    retry = TranspileResult(kind="catalyst", sql="_udf_param_0")
    cat.mark_failed("k1", "mismatch", result=retry)
    row = cat.get("k1")
    assert row.as_result() == retry
    assert (row.reviewed_by, row.reviewed_at) == (None, None)


def test_only_the_version_that_was_published_is_marked_written_back(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat)
    cat.mark_success("k1", TranspileResult(kind="catalyst", sql="old"), "fake")
    cat.mark_publish_ready("k1")
    published = cat.staged_successes()
    cat.mark_success("k1", TranspileResult(kind="catalyst", sql="new"), "fake")  # while the append runs
    cat.mark_publish_ready("k1")
    cat.mark_written_back(published)
    staged = cat.staged_successes()
    assert [row.catalyst_sql for row in staged] == ["new"]
    cat.mark_written_back(staged)
    assert cat.staged_successes() == []


def test_concurrent_opens_of_an_old_file_migrate_it_once(tmp_path):
    with ThreadPoolExecutor(8) as pool:
        for i in range(20):
            path = tmp_path / f"{i}.sqlite"
            conn = sqlite3.connect(path)
            conn.execute(
                "CREATE TABLE cache (udf_key TEXT PRIMARY KEY, return_type TEXT NOT NULL, status TEXT)"
            )
            conn.close()
            for cat in pool.map(SqliteCatalog, [path] * 8):
                cat.close()
