# SPDX-License-Identifier: Apache-2.0
"""verification_retries: AI answered, verification said no. Declines and backend errors are not it."""

from __future__ import annotations

import io
import sqlite3

import pytest
from review_helpers import OK, ScriptedBackend, parked, pending, run

from ai_udf_transpile import approve, conf
from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.catalog.sqlite import _SCHEMA, SqliteCatalog
from ai_udf_transpile.review import validate_annotations
from ai_udf_transpile.targets import TranspileResult

BAD = lambda **k: (False, "output differs")  # noqa: E731


@pytest.fixture(autouse=True)
def _reset_conf():
    conf.reset_runtime()
    yield
    conf.reset_runtime()


class Raising:
    name = "raising"

    def __init__(self, exc):
        self.exc = exc

    def run(self, job, sandbox):
        raise self.exc


def _fresh(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    return cat


def test_a_candidate_that_fails_verification_is_counted(tmp_path):
    row = run(_fresh(tmp_path), verify_fn=BAD)
    assert (row.status, row.attempt_count, row.verification_retries) == ("failed", 1, 1)


@pytest.mark.parametrize("exc", [BackendDecline("no"), RuntimeError("cli crashed")])
def test_declines_and_backend_errors_are_attempts_not_verification_retries(tmp_path, exc):
    row = run(_fresh(tmp_path), backend=Raising(exc))
    assert (row.status, row.attempt_count, row.verification_retries) == ("failed", 1, 0)


def test_a_rewrite_failing_the_reconstruction_smoke_test_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr("ai_udf_transpile.worker.sql_reconstruction_error", lambda result: "lambda body")
    row = run(_fresh(tmp_path), backend=ScriptedBackend(), verify_fn=OK)
    assert (row.status, row.attempt_count, row.verification_retries) == ("failed", 1, 1)


def test_a_human_payload_failing_reverification_is_not_an_ai_retry(tmp_path):
    cat = _fresh(tmp_path)
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1"), "human")
    cat._conn.execute("UPDATE cache SET status = 'pending', origin = 'human' WHERE udf_key = 'k'")
    row = run(cat, verify_fn=BAD)
    assert (row.status, row.verification_retries) == ("failed", 0)


def test_the_count_survives_a_later_success_and_grows_per_failed_candidate(tmp_path):
    cat = _fresh(tmp_path)
    run(cat, verify_fn=BAD)
    for expected in (2, 3):
        cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")
        row = run(cat, verify_fn=BAD)
        assert row.verification_retries == expected
    cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")
    row = run(cat, backend=ScriptedBackend(), verify_fn=OK)
    assert (row.status, row.attempt_count, row.verification_retries) == ("success", 4, 3)


def test_new_annotations_start_the_budget_over(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    cat._conn.execute("UPDATE cache SET verification_retries = 2 WHERE udf_key = 'k'")
    row = cat.get("k")
    date = validate_annotations({"params": {"p0": {"format": "date"}}}, ["p0"], ["string"])
    cat.set_annotations("default", row.code_digest, date, "alice")
    again = cat.get("k")
    assert (again.status, again.attempt_count, again.verification_retries) == ("pending", 0, 0)


def test_an_old_database_gains_the_column_at_zero(tmp_path):
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(_SCHEMA.replace("    verification_retries INTEGER NOT NULL DEFAULT 0,\n", ""))
    conn.execute(
        "INSERT INTO cache (udf_key, source_text, param_names, input_types, input_categories, return_type, "
        "closure_fingerprint, status, attempt_count) "
        "VALUES ('old', 's', '[]', '[\"string\"]', '[]', 'string', '', 'failed', 2)"
    )
    conn.commit()
    conn.close()
    row = SqliteCatalog(path).get("old")
    assert (row.attempt_count, row.verification_retries) == (2, 0)


def test_cli_summary_shows_both_counters(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    cat._conn.execute("UPDATE cache SET attempt_count = 3, verification_retries = 2 WHERE udf_key = 'k'")
    out = approve.describe(cat.get("k"), cat)
    assert "attempts  3  verification retries 2" in out
    listed = io.StringIO()
    assert approve.main(["--sqlite-path", str(tmp_path / "c.sqlite"), "--list"], out=listed) == 0
    assert "verification retries 2" in listed.getvalue()
