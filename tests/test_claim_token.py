# SPDX-License-Identifier: Apache-2.0
"""A reclaimed attempt cannot write over the attempt that replaced it."""

from __future__ import annotations

import pytest

from ai_udf_transpile.backends.fake import plus_one
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.targets import TranspileResult
from ai_udf_transpile.worker import process_row


class _SqlBackend:
    name = "fake"

    def __init__(self, sql: str):
        self.sql = sql

    def run(self, job, sandbox):
        return TranspileResult(kind="catalyst", sql=self.sql)


def _pending(tmp_path) -> SqliteCatalog:
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    cat.insert_pending(
        udf_key="k",
        source_text=canonical_source_from_func(plus_one),
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    return cat


def _provisional(cat: SqliteCatalog, sql: str, token: str) -> None:
    result = TranspileResult(kind="catalyst", sql=sql)
    cat.mark_success("k", result, "fake", visible=False, claim_token=token)


def _expire_claim(cat: SqliteCatalog) -> None:
    cat._conn.execute("UPDATE cache SET claimed_at = '2000-01-01T00:00:00' WHERE udf_key = 'k'")
    assert cat.reclaim_stale(60, 3) == 1


@pytest.mark.parametrize("stale_outcome", [(True, None), (False, "mismatch")])
def test_reclaimed_attempt_cannot_overwrite_the_newer_one(tmp_path, stale_outcome):
    cat = _pending(tmp_path)
    assert cat.claim("k", "fake")
    stale = cat.get("k")

    def slow_verify(**kwargs):
        # Verification outlives the claim: the row is reclaimed and a second
        # worker takes it all the way to success before this one returns.
        _expire_claim(cat)
        assert cat.claim("k", "fake")
        good = _SqlBackend("_udf_param_0 + 1")
        process_row(cat, cat.get("k"), good, spark=None, verify_fn=lambda **k: (True, None))
        assert cat.get("k").status == "success"
        return stale_outcome

    process_row(cat, stale, _SqlBackend("_udf_param_0 + 2"), spark=None, verify_fn=slow_verify)
    row = cat.get("k")
    assert row.status == "success"
    assert row.catalyst_sql == "_udf_param_0 + 1"
    assert row.claim_token is None


def test_promote_does_not_serve_another_attempts_payload(tmp_path):
    cat = _pending(tmp_path)
    assert cat.claim("k", "fake")
    first = cat.get("k").claim_token
    _provisional(cat, "_udf_param_0 + 1", first)
    # Reclaimed during its smoke test; the next attempt writes its own payload.
    _expire_claim(cat)
    assert cat.claim("k", "fake")
    second = cat.get("k").claim_token
    assert second and second != first
    _provisional(cat, "_udf_param_0 + 2", second)
    cat.promote_success("k", claim_token=first)
    assert cat.get("k").status == "provisional", "the first attempt smoke-tested a different payload"
    cat.promote_success("k", claim_token=second)
    row = cat.get("k")
    assert row.status == "success" and row.catalyst_sql == "_udf_param_0 + 2"


def test_provisional_row_restarts_its_claim_clock(tmp_path):
    cat = _pending(tmp_path)
    assert cat.claim("k", "fake")
    token = cat.get("k").claim_token
    # Verification took longer than the claim timeout.
    cat._conn.execute("UPDATE cache SET claimed_at = '2000-01-01T00:00:00' WHERE udf_key = 'k'")
    _provisional(cat, "_udf_param_0 + 1", token)
    assert cat.reclaim_stale(60, 3) == 0, "the smoke test gets its own claim window"
    assert cat.get("k").status == "provisional"


def test_untokened_writes_are_unchanged(tmp_path):
    # register_impl and direct callers pass no token and still write.
    cat = _pending(tmp_path)
    assert cat.claim("k", "fake")
    cat.mark_failed("k", "boom")
    row = cat.get("k")
    assert row.status == "failed" and row.claim_token is None


def test_delta_worker_writes_carry_the_claim_token():
    from ai_udf_transpile.catalog import CacheRow
    from ai_udf_transpile.catalog.delta import DeltaCatalog

    sql: list[str] = []
    cat = DeltaCatalog.__new__(DeltaCatalog)
    cat.table = "t"
    cat.spark = type("S", (), {"sql": lambda self, q: sql.append(q)})()
    cat._select = lambda key: CacheRow(udf_key=key)  # type: ignore[method-assign]

    result = TranspileResult(kind="catalyst", sql="a + 1")
    cat.mark_success("k", result, "fake", visible=False, claim_token="tok")
    cat.promote_success("k", claim_token="tok")
    cat.mark_failed("k", "boom", claim_token="tok")
    cat.mark_awaiting_approval("k", claim_token="tok")
    assert len(sql) == 4
    for statement in sql:
        assert "AND claim_token = 'tok'" in statement

    sql.clear()
    cat.mark_failed("k", "boom")
    [untokened] = sql
    assert "AND claim_token =" not in untokened
