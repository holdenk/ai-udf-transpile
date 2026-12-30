# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import uuid

import pytest

pytest.importorskip("pyspark")

from pyspark.sql.functions import udf
from pyspark.sql.types import LongType
from pyspark.sql.udf import UserDefinedFunction

from ai_udf_transpile import conf, enable, rapids, register_impl
from ai_udf_transpile.backends.fake import FakeBackend, plus_one
from ai_udf_transpile.catalog import iso_now, payload_digest
from ai_udf_transpile.catalog.writeback import WritebackCatalog
from ai_udf_transpile.transpiler import get_catalog
from ai_udf_transpile.worker import poll_once

pytestmark = pytest.mark.spark


def test_register_impl_catalyst_hit(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    key = register_impl(
        spark,
        plus_one,
        kind="catalyst",
        catalyst_sql="_udf_param_0 + 1",
        return_type=LongType(),
        verify=True,
    )
    row = get_catalog().get(key)
    assert row is not None
    assert row.status == "success"
    assert row.origin == "human"
    constructed = UserDefinedFunction(plus_one, LongType())
    assert constructed.transpiled, "human catalyst impl was not reconstructed"
    df = spark.createDataFrame([(3,)], ["x"])
    assert df.select(constructed("x")).collect()[0][0] == 4


def test_register_impl_requires_types(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)

    def untyped(x):
        return x + 1

    with pytest.raises(ValueError):
        register_impl(
            spark,
            untyped,
            catalyst_sql="_udf_param_0 + 1",
            return_type=LongType(),
            verify=False,
        )


LAMBDA_CLOSING = "transform(array(1), y -> y + _udf_param_0)[0]"


def _register(spark, sql, verify=True):
    return register_impl(
        spark, plus_one, kind="catalyst", catalyst_sql=sql, return_type=LongType(), verify=verify
    )


@pytest.mark.parametrize("status", ["success", "awaiting_approval"])
def test_register_impl_failing_reconstruction_keeps_the_verified_rewrite(spark, sqlite_path, status):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    if status == "awaiting_approval":
        get_catalog().mark_awaiting_approval(key)
    with pytest.raises(ValueError, match="reconstruction"):
        _register(spark, LAMBDA_CLOSING, verify=False)
    row = get_catalog().get(key)
    assert row.status == status
    assert row.catalyst_sql == "_udf_param_0 + 1"
    assert row.hypothesis_passed is True


def test_register_impl_refuses_a_row_in_flight(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    cat = get_catalog()
    for status in ("running", "provisional"):
        cat._conn.execute(
            "UPDATE cache SET status = ?, claimed_at = ? WHERE udf_key = ?", (status, iso_now(), key)
        )
        with pytest.raises(ValueError, match="in flight"):
            _register(spark, "1 + _udf_param_0")
        row = cat.get(key)
        assert row.status == status and row.catalyst_sql == "_udf_param_0 + 1"


def test_register_impl_does_not_stand_in_for_the_reviewer(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    cat = get_catalog()
    cat.mark_awaiting_approval(key)
    with pytest.raises(ValueError, match="awaiting approval"):
        _register(spark, "_udf_param_0 + 1")
    assert cat.reject(key, "alice", "no", expected_digest=payload_digest(cat.get(key)))
    with pytest.raises(ValueError, match="alice rejected"):
        _register(spark, "_udf_param_0 + 1")
    assert cat.get(key).status == "failed"
    # A different rewrite is a new candidate, as with any new payload.
    _register(spark, "1 + _udf_param_0")
    row = cat.get(key)
    assert row.status == "success" and row.catalyst_sql == "1 + _udf_param_0"


def test_register_impl_takes_over_a_provisional_row_left_by_a_crash(spark, sqlite_path):
    # A registration that died between writing its row and promoting it; no
    # worker runs reclaim_stale, so only claimTimeoutSeconds frees the key.
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    cat = get_catalog()
    cat._conn.execute(
        "UPDATE cache SET status = 'provisional', claimed_at = '2000-01-01T00:00:00' WHERE udf_key = ?",
        (key,),
    )
    _register(spark, "1 + _udf_param_0")
    row = cat.get(key)
    assert row.status == "success" and row.catalyst_sql == "1 + _udf_param_0"


@pytest.fixture
def writeback(spark, sqlite_path):
    table = f"default.wb_{uuid.uuid4().hex[:12]}"

    def make(threshold: str) -> WritebackCatalog:
        conf.set_value(conf.WRITEBACK_TABLE, table, spark)
        conf.set_value(conf.WRITEBACK_FORMAT, "parquet", spark)
        conf.set_value(conf.WRITEBACK_THRESHOLD, threshold, spark)
        catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
        assert isinstance(catalog, WritebackCatalog)
        return catalog

    yield make
    spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_register_impl_does_not_restore_a_shared_table_row(spark, writeback):
    catalog = writeback("1")
    key = _register(spark, "_udf_param_0 + 1")  # published to the shared table
    catalog._staging._conn.execute("DELETE FROM cache WHERE udf_key = ?", (key,))
    with pytest.raises(ValueError, match="reconstruction"):
        _register(spark, LAMBDA_CLOSING, verify=False)
    # The shared row never existed locally: it is not written back into
    # staging as a trusted local success, bypassing backfill and approval.
    local = catalog._staging.get(key)
    assert local is not None and local.status == "failed"


@pytest.mark.parametrize("threshold", ["1", "5"])
def test_register_impl_restore_keeps_the_publish_state(spark, writeback, threshold):
    catalog = writeback(threshold)
    key = _register(spark, "_udf_param_0 + 1")

    def publish_state():
        query = "SELECT publish_ready, written_back_at FROM cache WHERE udf_key = ?"
        return tuple(catalog._staging._conn.execute(query, (key,)).fetchone())

    ready, written_back_at = publish_state()
    assert ready == 1 and (written_back_at is not None) == (threshold == "1")
    with pytest.raises(ValueError, match="reconstruction"):
        _register(spark, LAMBDA_CLOSING, verify=False)
    after = catalog._staging.get(key)
    assert after.status == "success" and after.catalyst_sql == "_udf_param_0 + 1"
    assert publish_state() == (1, written_back_at)
    # Unflushed stays staged for the next flush; flushed is not appended twice.
    staged = [row.udf_key for row in catalog._staging.staged_successes()]
    assert staged == ([] if threshold == "1" else [key])


def test_register_impl_refuses_a_rejected_rewrite_after_a_retry(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    cat = get_catalog()
    cat.mark_awaiting_approval(key)
    assert cat.reject(key, "alice", "no", expected_digest=payload_digest(cat.get(key)))
    # The cooldown let a retry run: its failed candidate replaced the rejected
    # one and the review stamp is gone. rejected_digests still has it.
    cat._conn.execute(
        "UPDATE cache SET catalyst_sql = '_udf_param_0 + 2', reviewed_by = NULL, reviewed_at = NULL "
        "WHERE udf_key = ?",
        (key,),
    )
    with pytest.raises(ValueError, match="rejected this exact rewrite"):
        _register(spark, "_udf_param_0 + 1")
    _register(spark, "1 + _udf_param_0")
    assert cat.get(key).status == "success"


@pytest.mark.parametrize("sampling", ["false", "true"])
def test_register_impl_accepts_a_decorated_udf_and_a_type_alias(spark, sqlite_path, sampling):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.SAMPLING, sampling, spark)

    @udf("long")
    def decorated(x: int) -> int:
        return x + 1

    key = register_impl(spark, decorated, catalyst_sql="_udf_param_0 + 1", return_type="long")
    assert [row.udf_key for row in get_catalog().list_rows()] == [key]  # the key the hook used


@pytest.mark.parametrize("state", ["awaiting_approval", "claimed meanwhile"])
def test_register_impl_that_fails_verification_leaves_others_work(spark, sqlite_path, monkeypatch, state):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    cat = get_catalog()
    if state == "awaiting_approval":
        cat.mark_awaiting_approval(key)
    else:
        cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = ?", (key,))
        original = rapids.verify_result
        monkeypatch.setattr(
            rapids, "verify_result", lambda *a, **k: cat.claim(key, "fake") and original(*a, **k)
        )
    with pytest.raises(ValueError, match="Hypothesis failed"):
        _register(spark, "_udf_param_0 + 2")
    row = cat.get(key)
    assert row.catalyst_sql == "_udf_param_0 + 1"
    assert row.status == ("awaiting_approval" if state == "awaiting_approval" else "running")


def test_tuple_and_bytes_captures_verify_as_python_sees_them(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    pair, salt = (0, 7), b"salt"

    def is_pair(x: int) -> bool:
        return (x, len(salt) + 3) == pair

    key = register_impl(
        spark, is_pair, catalyst_sql="_udf_param_0 <=> 0", return_type="boolean", verify=False
    )
    cat = get_catalog()
    cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = ?", (key,))
    assert poll_once(cat, FakeBackend(), spark)  # from the stored captures, not the live function
    (row,) = cat.list_rows()
    assert (row.udf_key, row.status) == (key, "success"), row.error
