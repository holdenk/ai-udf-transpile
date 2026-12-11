# SPDX-License-Identifier: Apache-2.0
"""Serving honours the targets conf: a session is served, and gets filled, only the kinds it asks for."""

from __future__ import annotations

import pytest

from ai_udf_transpile import conf
from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.catalog import AWAITING_APPROVAL, CacheRow
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.targets import TranspileResult


def _row(kind: str, status: str = "success") -> CacheRow:
    return CacheRow(
        udf_key="k", status=status, target_kind=kind, catalyst_sql="x", impl_class="C", impl_source="s"
    )


@pytest.mark.parametrize(
    "targets, kind, status, unwanted",
    [
        ("catalyst,java_udf", "catalyst", "success", None),
        ("java_udf", "catalyst", "success", "catalyst"),
        ("catalyst", "java_udf", "success", "java_udf"),
        # Not served yet, but will be once smoke-tested or approved.
        ("java_udf", "catalyst", "provisional", "catalyst"),
        ("java_udf", "catalyst", AWAITING_APPROVAL, "catalyst"),
        # A failed or pending row's kind is no promise of the next rewrite.
        ("java_udf", "catalyst", "failed", None),
        ("java_udf", "catalyst", "pending", None),
        # A gpu_kernel row is a java_udf for targets, as in the worker.
        ("java_udf", "gpu_kernel", "success", None),
        ("catalyst", "gpu_kernel", "success", "java_udf"),
    ],
)
def test_unwanted_kind(targets, kind, status, unwanted):
    from ai_udf_transpile.transpiler import _unwanted_kind

    conf.set_value(conf.TARGETS, targets)
    assert _unwanted_kind(_row(kind, status), None) == unwanted
    assert _unwanted_kind(None, None) is None


def test_twin_suffix_round_trips_and_keeps_the_rust_twin_key():
    from ai_udf_transpile.targets import NO_RUST_SUFFIX, excluded_kinds, twin_suffix

    assert twin_suffix({"rust"}) == NO_RUST_SUFFIX
    assert twin_suffix({"rust", "catalyst"}) == "+no-catalyst+no-rust"
    assert excluded_kinds("4.3.0" + twin_suffix({"rust", "catalyst"})) == {"rust", "catalyst"}
    assert excluded_kinds("4.3.0") == frozenset()


def _put(cat: SqliteCatalog, version: str, kind: str, status: str = "success") -> str:
    key = f"k{version}"
    payload = {"sql": "_udf_param_0 + 1"} if kind == "catalyst" else {"java_source": "class C {}"}
    cat.upsert_success(
        udf_key=key,
        source_text="def f(x: int) -> int:\n    return x + 1\n",
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        spark_version=version,
        closure_fingerprint="",
        captures={},
        result=TranspileResult(kind=kind, class_name="C", **payload),
        origin="fake",
        hypothesis_passed=True,
        visible=status == "success",
    )
    return key


@pytest.mark.parametrize("status", ["success", "provisional"])
def test_route_key_sends_an_unwanted_kind_to_its_twin(tmp_path, status):
    from ai_udf_transpile.transpiler import route_key

    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _put(cat, "v", "catalyst", status)
    conf.set_value(conf.TARGETS, "catalyst,java_udf")
    assert route_key(cat, None, "v", lambda v: f"k{v}") == ("v", "kv")
    conf.set_value(conf.TARGETS, "java_udf")
    assert route_key(cat, None, "v", lambda v: f"k{v}") == ("v+no-catalyst", "kv+no-catalyst")
    assert cat.get("kv").status == status, "the other session's row is left alone"


def test_route_key_chains_twins_in_a_stable_order(tmp_path):
    from ai_udf_transpile.transpiler import route_key

    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _put(cat, "v", "catalyst")
    _put(cat, "v+no-catalyst", "java_udf")
    # Neither main nor first twin is this session's kind.
    conf.set_value(conf.TARGETS, "rust")
    assert route_key(cat, None, "v", lambda v: f"k{v}")[0] == "v+no-catalyst+no-java_udf"


class _RecordingBackend:
    name = "fake"

    def __init__(self):
        self.targets = None

    def run(self, job, sandbox):
        self.targets = list(job.targets)
        raise BackendDecline("recorded")


def test_worker_offers_a_twin_row_only_the_kinds_its_sessions_serve(tmp_path):
    from ai_udf_transpile.worker import process_row

    cat = SqliteCatalog(tmp_path / "c.sqlite")
    cat.insert_pending(
        udf_key="t",
        source_text="def f(x: int) -> int:\n    return x + 1\n",
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        spark_version="v+no-catalyst",
        closure_fingerprint="",
        captures={},
    )
    assert cat.claim("t", "fake")
    backend = _RecordingBackend()
    process_row(cat, cat.get("t"), backend, spark=None, verify_fn=lambda **k: (True, None))
    assert backend.targets == ["java_udf"]


def _status_kind(catalog, version_like: str = "%") -> list[tuple]:
    rows = catalog._conn.execute(
        "SELECT spark_version, status, target_kind FROM cache WHERE spark_version LIKE ? ORDER BY created_at",
        (version_like,),
    ).fetchall()
    return [tuple(r) for r in rows]


@pytest.mark.spark
def test_pinned_session_gets_its_own_kind_beside_another_sessions_row(spark, sqlite_path):
    from pyspark.sql.types import StringType
    from pyspark.sql.udf import UserDefinedFunction

    from ai_udf_transpile import enable
    from ai_udf_transpile.backends.fake import FakeBackend, backwards
    from ai_udf_transpile.transpiler import served_kind
    from ai_udf_transpile.worker import poll_once

    catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.PARTY_ON_STRINGS, "true")
    UserDefinedFunction(backwards, StringType())
    assert poll_once(catalog, FakeBackend(), spark)
    assert served_kind(UserDefinedFunction(backwards, StringType())) == "catalyst"
    [(main_version, _, _)] = _status_kind(catalog)

    # A java_udf-pinned session (the demo's Java block on a reused catalog).
    conf.set_value(conf.TARGETS, "java_udf")
    # requireApproval would park an unreviewed row on lookup; the pinned
    # session must leave the other session's row as it is.
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    assert not UserDefinedFunction(backwards, StringType()).transpiled
    conf.set_value(conf.REQUIRE_APPROVAL, "off")
    assert _status_kind(catalog, main_version) == [(main_version, "success", "catalyst")]
    [(twin, status, _)] = _status_kind(catalog, "%+no-catalyst")
    assert status == "pending"

    assert poll_once(catalog, FakeBackend(), spark)
    assert _status_kind(catalog, twin) == [(twin, "success", "java_udf")]
    assert served_kind(UserDefinedFunction(backwards, StringType())) == "java_udf"

    conf.set_value(conf.TARGETS, "catalyst,java_udf")
    assert served_kind(UserDefinedFunction(backwards, StringType())) == "catalyst"


@pytest.mark.spark
def test_provisional_row_of_another_kind_is_not_served(spark, sqlite_path):
    from pyspark.sql.types import LongType
    from pyspark.sql.udf import UserDefinedFunction

    from ai_udf_transpile import enable
    from ai_udf_transpile.backends.fake import FakeBackend, plus_one
    from ai_udf_transpile.catalog import expose_provisional
    from ai_udf_transpile.worker import poll_once

    catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    UserDefinedFunction(plus_one, LongType())
    assert poll_once(catalog, FakeBackend(), spark)
    # Mid smoke test in another session: provisional, visible on this thread.
    catalog._conn.execute("UPDATE cache SET status = 'provisional'")
    conf.set_value(conf.TARGETS, "java_udf")
    with expose_provisional():
        assert not UserDefinedFunction(plus_one, LongType()).transpiled


@pytest.mark.spark
def test_refused_remote_row_leaves_the_local_row_alone(spark, sqlite_path):
    import uuid

    from pyspark.sql.types import LongType
    from pyspark.sql.udf import UserDefinedFunction

    from ai_udf_transpile import enable
    from ai_udf_transpile.backends.fake import FakeBackend, plus_one
    from ai_udf_transpile.catalog.writeback import WritebackCatalog
    from ai_udf_transpile.worker import poll_once

    table = f"default.wb_targets_{uuid.uuid4().hex[:12]}"
    try:
        conf.set_value(conf.WRITEBACK_TABLE, table, spark)
        conf.set_value(conf.WRITEBACK_FORMAT, "parquet", spark)
        conf.set_value(conf.WRITEBACK_THRESHOLD, "1", spark)
        catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
        assert isinstance(catalog, WritebackCatalog)
        spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
        UserDefinedFunction(plus_one, LongType())
        assert poll_once(catalog, FakeBackend(), spark)
        assert spark.sql(f"SELECT COUNT(*) FROM {table}").collect()[0][0] == 1
        # Locally the row has since failed, long enough ago to be retried.
        staging = catalog._staging
        staging._conn.execute(
            "UPDATE cache SET status = 'failed', error = 'x', failed_at = '2000-01-01T00:00:00'"
        )
        conf.set_value(conf.TARGETS, "java_udf")
        assert not UserDefinedFunction(plus_one, LongType()).transpiled
        [(main_version, _, _)] = [r for r in _status_kind(staging) if "+no-" not in r[0]]
        assert _status_kind(staging, main_version) == [(main_version, "failed", "catalyst")]
    finally:
        spark.sql(f"DROP TABLE IF EXISTS {table}")
