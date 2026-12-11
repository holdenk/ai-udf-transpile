# SPDX-License-Identifier: Apache-2.0
"""The plugin refuses to run unless the session has spark.sql.ansi.enabled=true."""

from __future__ import annotations

import sys
import types

import pytest
from conftest import _ConfOnlySession

from ai_udf_transpile import AnsiModeRequired, conf, enable, register_impl
from ai_udf_transpile.backends.fake import FakeBackend, plus_one
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.targets import TranspileResult
from ai_udf_transpile.transpiler import get_catalog, get_session, set_catalog
from ai_udf_transpile.verify import hypothesis_check
from ai_udf_transpile.worker import poll_once


@pytest.mark.parametrize("value", ["true", "TRUE", " true "])
def test_ansi_enabled_true(value):
    assert conf.ansi_enabled(_ConfOnlySession(value))


@pytest.mark.parametrize("value", ["false", "", None])
def test_ansi_enabled_false_or_unset(value):
    assert not conf.ansi_enabled(_ConfOnlySession(value))


def test_ansi_enabled_unreadable_conf_counts_as_off():
    assert not conf.ansi_enabled(object())


def test_require_ansi_names_the_conf_and_the_caller(non_ansi_session):
    with pytest.raises(
        AnsiModeRequired, match=r"widget requires ANSI mode: set spark\.sql\.ansi\.enabled=true"
    ):
        conf.require_ansi(non_ansi_session, "widget")
    conf.require_ansi(_ConfOnlySession("true"), "widget")


def test_ansi_mode_required_is_a_runtime_error():
    assert issubclass(AnsiModeRequired, RuntimeError)


def test_enable_refuses_and_leaves_the_session_untouched(non_ansi_session, sqlite_path):
    before = dict(non_ansi_session.values)
    with pytest.raises(AnsiModeRequired, match="enable"):
        enable(non_ansi_session, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    assert non_ansi_session.values == before
    assert get_session() is None
    assert get_catalog() is None


def test_register_impl_refuses_a_non_ansi_session(non_ansi_session, tmp_path):
    set_catalog(SqliteCatalog(tmp_path / "c.sqlite"))

    def f(x: int) -> int:
        return x + 1

    with pytest.raises(AnsiModeRequired, match="register_impl"):
        register_impl(non_ansi_session, f, return_type="bigint", catalyst_sql="_udf_param_0 + 1")


@pytest.mark.parametrize(
    "result",
    [
        TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
        # Refused before javac runs: this source would not compile.
        TranspileResult(kind="java_udf", java_source="class Foo {", class_name="Foo"),
    ],
)
def test_hypothesis_check_fails_closed_without_ansi(non_ansi_session, result):
    ok, err = hypothesis_check(
        source_text="def f(x: int) -> int:\n    return x + 1\n",
        captures={},
        result=result,
        input_types=["bigint"],
        return_type="bigint",
        spark=non_ansi_session,
    )
    assert not ok
    assert "requires ANSI mode" in err


def test_worker_claims_nothing_without_ansi(non_ansi_session, tmp_path, caplog, monkeypatch):
    import ai_udf_transpile.worker as worker_mod

    monkeypatch.setattr(worker_mod, "_ansi_warned", False)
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
    assert not poll_once(cat, FakeBackend(), non_ansi_session)
    assert not poll_once(cat, FakeBackend(), non_ansi_session)
    # Still pending and unclaimed: a worker on an ANSI session can take it.
    assert cat.get("k").status == "pending"
    assert cat.claim("k", "fake")
    # Logged once, not on every poll.
    assert sum("ansi" in r.getMessage().lower() for r in caplog.records) == 1


def _stub_pyspark(monkeypatch, session):
    sql = types.ModuleType("pyspark.sql")

    class SparkSession:
        _instantiatedSession = None

        @staticmethod
        def getActiveSession():
            return session

    sql.SparkSession = SparkSession
    pkg = types.ModuleType("pyspark")
    pkg.sql = sql
    monkeypatch.setitem(sys.modules, "pyspark", pkg)
    monkeypatch.setitem(sys.modules, "pyspark.sql", sql)


def test_standalone_worker_refuses_an_active_non_ansi_session(
    non_ansi_session, tmp_path, monkeypatch, capsys
):
    from ai_udf_transpile import worker

    _stub_pyspark(monkeypatch, non_ansi_session)
    assert worker.main(["--sqlite-path", str(tmp_path / "c.sqlite"), "--once"]) == 2
    assert "requires ANSI mode" in capsys.readouterr().err


def test_prefill_refuses_a_non_ansi_session(non_ansi_session, tmp_path, sqlite_path, monkeypatch, capsys):
    from ai_udf_transpile import prefill

    (tmp_path / "job.py").write_text("x = 1\n")
    monkeypatch.setattr(prefill, "_spark_session", lambda master, confs: non_ansi_session)
    with pytest.raises(SystemExit) as exc:
        prefill.main([str(tmp_path / "job.py"), "--sqlite-path", sqlite_path, "--queue-only"])
    assert exc.value.code == 2
    assert "requires ANSI mode" in capsys.readouterr().err


@pytest.mark.spark
def test_enable_refuses_a_real_session_with_ansi_off(spark, sqlite_path):
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        with pytest.raises(AnsiModeRequired):
            enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    finally:
        spark.conf.set("spark.sql.ansi.enabled", "true")


@pytest.mark.spark
def test_hook_declines_once_ansi_is_turned_off(spark, sqlite_path):
    from pyspark.sql.functions import udf
    from pyspark.sql.types import LongType

    def plus_two(x: int) -> int:
        return x + 2

    catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        f = udf(plus_two, LongType())
        df = spark.createDataFrame([(1,)], ["x"])
        assert df.select(f("x")).collect()[0][0] == 3
        assert catalog.oldest_pending() is None
    finally:
        spark.conf.set("spark.sql.ansi.enabled", "true")


@pytest.mark.spark
def test_hook_itself_declines_without_ansi(spark, sqlite_path, monkeypatch):
    """Spark 4.3 skips transpilation itself with ANSI off; the hook does not rely on that."""
    import ai_udf_transpile.transpiler as transpiler_mod

    # The hook swallows exceptions, so record the call rather than raise.
    reached: list[bool] = []

    def past_the_check():
        reached.append(True)
        raise RuntimeError("past the ANSI check")

    catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    monkeypatch.setattr(transpiler_mod, "func_from_spark_stack", past_the_check)
    spark.conf.set("spark.sql.ansi.enabled", "false")
    try:
        out = transpiler_mod.get_transpiler_class()()._transpile_from_ast(None, None, None, ["x"], "bigint")
    finally:
        spark.conf.set("spark.sql.ansi.enabled", "true")
    assert out is None
    assert not reached
    assert catalog.oldest_pending() is None
