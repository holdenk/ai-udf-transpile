# SPDX-License-Identifier: Apache-2.0
"""Serving honours the targets conf: a session is only served the kinds it asks for."""

from __future__ import annotations

import pytest

from ai_udf_transpile import conf
from ai_udf_transpile.catalog import CacheRow
from ai_udf_transpile.transpiler import _kind_unwanted


def _row(kind: str) -> CacheRow:
    return CacheRow(
        udf_key="k", status="success", target_kind=kind, catalyst_sql="x", impl_class="C", impl_source="s"
    )


@pytest.mark.parametrize(
    "targets, kind, unwanted",
    [
        ("catalyst,java_udf", "catalyst", False),
        ("java_udf", "catalyst", True),
        ("catalyst", "java_udf", True),
        # A gpu_kernel row is a java_udf for targets, as in the worker.
        ("java_udf", "gpu_kernel", False),
        ("catalyst", "gpu_kernel", True),
        # Rust out of targets routes to the +no-rust twin, not here.
        ("catalyst", "rust", False),
    ],
)
def test_kind_unwanted(targets, kind, unwanted):
    conf.set_value(conf.TARGETS, targets)
    assert _kind_unwanted(_row(kind), None) is unwanted


def test_rows_not_served_are_not_judged():
    conf.set_value(conf.TARGETS, "java_udf")
    assert not _kind_unwanted(None, None)
    assert not _kind_unwanted(CacheRow(udf_key="k", status="pending", target_kind="catalyst"), None)


@pytest.mark.spark
def test_session_pinned_to_java_is_not_served_a_catalyst_row(spark, sqlite_path):
    pytest.importorskip("pyspark")
    from pyspark.sql.types import LongType
    from pyspark.sql.udf import UserDefinedFunction

    from ai_udf_transpile import enable
    from ai_udf_transpile.backends.fake import FakeBackend, plus_one
    from ai_udf_transpile.worker import poll_once

    catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    UserDefinedFunction(plus_one, LongType())
    assert poll_once(catalog, FakeBackend(), spark)
    assert UserDefinedFunction(plus_one, LongType()).transpiled
    [(status, kind)] = catalog._conn.execute("SELECT status, target_kind FROM cache").fetchall()
    assert (status, kind) == ("success", "catalyst")

    conf.set_value(conf.TARGETS, "java_udf")
    assert not UserDefinedFunction(plus_one, LongType()).transpiled
    # requireApproval would park an unreviewed row on lookup; a session that
    # does not serve the row must leave it as it is.
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    assert not UserDefinedFunction(plus_one, LongType()).transpiled
    [(status, kind)] = catalog._conn.execute("SELECT status, target_kind FROM cache").fetchall()
    assert (status, kind) == ("success", "catalyst")

    conf.set_value(conf.REQUIRE_APPROVAL, "off")
    conf.set_value(conf.TARGETS, "catalyst,java_udf")
    assert UserDefinedFunction(plus_one, LongType()).transpiled
