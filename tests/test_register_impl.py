# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

pytest.importorskip("pyspark")

from pyspark.sql.types import LongType
from pyspark.sql.udf import UserDefinedFunction

from ai_udf_transpile import enable, register_impl
from ai_udf_transpile.backends.fake import plus_one
from ai_udf_transpile.transpiler import get_catalog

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


def test_register_impl_failing_reconstruction_keeps_the_serving_rewrite(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    with pytest.raises(ValueError, match="reconstruction"):
        _register(spark, LAMBDA_CLOSING, verify=False)
    row = get_catalog().get(key)
    assert row.status == "success"
    assert row.catalyst_sql == "_udf_param_0 + 1"
    assert row.hypothesis_passed is True


def test_register_impl_refuses_a_row_in_flight(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    key = _register(spark, "_udf_param_0 + 1")
    cat = get_catalog()
    for status in ("running", "provisional"):
        cat._conn.execute("UPDATE cache SET status = ? WHERE udf_key = ?", (status, key))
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
    assert cat.reject(key, "alice", "no")
    with pytest.raises(ValueError, match="alice rejected"):
        _register(spark, "_udf_param_0 + 1")
    assert cat.get(key).status == "failed"
    # A different rewrite is a new candidate, as with any new payload.
    _register(spark, "1 + _udf_param_0")
    row = cat.get(key)
    assert row.status == "success" and row.catalyst_sql == "1 + _udf_param_0"
