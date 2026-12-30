# SPDX-License-Identifier: Apache-2.0
"""examples/_common.py: what every bench and demo asks of the catalog and the plan."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyspark")

from pyspark.sql.types import LongType, StringType  # noqa: E402
from pyspark.sql.udf import UserDefinedFunction  # noqa: E402

from ai_udf_transpile import conf, enable, register_impl  # noqa: E402
from ai_udf_transpile.backends.fake import plus_one  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import _common  # noqa: E402

pytestmark = pytest.mark.spark


def squeeze(text: str) -> str:
    return None if text is None else text.replace(" ", "")


def test_another_spark_versions_failed_row_does_not_end_the_wait(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set(_common.PY_TRANSPILERS_CONF, "ai")
    UserDefinedFunction(plus_one, LongType())
    with sqlite3.connect(sqlite_path) as conn:
        conn.execute("UPDATE cache SET udf_key = 'other', spark_version = '4.2.0', status = 'failed'")
    assert _common.session_row(plus_one) is None
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=True)
    assert _common.wait_transpiled(plus_one, LongType(), timeout=60).transpiled
    assert _common.wait_settled(plus_one, timeout=60)["status"] == "success"


def test_a_rewrite_spark_drops_at_plan_time_counts_as_python(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set(_common.PY_TRANSPILERS_CONF, "ai")
    conf.set_value(conf.PARTY_ON_STRINGS, "true")
    df = spark.createDataFrame([("a b",)], ["s"])
    for sql, dropped in (
        ("replace(_udf_param_0, ' ', '')", False),
        ("array_join(transform(split(_udf_param_0, ' ', -1), x -> x), '')", True),
    ):
        register_impl(spark, squeeze, kind="catalyst", catalyst_sql=sql, return_type=StringType())
        udf = UserDefinedFunction(squeeze, StringType())
        assert udf.transpiled
        assert _common.plans_python(df.select(udf("s"))) is dropped
