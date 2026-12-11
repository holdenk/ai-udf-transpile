# SPDX-License-Identifier: Apache-2.0
"""Input-category gate: conf restricts which UDFs are queued for transpilation."""

from __future__ import annotations

import pytest

pytest.importorskip("pyspark")

from pyspark.sql.types import LongType, StringType
from pyspark.sql.udf import UserDefinedFunction

from ai_udf_transpile import conf, enable
from ai_udf_transpile.backends.fake import greet, plus_one
from ai_udf_transpile.transpiler import get_catalog

pytestmark = pytest.mark.spark


# String inputs are refused by default: generated strings are weak evidence.
def test_default_gate_refuses_string(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    UserDefinedFunction(greet, StringType())
    assert get_catalog().count() == 0, "string-input UDF was queued with partyOnStrings off"
    UserDefinedFunction(plus_one, LongType())
    assert get_catalog().count() == 1


# partyOnStrings lets the default categories queue a string-input UDF.
def test_party_on_strings_allows_string(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.PARTY_ON_STRINGS, "true")
    UserDefinedFunction(greet, StringType())
    assert get_catalog().count() == 1


# The refusal names the flag, for the hook's debug log and prefill's report.
def test_inputs_refused_reasons():
    from ai_udf_transpile.transpiler import inputs_refused

    conf.set_value(conf.PARTY_ON_STRINGS, "false")
    assert inputs_refused(["numeric"], None) is None
    assert "partyOnStrings=true" in (inputs_refused(["numeric", "string"], None) or "")
    assert "not enabled" in (inputs_refused(["timestamp"], None) or "")
    conf.set_value(conf.PARTY_ON_STRINGS, "true")
    assert inputs_refused(["string"], None) is None


def test_numeric_only_gate_blocks_string(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.INPUT_CATEGORIES, "numeric")
    UserDefinedFunction(greet, StringType())
    assert get_catalog().count() == 0, "string-input UDF was queued despite numeric-only gate"
    UserDefinedFunction(plus_one, LongType())
    assert get_catalog().count() == 1


def test_numeric_string_gate_allows_both(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.INPUT_CATEGORIES, "numeric,string")
    conf.set_value(conf.PARTY_ON_STRINGS, "true")
    UserDefinedFunction(greet, StringType())
    UserDefinedFunction(plus_one, LongType())
    assert get_catalog().count() == 2


# The worker and register_impl verify string rows with partyOnStrings off too, so
# the reconstruction smoke test must still reconstruct them: a declined probe
# would report no opinion and the row would be promoted unchecked.
def test_smoke_test_reconstructs_string_rows_with_party_off(spark, sqlite_path):
    from ai_udf_transpile.targets import KIND_CATALYST, TranspileResult
    from ai_udf_transpile.verify import smoke_test_reconstruction

    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.PARTY_ON_STRINGS, "true")
    UserDefinedFunction(greet, StringType())  # queue the row under the hook's own key
    catalog = get_catalog()
    (key,) = catalog._conn.execute("SELECT udf_key FROM cache").fetchone()
    assert catalog.claim(key, "fake")
    bad = TranspileResult(kind=KIND_CATALYST, sql="concat('hi ', no_such_column)")
    catalog.mark_success(key, bad, "fake", visible=False)  # provisional, as the worker leaves it

    conf.set_value(conf.PARTY_ON_STRINGS, "false")
    err = smoke_test_reconstruction(
        spark,
        source_text=catalog.get(key).source_text,
        captures={},
        input_types=["string"],
        return_type="string",
        func=greet,
    )
    assert err and "fails plan analysis" in err, err
    # The probe's override is scoped: an ordinary query still gets the Python UDF.
    assert not UserDefinedFunction(greet, StringType()).transpiled
