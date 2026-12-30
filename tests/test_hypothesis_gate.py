# SPDX-License-Identifier: Apache-2.0
"""Prove the Hypothesis differential gate actually catches wrong rewrites.

Every test here would be a silent correctness bug if the gate were vacuous,
so each negative test asserts a specific error string, not just ``not ok``.
"""

from __future__ import annotations

import re

import pytest

pytest.importorskip("pyspark")

from ai_udf_transpile.backends.fake import BACKWARDS_JAVA
from ai_udf_transpile.targets import KIND_CATALYST, KIND_JAVA_UDF, TranspileResult
from ai_udf_transpile.verify import _strategy_for, hypothesis_check, pin_param_types

pytestmark = pytest.mark.spark

PLUS_ONE = "def plus_one(x: int) -> int:\n    return x + 1\n"
IS_NONE_BRANCH = "def is_none_branch(x: int) -> int:\n    if x is None:\n        return -1\n    return x\n"
SAFE_TEN_DIV = "def safe_ten_div(x: int) -> int:\n    if x == 0:\n        return -1\n    return int(10 / x)\n"
BACKWARDS_PY = (
    "def backwards(name: str) -> str:\n    if name is None:\n        return None\n    return name[::-1]\n"
)
# Same shape as the real fixture but returns the input unchanged.
BACKWARDS_BAD_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class BackwardsBad implements UDF1<Object, Object> {
    @Override
    public Object call(Object s) {
        return s;
    }
}
"""


def _check(source, result, input_types, return_type, spark, max_examples=50, party_on_strings=False):
    return hypothesis_check(
        source_text=source,
        captures={},
        result=result,
        input_types=input_types,
        return_type=return_type,
        spark=spark,
        max_examples=max_examples,
        party_on_strings=party_on_strings,
    )


def _sql(sql: str) -> TranspileResult:
    return TranspileResult(kind=KIND_CATALYST, sql=sql)


def test_correct_sql_passes(spark, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="ai_udf_transpile.verify")
    ok, err = _check(PLUS_ONE, _sql("_udf_param_0 + 1"), ["bigint"], "bigint", spark)
    assert ok, err
    assert "hypothesis_check examples=" in caplog.text
    assert "seconds=" in caplog.text


def test_python_raise_sql_null_is_allowed(spark):
    # plus_one raises TypeError on None; SQL returns NULL. Policy: allowed.
    ok, err = _check(PLUS_ONE, _sql("_udf_param_0 + 1"), ["bigint"], "bigint", spark)
    assert ok, err


def test_tolerance_accepts_a_small_numeric_gap(spark):
    src = "def ident(x: float) -> float:\n    return x\n"
    near = _sql("_udf_param_0 + 1e-8")
    ok, err = _check(src, near, ["double"], "double", spark, max_examples=3)
    assert not ok
    assert "mismatch" in (err or "")
    ok, err = hypothesis_check(
        source_text=src,
        captures={},
        result=near,
        input_types=["double"],
        return_type="double",
        spark=spark,
        max_examples=3,
        tolerance=1e-6,
    )
    assert ok, err


def test_wrong_sql_rejected(spark):
    ok, err = _check(PLUS_ONE, _sql("_udf_param_0 + 2"), ["bigint"], "bigint", spark)
    assert not ok
    assert "mismatch" in (err or "")


def test_null_semantics_mismatch_rejected(spark):
    # SQL drops the None branch: python returns -1, SQL returns NULL.
    ok, err = _check(IS_NONE_BRANCH, _sql("_udf_param_0"), ["bigint"], "bigint", spark)
    assert not ok
    assert "mismatch" in (err or "")
    assert "None" in (err or "")


@pytest.mark.parametrize(
    "body, return_type, sql, expected",
    [
        # python sorts its list: the rewrite must not see it sorted.
        ("xs.sort()\n    return xs[0]", "string", "_udf_param_0[0]", False),
        ("n = len(xs)\n    xs.clear()\n    return n", "bigint", "size(_udf_param_0)", True),
    ],
)
def test_a_udf_that_mutates_its_argument(spark, body, return_type, sql, expected):
    ok, err = hypothesis_check(
        source_text=f"def f(xs):\n    {body}\n",
        captures={},
        result=_sql(sql),
        input_types=["array<string>"],
        return_type=return_type,
        spark=spark,
        max_examples=1,
        samples=[(["b", "a"],)],
    )
    assert ok is expected, err


@pytest.mark.parametrize(
    "source, sql, input_type, return_type",
    [
        # A DECIMAL literal is served as the double it is cast to.
        ("def f(x):\n    return 0.2\n", "0.2", "bigint", "double"),
        # A Decimal result is stored at the declared scale, HALF_UP.
        (
            "def f(x):\n    return None if x is None else x / 8\n",
            "CAST(_udf_param_0 / 8 AS DECIMAL(22,2))",
            "decimal(10,0)",
            "decimal(22,2)",
        ),
    ],
)
def test_the_served_cast_to_the_return_type_is_judged(spark, source, sql, input_type, return_type):
    ok, err = _check(source, _sql(sql), [input_type], return_type, spark)
    assert ok, err


def test_int_sample_of_a_float_param_is_widened(spark):
    ok, err = hypothesis_check(
        source_text="def f(x: float) -> float:\n    return x / 2\n",
        captures={},
        result=_sql("_udf_param_0 / 2"),
        input_types=["double"],
        return_type="double",
        spark=spark,
        samples=[(3,)],
    )
    assert ok, err


@pytest.mark.parametrize(
    "column, expected",
    [
        ("CAST(3 AS INT)", 1.5),
        ("3.0D", 1.5),
        ("true", 0.5),
        ("CAST(NULL AS DOUBLE)", None),
        ("1.5D", "raises"),
        ("9007199254740992.5BD", "raises"),  # integral as a double
    ],
)
def test_int_param_never_truncates_its_column(spark, column, expected):
    df = (
        spark.range(1)
        .selectExpr(f"{column} AS _udf_param_0")
        .selectExpr(pin_param_types("_udf_param_0 / 2", ["bigint"]))
    )
    if expected == "raises":
        with pytest.raises(Exception, match="non-integral value for an int parameter"):
            df.collect()
    else:
        assert df.collect()[0][0] == expected


IN_RANGE = (
    "def in_range(x: int, lo: int, hi: int) -> bool:\n"
    "    if x is None or lo is None or hi is None:\n"
    "        return None\n"
    "    return lo <= x <= hi\n"
)
IN_QUARTER = (
    "def tpcds_in_quarter(moy: int, start_moy: int, span: int) -> bool:\n"
    "    if moy is None or start_moy is None or span is None:\n"
    "        return None\n"
    "    return start_moy <= moy <= start_moy + span\n"
)


def test_partial_null_three_valued_logic_rejected(spark):
    # x=0, lo=1, hi=NULL: python returns None, SQL's false AND NULL is false.
    # Random draws rarely land there, so max_examples=1 leaves it to the
    # built-in cross-param examples.
    sql = _sql("_udf_param_1 <= _udf_param_0 AND _udf_param_0 <= _udf_param_2")
    ok, err = _check(IN_RANGE, sql, ["bigint"] * 3, "boolean", spark, max_examples=1)
    assert not ok
    assert "mismatch" in (err or "")


def test_bigint_add_overflow_in_a_comparison_rejected(spark):
    # The NULL-guarded rewrite still computes start_moy + span in bigint:
    # (MAX, MAX, MAX) is True in python, but the ANSI add raises.
    sql = _sql(
        "CASE WHEN _udf_param_0 IS NULL OR _udf_param_1 IS NULL OR _udf_param_2 IS NULL THEN NULL "
        "ELSE _udf_param_0 BETWEEN _udf_param_1 AND _udf_param_1 + _udf_param_2 END"
    )
    ok, err = _check(IN_QUARTER, sql, ["bigint"] * 3, "boolean", spark, max_examples=1)
    assert not ok
    assert "sql raised" in (err or "")


def test_sql_raise_python_return_rejected(spark):
    # ANSI divide-by-zero raises where the Python UDF returns -1.
    ok, err = _check(SAFE_TEN_DIV, _sql("10 DIV _udf_param_0"), ["bigint"], "bigint", spark, 100)
    assert not ok
    assert "sql raised" in (err or "")


def test_matching_null_and_divide_passes(spark):
    ok, err = _check(
        SAFE_TEN_DIV,
        _sql(
            "CASE WHEN _udf_param_0 IS NULL THEN NULL "
            "WHEN _udf_param_0 = 0 THEN -1 ELSE 10 DIV _udf_param_0 END"
        ),
        ["bigint"],
        "bigint",
        spark,
        100,
    )
    assert ok, err


def test_java_udf_correct_passes(spark):
    ok, err = _check(
        BACKWARDS_PY,
        TranspileResult(kind=KIND_JAVA_UDF, java_source=BACKWARDS_JAVA, class_name="ai_udf.Backwards"),
        ["string"],
        "string",
        spark,
        party_on_strings=True,
    )
    assert ok, err


# Identity is not a reversal. Random text is drawn with or without
# partyOnStrings, so string content disagrees either way, with no samples.
@pytest.mark.parametrize("party_on_strings", [False, True])
def test_string_contents_drawn_with_or_without_party(spark, party_on_strings):
    ok, err = _check(
        BACKWARDS_PY,
        _sql("_udf_param_0"),
        ["string"],
        "string",
        spark,
        max_examples=20,
        party_on_strings=party_on_strings,
    )
    assert not ok
    assert "mismatch" in (err or "")


def test_java_udf_wrong_impl_rejected(spark):
    ok, err = _check(
        BACKWARDS_PY,
        TranspileResult(
            kind=KIND_JAVA_UDF,
            java_source=BACKWARDS_BAD_JAVA,
            class_name="ai_udf.BackwardsBad",
        ),
        ["string"],
        "string",
        spark,
        party_on_strings=True,
    )
    assert not ok
    assert "mismatch" in (err or "")


def test_java_udf_verify_requires_spark():
    ok, err = hypothesis_check(
        source_text=BACKWARDS_PY,
        captures={},
        result=TranspileResult(kind=KIND_JAVA_UDF, java_source=BACKWARDS_JAVA, class_name="ai_udf.Backwards"),
        input_types=["string"],
        return_type="string",
        spark=None,
    )
    assert not ok
    assert "requires Spark" in (err or "")


def test_strategies_generate_null_zero_and_text():
    from hypothesis import find

    # find() raises NoSuchExample if the value cannot be generated.
    assert find(_strategy_for("string"), lambda v: v is None) is None
    assert find(_strategy_for("string"), lambda v: isinstance(v, str) and len(v) > 3)
    assert find(_strategy_for("bigint"), lambda v: v == 0) == 0
    assert find(_strategy_for("boolean"), lambda v: v is False) is False


def _check_evidence(sql, samples, spark, **kwargs):
    return hypothesis_check(
        source_text=BACKWARDS_PY,
        captures={},
        result=_sql(sql),
        input_types=["string"],
        return_type="string",
        spark=spark,
        max_examples=1,
        samples=samples,
        **kwargs,
    )


JSON_PLAN_PY = (
    "import json\n"
    "def plan(payload: str) -> str:\n"
    '    v = json.loads(payload)["plan"]\n'
    "    return None if v is None else str(v)\n"
)
JSON_PLAN_BAD_SQL = "get_json_object(_udf_param_0, '$.plan')"
QUERY_UTM_PY = (
    "def utm_source(qs: str) -> str:\n"
    '    return dict(kv.split("=") for kv in qs.split("&")).get("utm_source")\n'
)
QUERY_UTM_BAD_SQL = "regexp_extract(_udf_param_0, 'utm_source=([^&]*)', 1)"
JSON_SAMPLES = [('{"plan": "pro", "seats": 3}',), ('{"plan": "free"}',)]
QUERY_SAMPLES = [("utm_source=google&utm_medium=cpc",), ("utm_medium=email&utm_source=news",)]


def _check_structured(source, sql, return_type, samples, spark, **kwargs):
    return hypothesis_check(
        source_text=source,
        captures={},
        result=_sql(sql),
        input_types=["string"],
        return_type=return_type,
        spark=spark,
        samples=samples,
        **kwargs,
    )


# min_string_evidence rejects a string UDF compared on too few non-NULL string
# rows: one random draw and no samples is at most one row.
def test_min_string_evidence_rejects_without_samples(spark):
    ok, err = _check_evidence("reverse(_udf_param_0)", None, spark)
    assert ok, err
    ok, err = _check_evidence("reverse(_udf_param_0)", None, spark, min_string_evidence=3)
    assert not ok
    assert re.search(r"string parameter 0 was compared on [01] rows", err or ""), err
    assert "at least 3" in (err or "")


# min_string_evidence passes once enough sampled rows are compared.
def test_min_string_evidence_passes_with_enough_samples(spark):
    samples = [("abc",), ("hello",), ("x y",)]
    ok, err = _check_evidence("reverse(_udf_param_0)", samples, spark, min_string_evidence=3)
    assert ok, err


# A real mismatch is reported ahead of the evidence message.
def test_mismatch_wins_over_min_string_evidence(spark):
    ok, err = _check_evidence("_udf_param_0", [("abc",)], spark, min_string_evidence=5)
    assert not ok
    assert "mismatch on" in (err or "")


# Random JSON draws expose a wrong get_json_object rewrite that same-shape samples never do.
def test_wrong_json_rewrite_rejected_by_structured_draws(spark):
    ok, err = _check_structured(JSON_PLAN_PY, JSON_PLAN_BAD_SQL, "string", JSON_SAMPLES, spark)
    assert not ok
    assert "mismatch on" in (err or "")


# With structured_strings off the same wrong JSON rewrite passes: random text
# is never a JSON object with a "plan" key, so Python raises on every draw.
# (No query-string twin: random text like "=" makes the parser return None
# where regexp_extract returns '', so random draws alone sometimes catch it.)
def test_wrong_json_rewrite_passes_without_structured_draws(spark):
    ok, err = _check_structured(
        JSON_PLAN_PY, JSON_PLAN_BAD_SQL, "string", JSON_SAMPLES, spark, structured_strings=False
    )
    assert ok, err


# Random query-string draws expose a wrong regexp rewrite that same-shape samples never do.
def test_wrong_query_rewrite_rejected_by_structured_draws(spark):
    ok, err = _check_structured(QUERY_UTM_PY, QUERY_UTM_BAD_SQL, "string", QUERY_SAMPLES, spark)
    assert not ok
    assert "mismatch on" in (err or "")


# A correct query-string rewrite still verifies with structured draws on.
def test_correct_query_rewrite_verifies_with_structured_draws(spark):
    ok, err = _check_structured(
        'def has_utm(qs: str) -> bool:\n    return None if qs is None else "utm_source=" in qs\n',
        "contains(_udf_param_0, 'utm_source=')",
        "boolean",
        QUERY_SAMPLES,
        spark,
    )
    assert ok, err


# An explicit format with no samples generates JSON, so a wrong key-count rewrite is rejected.
def test_explicit_json_format_without_samples_rejects_wrong_rewrite(spark):
    source = (
        "import json\ndef size(p: str) -> str:\n    return None if p is None else str(len(json.loads(p)))\n"
    )
    sql = "CASE WHEN _udf_param_0 IS NULL THEN NULL ELSE '0' END"
    ok, err = _check_structured(source, sql, "string", None, spark)
    assert ok, err
    ok, err = _check_structured(source, sql, "string", None, spark, string_formats={0: "json"})
    assert not ok
    assert "mismatch on" in (err or "")


# An unknown name in string_formats is returned as an error, not raised.
def test_unknown_string_format_returns_error(spark):
    ok, err = _check_structured(
        BACKWARDS_PY, "reverse(_udf_param_0)", "string", None, spark, string_formats={0: "yaml"}
    )
    assert not ok
    assert "unknown string format: yaml" in (err or "")


# A json annotation in the catalog makes the worker's verification generate JSON with no samples.
def test_catalog_annotation_drives_generation_without_samples(spark, tmp_path):
    from ai_udf_transpile.catalog.sqlite import SqliteCatalog
    from ai_udf_transpile.worker import process_row

    source = (
        "import json\ndef size(p: str) -> str:\n    return None if p is None else str(len(json.loads(p)))\n"
    )
    sql = "CASE WHEN _udf_param_0 IS NULL THEN NULL ELSE '0' END"

    class WrongBackend:
        name = "stub"

        def run(self, job, sandbox):
            return _sql(sql)

    def verdict(annotate_json):
        catalog = SqliteCatalog(tmp_path / f"{annotate_json}.sqlite")
        catalog.insert_pending(
            udf_key="k",
            source_text=source,
            param_names=["p"],
            input_types=["string"],
            input_categories=["string"],
            return_type="string",
            spark_version="test",
            closure_fingerprint="",
            captures={},
        )
        if annotate_json:
            catalog.set_string_format("k", 0, "json")
        verdicts = []

        def verify(**kwargs):
            # The worker always runs the built-in strings, and '{"a": 1}' alone
            # catches this rewrite; drop them to isolate the annotation's effect.
            verdicts.append(hypothesis_check(**{**kwargs, "party_on_strings": False}))
            return verdicts[-1]

        assert catalog.claim("k", "stub")
        process_row(catalog, catalog.get("k"), WrongBackend(), spark=spark, verify_fn=verify)
        catalog.close()
        return verdicts[0]

    ok, err = verdict(False)
    assert ok, err
    ok, err = verdict(True)
    assert not ok
    assert "mismatch on" in (err or "")
