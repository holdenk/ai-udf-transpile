# SPDX-License-Identifier: Apache-2.0
"""Tests for sample UDFs from Spark tests, TPC-DS, and common patterns."""

from __future__ import annotations

import pytest

from ai_udf_transpile.backends.fake import _SUBSTR_END, _SUBSTR_START, FakeBackend, canonical_source_from_func
from ai_udf_transpile.sandbox import make_sandbox
from ai_udf_transpile.targets import KIND_CATALYST, TranspileJob

# (name, func, input_types, return_type, expected_sql)
EXAMPLES = [
    # From apache/spark test_udf.py
    ("spark_add_one", ["bigint"], "bigint", "CASE WHEN _udf_param_0 IS NOT NULL THEN _udf_param_0 + 1 END"),
    ("spark_to_upper", ["string"], "string", "upper(_udf_param_0)"),
    ("spark_to_lower", ["string"], "string", "lower(_udf_param_0)"),
    ("spark_trunc", ["double"], "bigint", "cast(_udf_param_0 as bigint)"),
    ("spark_as_double", ["bigint"], "double", "cast(_udf_param_0 as double)"),
    # From TPC-DS modified queries
    (
        "tpcds_zip5_mismatch",
        ["string", "string"],
        "boolean",
        "substr(_udf_param_0, 1, 5) <> substr(_udf_param_1, 1, 5)",
    ),
    (
        "tpcds_safe_ratio",
        ["double", "double"],
        "double",
        "CASE WHEN _udf_param_1 > 0 THEN _udf_param_0 / _udf_param_1 END",
    ),
    (
        "tpcds_sales_deviation",
        ["double", "double"],
        "double",
        "CASE WHEN _udf_param_1 > 0 THEN abs(_udf_param_0 - _udf_param_1) / _udf_param_1 END",
    ),
    (
        "tpcds_in_quarter",
        ["bigint", "bigint", "bigint"],
        "boolean",
        "CASE WHEN _udf_param_0 IS NULL OR _udf_param_1 IS NULL OR _udf_param_2 IS NULL THEN NULL "
        "ELSE _udf_param_0 BETWEEN _udf_param_1 AND _udf_param_1 + _udf_param_2 END",
    ),
    # Common real-world patterns
    ("common_discount_price", ["double", "double"], "double", "_udf_param_0 * (1 - _udf_param_1 / 100.0)"),
    (
        "common_pct_change",
        ["double", "double"],
        "double",
        "CASE WHEN _udf_param_0 <> 0 THEN (_udf_param_1 - _udf_param_0) / _udf_param_0 * 100.0 END",
    ),
    ("common_c2f", ["double"], "double", "_udf_param_0 * 9.0 / 5.0 + 32.0"),
    ("common_url_decode", ["string"], "string", "replace(_udf_param_0, '%20', ' ')"),
    # More from apache/spark test_udf.py
    (
        "spark_add_two",
        ["bigint"],
        "double",
        "CASE WHEN _udf_param_0 IS NOT NULL THEN cast(_udf_param_0 + 2 as double) END",
    ),
    # Faithful s[start:end]: python clamps (NULL bound = default, negatives
    # from the end, out-of-range to the length); bare substr overflows.
    (
        "spark_substr",
        ["string", "bigint", "bigint"],
        "string",
        "CASE WHEN _udf_param_0 IS NULL THEN NULL "
        f"WHEN {_SUBSTR_END} <= {_SUBSTR_START} THEN '' "
        f"ELSE substr(_udf_param_0, {_SUBSTR_START} + 1, {_SUBSTR_END} - {_SUBSTR_START}) END",
    ),
    ("spark_strlen", ["string"], "bigint", "length(_udf_param_0)"),
    ("spark_len_plus", ["string", "bigint"], "bigint", "length(_udf_param_0) + _udf_param_1"),
    # str(None) is the string 'None', not NULL.
    (
        "spark_str",
        ["bigint"],
        "string",
        "CASE WHEN _udf_param_0 IS NULL THEN 'None' ELSE cast(_udf_param_0 as string) END",
    ),
    ("spark_eq", ["bigint", "bigint"], "boolean", "(_udf_param_0 <=> _udf_param_1)"),
    # More from TPC-DS modified queries
    (
        "tpcds_day_sales",
        ["string", "double"],
        "double",
        "CASE WHEN _udf_param_0 = 'Sunday' THEN _udf_param_1 END",
    ),
    (
        "tpcds_below_threshold",
        ["double", "double"],
        "boolean",
        "CASE WHEN isnan(_udf_param_1) THEN false "
        "WHEN _udf_param_1 > 0 THEN _udf_param_0 <= 0.1D * _udf_param_1 END",
    ),
    ("tpcds_trunc30", ["string"], "string", "substr(_udf_param_0, 1, 30)"),
    # More common real-world patterns
    ("common_full_name", ["string", "string"], "string", "_udf_param_0 || ' ' || _udf_param_1"),
    ("common_round2", ["double"], "double", "round(_udf_param_0, 2)"),
    ("common_is_adult", ["bigint"], "boolean", "_udf_param_0 >= 18"),
    # From UDFBench (VLDB 2025, Foufoulas et al.)
    # udfb_extract{year,month,day} have no fixture on purpose: int() over a
    # free-form prefix has no faithful SQL, so the fake backend declines them.
    ("udfb_extractfunder", ["string"], "string", "split_part(_udf_param_0, '::', 1)"),
    ("udfb_extractclass", ["string"], "string", "split_part(_udf_param_0, '::', 2)"),
    ("udfb_extractid", ["string"], "string", "split_part(_udf_param_0, '::', 3)"),
    (
        "udfb_converttoeuro",
        ["double", "string"],
        "double",
        "CASE _udf_param_1 "
        "WHEN 'EUR' THEN _udf_param_0 / 1.0 "
        "WHEN 'USD' THEN _udf_param_0 / 1.09 "
        "WHEN 'GBP' THEN _udf_param_0 / 0.85 "
        "WHEN 'CHF' THEN _udf_param_0 / 0.98 END",
    ),
]


def _func(name):
    from ai_udf_transpile.backends import fake as fake_mod

    return getattr(fake_mod, name)


def _job_for(func, input_types, return_type):
    src = canonical_source_from_func(func)
    params = list(func.__code__.co_varnames[: func.__code__.co_argcount])
    return TranspileJob(
        udf_key="k",
        source_text=src,
        param_names=params,
        input_types=input_types,
        input_categories=["numeric"] * len(params),
        return_type=return_type,
        captures={},
    )


@pytest.mark.parametrize("name,itype,rtype,sql", EXAMPLES)
def test_fake_backend_produces_expected_sql(name, itype, rtype, sql):
    func = _func(name)
    backend = FakeBackend()
    job = _job_for(func, itype, rtype)
    with make_sandbox(job) as sandbox:
        result = backend.run(job, sandbox)
    assert result.kind == KIND_CATALYST
    assert result.sql == sql
