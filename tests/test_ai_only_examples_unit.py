# SPDX-License-Identifier: Apache-2.0
"""AI-only examples and sample UDFs, no JVM: bytecode declines the AI-only
ones, and the fake backend has a SQL fixture for each. The SQL itself is
gate-verified in test_ai_only_examples.py."""

from __future__ import annotations

import pytest
from review_helpers import job_for

from ai_udf_transpile.backends import fake
from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.backends.bytecode import BytecodeBackend
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.sandbox import make_sandbox
from ai_udf_transpile.targets import KIND_CATALYST

# (name, input_types, return_type)
AI_ONLY = [
    ("title_case", ["string"], "string"),
    ("trim_whitespace", ["string"], "string"),
    ("snake_case", ["string"], "string"),
    ("lower_useragent", ["string"], "string"),
    ("pad_left5", ["string"], "string"),
    ("clean_phone", ["string"], "string"),
    ("extract_domain", ["string"], "string"),
    ("is_email", ["string"], "boolean"),
    ("count_vowels", ["string"], "bigint"),
    ("np_sqrt", ["double"], "double"),
    ("np_log", ["double"], "double"),
    ("np_clip", ["double", "double", "double"], "double"),
    ("np_exp", ["double"], "double"),
    ("math_floor", ["double"], "bigint"),
    ("math_ceil", ["double"], "bigint"),
    ("math_log10", ["double"], "double"),
    ("to_iso_date", ["timestamp"], "string"),
]

# Sample UDFs from Spark's tests, TPC-DS, UDFBench and common patterns.
# udfb_extract{year,month,day} have no fixture on purpose: int() over a
# free-form prefix has no faithful SQL, so the fake backend declines them.
SAMPLES = [
    ("spark_add_one", ["bigint"], "bigint"),
    ("spark_to_upper", ["string"], "string"),
    ("spark_to_lower", ["string"], "string"),
    ("spark_trunc", ["double"], "bigint"),
    ("spark_as_double", ["bigint"], "double"),
    ("spark_add_two", ["bigint"], "double"),
    ("spark_substr", ["string", "bigint", "bigint"], "string"),
    ("spark_strlen", ["string"], "bigint"),
    ("spark_len_plus", ["string", "bigint"], "bigint"),
    ("spark_str", ["bigint"], "string"),
    ("spark_eq", ["bigint", "bigint"], "boolean"),
    ("tpcds_zip5_mismatch", ["string", "string"], "boolean"),
    ("tpcds_safe_ratio", ["double", "double"], "double"),
    ("tpcds_sales_deviation", ["double", "double"], "double"),
    ("tpcds_in_quarter", ["bigint", "bigint", "bigint"], "boolean"),
    ("tpcds_day_sales", ["string", "double"], "double"),
    ("tpcds_below_threshold", ["double", "double"], "boolean"),
    ("tpcds_trunc30", ["string"], "string"),
    ("common_discount_price", ["double", "double"], "double"),
    ("common_pct_change", ["double", "double"], "double"),
    ("common_c2f", ["double"], "double"),
    ("common_url_decode", ["string"], "string"),
    ("common_full_name", ["string", "string"], "string"),
    ("common_round2", ["double"], "double"),
    ("common_is_adult", ["bigint"], "boolean"),
    ("udfb_extractfunder", ["string"], "string"),
    ("udfb_extractclass", ["string"], "string"),
    ("udfb_extractid", ["string"], "string"),
    ("udfb_converttoeuro", ["double", "string"], "double"),
]


def _func(name):
    if name.startswith("np_"):
        pytest.importorskip("numpy")
    return getattr(fake, name)


@pytest.mark.parametrize("name,itypes,rtype", AI_ONLY)
def test_bytecode_declines(name, itypes, rtype):
    job = job_for(_func(name), input_types=itypes, return_type=rtype)
    with pytest.raises(BackendDecline):
        with make_sandbox(job) as sandbox:
            BytecodeBackend().run(job, sandbox)


@pytest.mark.parametrize("name", [e[0] for e in AI_ONLY + SAMPLES])
def test_fixture_key_matches_its_function(name):
    assert fake.FIXTURES[canonical_source_from_func(getattr(fake, name))].kind == KIND_CATALYST
