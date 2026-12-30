# SPDX-License-Identifier: Apache-2.0
"""AI-only examples and sample UDFs, Spark half: the built-in static
transpiler declines the AI-only ones, and each fake SQL fixture matches its
Python under Hypothesis. The no-JVM half is test_ai_only_examples_unit.py."""

from __future__ import annotations

import pytest
from review_helpers import check_sql
from test_ai_only_examples_unit import AI_ONLY, SAMPLES, _func

pytest.importorskip("pyspark")

from pyspark.sql.udf import UserDefinedFunction

from ai_udf_transpile.backends.fake import FIXTURES
from ai_udf_transpile.keys import canonical_source_from_func

pytestmark = pytest.mark.spark

TRANSPILE_CONF = "spark.sql.experimental.optimizer.transpilePyUDFs"
PY_TRANSPLIERS_CONF = "spark.sql.experimental.optimizer.pyTranspilers"

# Fixtures the gate rejects, or passes only by luck:
#   title_case       initcap disagrees on word boundaries (apostrophes, emoji)
#   trim_whitespace  Python strip() handles more whitespace (e.g. \x1d) than Spark trim
#   np_log           log of <=0 diverges: numpy -inf/nan vs Spark NULL
#   np_exp           numpy vs Spark float precision mismatch
#   common_round2    round is half-up on the printed decimal: 1.005 gives 1.01, Python 1.0
WRONG = {"title_case", "trim_whitespace", "np_log", "np_exp", "common_round2"}

# Rows for UDFs that raise on almost every random string.
ROWS = {
    "udfb_extractclass": [["ec::h2020::777541"]],
    "udfb_extractid": [["ec::h2020::777541"]],
    "udfb_converttoeuro": [[100.0, currency] for currency in ("EUR", "USD", "GBP", "CHF")],
}


@pytest.mark.parametrize("name,itypes,rtype", AI_ONLY)
def test_static_transpiler_declines(spark, name, itypes, rtype):
    func = _func(name)
    spark.conf.set(TRANSPILE_CONF, "true")
    spark.conf.set(PY_TRANSPLIERS_CONF, "catalyst")
    try:
        udf = UserDefinedFunction(func, rtype)
        assert not udf.transpiled, f"static transpiler unexpectedly converted {name}"
    finally:
        spark.conf.set(TRANSPILE_CONF, "false")
        spark.conf.unset(PY_TRANSPLIERS_CONF)


@pytest.mark.parametrize("name,itypes,rtype", [e for e in AI_ONLY + SAMPLES if e[0] not in WRONG])
def test_ai_sql_matches_python(spark, name, itypes, rtype):
    func = _func(name)
    sql = FIXTURES[canonical_source_from_func(func)].sql
    # The fixture SQL was written against string contents, not just NULL.
    ok, err = check_sql(
        func, sql, spark, itypes, rtype, max_examples=50, party_on_strings=True, samples=ROWS.get(name)
    )
    assert ok, f"AI SQL for {name} failed Hypothesis: {err}"
