# SPDX-License-Identifier: Apache-2.0
"""Mutation testing of the Hypothesis gate.

For each UDF: the correct rewrite must verify, and every mutant -- a
plausible wrong rewrite of the kind a backend actually produces -- must be
rejected. Each mutant here is killed by a *deterministic* explicit example
(a built-in edge value or a cross-param combination), not by a lucky random
draw, so these tests do not flake: if one starts passing, the example that
used to kill it was lost.

The integer-width and decimal cases also guard the other direction. The gate
used to hand narrow-int and decimal columns values they cannot hold, so a
*correct* rewrite of any int / smallint / tinyint / decimal UDF was rejected.
The float case does the same for float32 columns.

The cases after ``decimal_identity`` come from bugs found in Spark's own
Python UDF transpiler (SPARK-54783 and its subtasks): each is a semantic gap
between Python and Catalyst that a rewrite -- ours or Spark's -- falls into.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pyspark")

from ai_udf_transpile.targets import KIND_CATALYST, TranspileResult
from ai_udf_transpile.verify import hypothesis_check

pytestmark = pytest.mark.spark

P0, P1 = "_udf_param_0", "_udf_param_1"

# What Python's str.strip() removes (the prompt's btrim set).
_PY_WHITESPACE = (
    r"\u0009\u000a\u000b\u000c\u000d\u001c\u001d\u001e\u001f\u0020\u0085\u00a0\u1680"
    r"\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029"
    r"\u202f\u205f\u3000"
)

# (id, python source, input types, return type, correct sql, {mutant id: (sql, kill reason)}
#  [, hypothesis_check kwargs])
CASES = [
    (
        "floor_div",
        "def f(x: int) -> int:\n    return None if x is None else x // 2\n",
        ["bigint"],
        "bigint",
        f"CASE WHEN {P0} < 0 AND {P0} % 2 != 0 THEN {P0} DIV 2 - 1 ELSE {P0} DIV 2 END",
        {
            # Truncates toward zero: -7 // 2 is -4 in python, -3 here.
            "truncating_div": (f"{P0} DIV 2", "mismatch"),
        },
    ),
    (
        "coalesce",
        "def f(x: int, y: int) -> int:\n    return x if x is not None else y\n",
        ["bigint", "bigint"],
        "bigint",
        f"coalesce({P0}, {P1})",
        {
            # (None, n): python returns n.
            "drops_fallback": (P0, "mismatch"),
            # Cross-param combo (0, 1): python returns 0.
            "swapped_args": (f"coalesce({P1}, {P0})", "mismatch"),
        },
    ),
    (
        "strict_and",
        "def f(a: bool, b: bool) -> bool:\n"
        "    if a is None or b is None:\n"
        "        return None\n"
        "    return a and b\n",
        ["boolean", "boolean"],
        "boolean",
        f"CASE WHEN {P0} IS NULL OR {P1} IS NULL THEN NULL ELSE {P0} AND {P1} END",
        {
            # Three-valued logic: NULL AND FALSE is FALSE in SQL, None here.
            "sql_three_valued_and": (f"{P0} AND {P1}", "mismatch"),
        },
    ),
    (
        "int_plus_one_widened",
        "def f(x: int) -> int:\n    return None if x is None else x + 1\n",
        ["int"],
        "bigint",
        f"CAST({P0} AS BIGINT) + 1",
        {
            # int + 1 overflows under ANSI at 2^31 - 1; python's int does not.
            "int_overflow": (f"{P0} + 1", "sql raised"),
        },
    ),
    (
        "tinyint_double",
        "def f(x: int) -> int:\n    return None if x is None else x * 2\n",
        ["tinyint"],
        "int",
        f"CAST({P0} AS INT) * 2",
        {
            # tinyint * tinyint stays tinyint: overflows at the type's own edge
            # (127), which the gate only tries since it began adding each
            # narrow type's edges to the built-in examples.
            "tinyint_overflow": (f"{P0} * CAST(2 AS TINYINT)", "sql raised"),
        },
    ),
    (
        "smallint_negate",
        "def f(x: int) -> int:\n    return None if x is None else -x\n",
        ["smallint"],
        "int",
        f"-CAST({P0} AS INT)",
        {
            # -(-32768) does not fit smallint.
            "smallint_overflow": (f"-{P0}", "sql raised"),
        },
    ),
    (
        "decimal_bankers_round",
        "def f(x):\n"
        "    import decimal\n"
        "    if x is None:\n"
        "        return None\n"
        "    return x.quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_EVEN)\n",
        ["decimal(10,2)"],
        "decimal(10,0)",
        f"bround({P0}, 0)",
        {
            # HALF_UP: 2.5 -> 3, python -> 2. 2.5 is a built-in decimal example.
            "half_up_round": (f"round({P0}, 0)", "mismatch"),
            # floor agrees on 2.5 -> 2 and 0.5 -> 0; -0.5 -> -1 vs python 0.
            "floor": (f"floor({P0})", "mismatch"),
        },
    ),
    (
        "decimal_identity",
        "def f(x):\n    return x\n",
        ["decimal(38,18)"],
        "decimal(38,18)",
        P0,
        {
            # Rounds away the scale: 0.50 -> 1 (HALF_UP). At the column's edge
            # the rounded value no longer fits decimal(38,18), and the range
            # check may reject it before the comparison does: either is a kill.
            "drops_scale": (f"CAST({P0} AS DECIMAL(38,0))", "mismatch|does not fit"),
        },
    ),
    (
        # SPARK-58781 / SPARK-61913: Spark orders NaN above +inf.
        "nan_ordering",
        "def f(x: float) -> bool:\n    return None if x is None else x > 0\n",
        ["double"],
        "boolean",
        f"CASE WHEN isnan({P0}) THEN false ELSE {P0} > 0 END",
        {
            # NaN > 0 is true in Spark, False in python. NaN is a built-in.
            "spark_nan_order": (f"{P0} > 0", "mismatch"),
        },
    ),
    (
        # SPARK-59091 / SPARK-60819: == is never NULL in python, and NaN is
        # not equal to itself.
        "nan_equality",
        "def f(a: float, b: float) -> bool:\n    return a == b\n",
        ["double", "double"],
        "boolean",
        f"CASE WHEN isnan({P0}) OR isnan({P1}) THEN false ELSE {P0} <=> {P1} END",
        {
            # (NaN, NaN), a cross-param built-in: NaN <=> NaN is true in Spark.
            "null_safe_equal": (f"{P0} <=> {P1}", "mismatch"),
            # (None, 1.0): python False, SQL NULL.
            "sql_equal": (f"{P0} = {P1}", "mismatch"),
            # Right everywhere but (None, None), where python's None == None is
            # True: the all-NULL built-in row reaches it on every run, not only
            # when Hypothesis's own draw happens to be all-None.
            "none_eq_none": (
                f"CASE WHEN isnan({P0}) OR isnan({P1}) THEN false ELSE coalesce({P0} = {P1}, false) END",
                "mismatch",
            ),
        },
    ),
    (
        # SPARK-61913: python's max returns its first argument when either is NaN.
        "nan_max",
        "def f(a: float, b: float) -> float:\n    return max(a, b)\n",
        ["double", "double"],
        "double",
        f"CASE WHEN isnan({P0}) OR isnan({P1}) THEN {P0} ELSE greatest({P0}, {P1}) END",
        {
            # (1.0, NaN): python 1.0, greatest NaN.
            "greatest": (f"greatest({P0}, {P1})", "mismatch"),
        },
    ),
    (
        # SPARK-59089: a float column is float32, python computes in double.
        # The correct rewrite verifying also pins that python sees each
        # built-in as the column stores it (1e16 is not a float32).
        "float32_square",
        "def f(x: float) -> float:\n    return None if x is None else x * x\n",
        ["float"],
        "double",
        f"CAST({P0} AS DOUBLE) * CAST({P0} AS DOUBLE)",
        {
            # float * float rounds to 24 bits: 0.1f * 0.1f drifts from python.
            "float32_math": (f"{P0} * {P0}", "mismatch"),
        },
    ),
    (
        # A fractional SQL literal is DECIMAL: exact where python's float is not.
        "decimal_literal",
        "def f(x: int) -> float:\n    return None if x is None else x * 0.1\n",
        ["bigint"],
        "double",
        f"{P0} * 0.1D",
        {
            # 3 * 0.1: python 0.30000000000000004, DECIMAL 0.3.
            "decimal_math": (f"{P0} * 0.1", "mismatch"),
        },
    ),
    (
        # SPARK-61913: subexpression elimination evaluates a subexpression
        # repeated across AND operands on every row, ahead of the guard.
        "short_circuit_guard",
        "def f(x: int, y: int) -> bool:\n    return y != 0 and x / y > 1 and x / y < 5\n",
        ["bigint", "bigint"],
        "boolean",
        f"CASE WHEN {P1} <> 0 THEN CASE WHEN {P0} / {P1} > 1 THEN {P0} / {P1} < 5 ELSE false END "
        "ELSE false END",
        {
            # (n, 0), a cross-param built-in: python stops at y != 0, the
            # hoisted x / y raises DIVIDE_BY_ZERO.
            "hoisted_divide": (f"{P1} <> 0 AND {P0} / {P1} > 1 AND {P0} / {P1} < 5", "sql raised"),
        },
    ),
    (
        "strip",
        "def f(s: str) -> str:\n    return None if s is None else s.strip()\n",
        ["string"],
        "string",
        f"btrim({P0}, '{_PY_WHITESPACE}')",
        {
            # Spaces only: the tab / newline / NBSP built-in keeps its edges.
            "sql_trim": (f"trim({P0})", "mismatch"),
        },
        {"party_on_strings": True},
    ),
    (
        # SPARK-62816: repeat casts a bigint count to int, raising past int32
        # even where python returns ''. min() keeps python's string small.
        "repeat_count",
        "def f(s: str, n: int) -> str:\n    return s * min(n, 3)\n",
        ["string", "bigint"],
        "string",
        f"CASE WHEN {P1} <= 0 OR {P0} = '' THEN '' ELSE repeat({P0}, CAST(least({P1}, 3) AS INT)) END",
        {
            # (text, -2^63): python '', CAST_OVERFLOW here.
            "int32_count": (f"repeat({P0}, least({P1}, 3))", "sql raised"),
        },
        {"party_on_strings": True},
    ),
]


def _check(spark, source, sql, input_types, return_type, max_examples=30, **opts):
    return hypothesis_check(
        source_text=source,
        captures={},
        result=TranspileResult(kind=KIND_CATALYST, sql=sql),
        input_types=input_types,
        return_type=return_type,
        spark=spark,
        max_examples=max_examples,
        **opts,
    )


def _opts(case):
    return case[6] if len(case) > 6 else {}


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_correct_rewrite_verifies(spark, case):
    _, source, input_types, return_type, correct, _ = case[:6]
    ok, err = _check(spark, source, correct, input_types, return_type, **_opts(case))
    assert ok, err


MUTANTS = [
    pytest.param(case, mutant_id, sql, reason, id=f"{case[0]}-{mutant_id}")
    for case in CASES
    for mutant_id, (sql, reason) in case[5].items()
]


@pytest.mark.parametrize("case, mutant_id, sql, reason", MUTANTS)
def test_mutant_rejected(spark, case, mutant_id, sql, reason):
    _, source, input_types, return_type, _, _ = case[:6]
    # One random draw: the explicit examples (always run) must do the
    # killing, so a pass here never depends on what Hypothesis happened to draw.
    ok, err = _check(spark, source, sql, input_types, return_type, max_examples=1, **_opts(case))
    assert not ok, f"mutant {mutant_id} survived: {sql}"
    # `reason` is one expected substring, or several separated by "|".
    assert any(r in (err or "") for r in reason.split("|")), err
