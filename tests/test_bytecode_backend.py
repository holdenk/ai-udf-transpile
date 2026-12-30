# SPDX-License-Identifier: Apache-2.0
"""Tests for the deterministic bytecode backend."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from review_helpers import job_for

from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.backends.bytecode import BytecodeBackend
from ai_udf_transpile.backends.fake import (
    both_positive,
    greet,
    is_none_branch,
    mod_bucket,
    plus_one,
    round_half,
    upper_useragent,
    weekday_of,
)
from ai_udf_transpile.sandbox import make_sandbox
from ai_udf_transpile.targets import TranspileJob

pytestmark = pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="requires Python 3.13 bytecode")


def _run(func, **kwargs) -> str:
    backend = BytecodeBackend()
    with make_sandbox(job_for(func, **kwargs)) as sandbox:
        return backend.run(job_for(func, **kwargs), sandbox).sql


def test_plus_one():
    assert _run(plus_one) == "(_udf_param_0 + 1)"


def test_is_none_branch():
    assert _run(is_none_branch) == ("CASE WHEN _udf_param_0 IS NULL THEN -1 ELSE _udf_param_0 END")


def test_greet():
    assert _run(greet, input_types=["string"], return_type="string") == "concat('hi ', _udf_param_0)"


def test_both_positive():
    assert _run(both_positive, return_type="boolean") == (
        "CASE WHEN (_udf_param_0 > 0) THEN (_udf_param_1 > 0) ELSE (_udf_param_0 > 0) END"
    )


def test_mod_bucket_floored():
    assert _run(mod_bucket) == (
        "((_udf_param_0 % _udf_param_1) + CASE WHEN "
        "(_udf_param_0 % _udf_param_1) <> 0 AND "
        "((_udf_param_0 < 0) <> (_udf_param_1 < 0)) "
        "THEN _udf_param_1 ELSE 0 END)"
    )


# --- precedence: every composed expression is parenthesised ---


def test_precedence_mul():
    def f(x: int, y: int) -> int:
        return (x + 1) * y

    assert _run(f) == "((_udf_param_0 + 1) * _udf_param_1)"


def test_precedence_sub():
    def f(x: int, y: int, z: int) -> int:
        return x - (y - z)

    assert _run(f) == "(_udf_param_0 - (_udf_param_1 - _udf_param_2))"


def test_precedence_unary():
    def f(x: int) -> int:
        return -(x + 1)

    assert _run(f) == "(- (_udf_param_0 + 1))"


def test_double_negation():
    def f(x: int) -> int:
        return -(-x)

    def const(x: int) -> int:
        return -(-5 if x else 3)

    assert _run(f) == "(- (- _udf_param_0))"
    # `--` starts a SQL comment.
    assert "(- -5)" in _run(const)


# --- join point: shared code after the jump is seen by both branches ---


def test_not_of_and():
    def f(a: bool, b: bool) -> bool:
        return not (a and b)

    sql = _run(f, input_types=["boolean", "boolean"], return_type="boolean")
    # The NOT appears in BOTH branch arms (the branch split happens before
    # UNARY_NOT), each as a null-safe CASE -- `not None` is True in Python,
    # and a bare NOT (NULL) would emit NULL.
    assert sql == (
        "CASE WHEN _udf_param_0 THEN "
        "CASE WHEN _udf_param_1 THEN false ELSE true END "
        "ELSE CASE WHEN _udf_param_0 THEN false ELSE true END END"
    )


def test_or():
    def f(a: bool, b: bool) -> bool:
        return a or b

    sql = _run(f, input_types=["boolean", "boolean"], return_type="boolean")
    assert "CASE WHEN" in sql


def test_is_not_none():
    def f(x: int) -> int:
        if x is not None:
            return x
        return 0

    assert _run(f) == "CASE WHEN _udf_param_0 IS NULL THEN 0 ELSE _udf_param_0 END"


def test_nested_if():
    def f(x: int, y: int) -> int:
        if x > 0:
            if y > 0:
                return 1
            return 2
        return 3

    sql = _run(f)
    assert sql.count("CASE WHEN") == 2
    assert "_udf_param_0 > 0" in sql and "_udf_param_1 > 0" in sql


def test_chained_compare():
    def f(x: int) -> bool:
        return 0 < x < 10

    sql = _run(f, return_type="boolean")
    assert "CASE WHEN" in sql
    assert "_udf_param_0" in sql


# --- null-safe equality ---


def test_eq_null_safe():
    def f(x: int) -> bool:
        return x == 0

    assert _run(f, return_type="boolean") == "(_udf_param_0 <=> 0)"


def test_neq_null_safe():
    def f(x: int) -> bool:
        return x != 0

    assert _run(f, return_type="boolean") == "(NOT (_udf_param_0 <=> 0))"


def test_truthiness_on_non_bool_operands():
    # `if x` on an int is a jump condition, not a boolean column: the SQL
    # must spell Python truthiness (None and 0 falsy) or fail analysis.
    def f(x: int) -> int:
        return 1 if x else 2

    assert _run(f) == ("CASE WHEN (_udf_param_0 IS NOT NULL AND _udf_param_0 <> 0) THEN 1 ELSE 2 END")


def test_and_on_ints_keeps_python_value_semantics():
    def f(x: int, y: int) -> int:
        return x and y

    sql = _run(f)
    assert sql == (
        "CASE WHEN (_udf_param_0 IS NOT NULL AND _udf_param_0 <> 0) THEN _udf_param_1 ELSE _udf_param_0 END"
    )


def test_not_null_is_true():
    def f(a: bool) -> bool:
        return not a

    assert _run(f, input_types=["boolean"], return_type="boolean") == (
        "CASE WHEN _udf_param_0 THEN false ELSE true END"
    )


def test_not_on_int_spells_truthiness():
    def f(x: int) -> bool:
        return not x

    assert _run(f, return_type="boolean") == (
        "CASE WHEN (_udf_param_0 IS NOT NULL AND _udf_param_0 <> 0) THEN false ELSE true END"
    )


def test_string_truthiness():
    def f(s: str, t: str) -> str:
        return s or t

    sql = _run(f, input_types=["string", "string"], return_type="string")
    assert sql == (
        "CASE WHEN (_udf_param_0 IS NOT NULL AND length(_udf_param_0) > 0) "
        "THEN _udf_param_0 ELSE _udf_param_1 END"
    )


def test_arithmetic_on_string_declined():
    def f(s: str, n: int) -> str:
        return s * n

    with pytest.raises(BackendDecline):
        _run(f, input_types=["string", "bigint"], return_type="string")


def test_string_plus_int_declined():
    # Python raises; concat would cast the int.
    def f(s: str, n: int) -> str:
        return s + n

    with pytest.raises(BackendDecline, match="string operand"):
        _run(f, input_types=["string", "bigint"], return_type="string")


def test_cross_kind_equality_declined():
    # Spark would coerce '5' = 5 to true; python says False. Not a rewrite.
    def f(s: str, n: int) -> bool:
        return s == n

    with pytest.raises(BackendDecline, match="comparison"):
        _run(f, input_types=["string", "bigint"], return_type="boolean")


def test_cross_kind_inequality_declined():
    def f(s: str, n: int) -> bool:
        return s != n

    with pytest.raises(BackendDecline, match="comparison"):
        _run(f, input_types=["string", "bigint"], return_type="boolean")


def test_bool_int_compare_declined():
    def f(a: bool, n: int) -> bool:
        return a == n

    with pytest.raises(BackendDecline, match="comparison"):
        _run(f, input_types=["boolean", "bigint"], return_type="boolean")


def test_null_folds_into_any_compare():
    def f(x: int) -> bool:
        return x == None  # noqa: E711  -- the exact shape the null fold covers

    assert _run(f, return_type="boolean") == "(_udf_param_0 <=> NULL)"


def test_infinite_float_const_emits_cast():
    def f(x: int) -> float:
        return x * 1e500

    assert _run(f, return_type="double") == "(_udf_param_0 * cast('Infinity' as double))"


def test_nan_float_const_emits_cast():
    # `float("nan")` in a body is a LOAD_GLOBAL decline, so exercise the
    # const renderer directly: a nan const must not become the bare
    # identifier `nan` (UNRESOLVED_COLUMN).
    from ai_udf_transpile.backends.bytecode import _Evaluator

    code = compile("def _f(): pass", "<t>", "exec")
    sql, kind = _Evaluator([], code, [])._const_sql(float("nan"))
    assert sql == "cast('NaN' as double)"
    assert kind == "float"


# --- doubles: NaN and literals (SPARK-58781, SPARK-59091) ---
#
# Spark orders NaN above +inf and calls NaN = NaN true; python says every NaN
# comparison but != is False. tests/test_bytecode_end_to_end.py runs these
# shapes through the differential gate, which now draws NaN on every run.


def test_double_ordering_guards_nan():
    def f(x: float) -> bool:
        return x > 0

    assert _run(f, input_types=["double"], return_type="boolean") == (
        "(NOT isnan(_udf_param_0) AND _udf_param_0 > 0)"
    )


def test_double_ordering_guards_each_nan_side():
    def f(x: float, y: float) -> bool:
        return x <= y

    assert _run(f, input_types=["double", "double"], return_type="boolean") == (
        "(NOT isnan(_udf_param_0) AND NOT isnan(_udf_param_1) AND _udf_param_0 <= _udf_param_1)"
    )


def test_double_equality_is_false_for_nan():
    def f(a: float, b: float) -> bool:
        return a == b

    assert _run(f, input_types=["double", "double"], return_type="boolean") == (
        "((_udf_param_0 <=> _udf_param_1) AND NOT isnan(_udf_param_0))"
    )


def test_double_inequality_is_true_for_nan():
    def f(a: float, b: float) -> bool:
        return a != b

    assert _run(f, input_types=["double", "double"], return_type="boolean") == (
        "((NOT (_udf_param_0 <=> _udf_param_1)) OR isnan(_udf_param_0))"
    )


@pytest.mark.parametrize(
    "body",
    ["n == x", "n / 1 < n", "x > 9007199254740993"],
)
def test_inexact_int_and_double_compare_declined(body):
    # Spark rounds the integer: 2^53 + 1 <=> 2^53 as a double is true there.
    job = job_for(plus_one)
    job.source_text = f"def f(n: int, x: float) -> bool:\n    return {body}\n"
    job.param_names, job.input_types = ["n", "x"], ["bigint", "double"]
    with pytest.raises(BackendDecline, match="inexact"):
        BytecodeBackend().run(job, make_sandbox(job).__enter__())


def test_true_division_is_a_double():
    def f(n: int) -> bool:
        return n / 2 > 1

    assert _run(f, return_type="boolean") == "(NOT isnan((_udf_param_0 / 2)) AND (_udf_param_0 / 2) > 1)"


def test_int_compares_stay_unguarded():
    def f(x: int) -> bool:
        return x > 0

    assert _run(f, return_type="boolean") == "(_udf_param_0 > 0)"


def test_float_const_is_a_double_literal():
    # A bare 0.1 is DECIMAL(1,1) in Spark: n * 0.1 would be 0.3 for n = 3,
    # where python gives 0.30000000000000004.
    def f(n: int) -> float:
        return n * 0.1

    assert _run(f, return_type="double") == "(_udf_param_0 * 0.1D)"


def test_int_compared_past_2_53_uses_the_exact_integer():
    # Spark rounds the bigint to double: 2^53 + 1 <=> 2^53.0D is true, and
    # python's 2**53 + 1 == 2.0**53 is False. The integer literal is exact.
    def eq(n: int) -> bool:
        return n == 9007199254740992.0

    def lt(n: int) -> bool:
        return n < 9223372036854775808.0

    assert _run(eq, return_type="boolean") == "(_udf_param_0 <=> 9007199254740992)"
    # 2^63 is past bigint: Spark reads it as DECIMAL(19,0), still exact.
    assert _run(lt, return_type="boolean") == "(_udf_param_0 < 9223372036854775808)"


def test_double_compared_past_2_53_keeps_the_double_literal():
    def eq(x: float) -> bool:
        return x == 9007199254740992.0

    def scale(n: int) -> float:
        return n * 9007199254740992.0

    assert _run(eq, input_types=["double"], return_type="boolean") == (
        "((_udf_param_0 <=> 9007199254740992.0D) AND NOT isnan(_udf_param_0))"
    )
    # Arithmetic is python float math: the literal stays a double.
    assert _run(scale, return_type="double") == "(_udf_param_0 * 9007199254740992.0D)"


def test_finite_double_literal_needs_no_guard():
    def f(x: float) -> float:
        return x if x > 0.0 else 0.0

    assert _run(f, input_types=["double"], return_type="double") == (
        "CASE WHEN (NOT isnan(_udf_param_0) AND _udf_param_0 > 0.0D) THEN _udf_param_0 ELSE 0.0D END"
    )


def test_double_arithmetic_carries_nan():
    # inf - inf is NaN: arithmetic over a double stays guarded.
    def f(x: float, y: float) -> bool:
        return x - y < 1

    sql = _run(f, input_types=["double", "double"], return_type="boolean")
    assert sql == "(NOT isnan((_udf_param_0 - _udf_param_1)) AND (_udf_param_0 - _udf_param_1) < 1)"


def test_double_truthiness_needs_no_guard():
    # bool(nan) is True and NaN <> 0 is true in Spark.
    def f(x: float) -> int:
        return 1 if x else 0

    sql = _run(f, input_types=["double"], return_type="bigint")
    assert "isnan" not in sql
    assert "_udf_param_0 IS NOT NULL AND _udf_param_0 <> 0" in sql


# --- declines ---


@pytest.mark.parametrize(
    "func,input_types,rtype,op",
    [
        (upper_useragent, ["string"], "string", "LOAD_ATTR"),
        (round_half, ["double"], "bigint", "LOAD_GLOBAL"),
        (weekday_of, ["timestamp"], "bigint", "LOAD_ATTR"),
    ],
)
def test_declined(func, input_types, rtype, op):
    with pytest.raises(BackendDecline, match=op):
        _run(func, input_types=input_types, return_type=rtype)


def test_floor_div_declined():
    def f(x: int, y: int) -> int:
        return x // y

    with pytest.raises(BackendDecline):
        _run(f)


def test_power_declined():
    def f(x: int, y: int) -> int:
        return x**y

    with pytest.raises(BackendDecline):
        _run(f)


def test_try_except_declined():
    src = "def f(x: int) -> int:\n    try:\n        return x + 1\n    except Exception:\n        return 0\n"
    job = TranspileJob(
        udf_key="k",
        source_text=src,
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        captures={},
    )
    with pytest.raises(BackendDecline, match="try/except"):
        BytecodeBackend().run(job, make_sandbox(job).__enter__())


def test_walker_crash_is_a_decline_not_an_error(monkeypatch):
    # An unexpected bytecode shape crashes the walk deterministically, so it
    # must surface as a decline (cooldown) -- not a retryable BackendError
    # burning the row's retries on the same crash.
    import ai_udf_transpile.backends.bytecode as bytecode_mod

    def boom(self, instructions):
        raise ValueError("unexpected instruction shape")

    monkeypatch.setattr(bytecode_mod._Evaluator, "evaluate", boom)
    job = job_for(plus_one)
    with pytest.raises(BackendDecline, match="bytecode walk failed: ValueError"):
        BytecodeBackend().run(job, make_sandbox(job).__enter__())


def test_backslash_string_declined():
    def f(s: str) -> str:
        return s + "\\n"

    with pytest.raises(BackendDecline, match="backslash"):
        _run(f, input_types=["string"], return_type="string")


def test_mixed_kind_branch_arms_convert():
    def f(x: int, s: str):
        if x:
            return s
        return 0

    sql = _run(f, input_types=["bigint", "string"], return_type="string")
    assert sql == ("CASE WHEN (_udf_param_0 IS NOT NULL AND _udf_param_0 <> 0) THEN _udf_param_1 ELSE 0 END")


def test_bool_or_string_join_is_mixed_but_convertible():
    def f(a: bool, s: str) -> str:
        return a or s

    # Mixed-kind joins that flow straight to RETURN convert: the CASE
    # returns whichever arm python would. (Consumption of a mixed join by
    # arithmetic cannot be pinned -- CPython duplicates the consumer into
    # both arms, so the join never reaches a BINARY_OP.)
    sql = _run(f, input_types=["boolean", "string"], return_type="string")
    assert sql == "CASE WHEN _udf_param_0 THEN _udf_param_0 ELSE _udf_param_1 END"


def test_parameterized_decimal_stays_numeric():
    def f(d) -> int:
        return 1 if d else 0

    sql = _run(f, input_types=["decimal(10,2)"], return_type="bigint")
    assert "_udf_param_0 IS NOT NULL AND _udf_param_0 <> 0" in sql


def test_off_313_declines_fail_closed(monkeypatch):
    import sys

    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    with pytest.raises(BackendDecline, match="3.13"):
        _run(plus_one)


def test_branch_explosion_declines_instead_of_hanging():
    # 30 sequential branches would be 2^30 tail walks without the budget.
    body = "def f(x: int) -> int:\n"
    for i in range(30):
        body += f"    if x > {i}:\n        pass\n"
    body += "    return x\n"
    job = TranspileJob(
        udf_key="k",
        source_text=body,
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        captures={},
    )
    with pytest.raises(BackendDecline, match="branch paths"):
        BytecodeBackend().run(job, make_sandbox(job).__enter__())


def test_long_jump_is_supported():
    # A jump over more than 255 code units carries an EXTENDED_ARG.
    body = " + ".join(["x"] * 200)
    job = job_for(plus_one)
    job.source_text = f"def f(x: int) -> int:\n    if x > 0:\n        return {body}\n    return 0\n"
    with make_sandbox(job) as sandbox:
        assert BytecodeBackend().run(job, sandbox).sql.endswith("ELSE 0 END")


def test_out_sql_written():
    backend = BytecodeBackend()
    job = job_for(plus_one)
    with make_sandbox(job) as sandbox:
        backend.run(job, sandbox)
        assert (Path(sandbox) / "OUT.sql").read_text().strip() == "(_udf_param_0 + 1)"
