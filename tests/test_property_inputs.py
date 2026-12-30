# SPDX-License-Identifier: Apache-2.0
"""Property tests of the verifier's own input generators (no JVM).

The differential gate is only as good as the inputs it feeds both sides.
An input the declared column type cannot hold is worse than useless: Spark
refuses to build the row, the gate reads that as "sql raised" while python
returned a value, and a *correct* rewrite is rejected. Every int / smallint
/ tinyint / decimal UDF used to fail that way. These tests pin the contract
"every generated or built-in input is a value the column can hold".
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ai_udf_transpile.verify import (
    _INT_INPUT_RANGES,
    _decimal_bound,
    _decimal_examples_for,
    _decimal_shape,
    _int_examples_for,
    _representable,
    _strategy_for,
)

INT_TYPES = sorted(_INT_INPUT_RANGES)


def _exact_at_scale(value: Decimal, scale: int) -> bool:
    with localcontext() as ctx:
        ctx.prec = 60  # decimal(38, s) is past the default 28-digit context
        return value == value.quantize(Decimal(f"1E-{scale}"))


DECIMAL_TYPES = ["decimal", "decimal(5,0)", "decimal(10,2)", "decimal(38,18)", "decimal(3,3)"]


@pytest.mark.parametrize("stype", INT_TYPES)
def test_integer_draws_fit_the_column(stype):
    lo, hi = _INT_INPUT_RANGES[stype]

    @settings(max_examples=300, database=None)
    @given(_strategy_for(stype))
    def prop(value):
        assert value is None or lo <= value <= hi

    prop()


@pytest.mark.parametrize("stype", INT_TYPES)
def test_integer_builtins_fit_and_cover_the_edges(stype):
    lo, hi = _INT_INPUT_RANGES[stype]
    examples = _int_examples_for(stype)
    assert all(lo <= n <= hi for n in examples)
    # The edges are where a rewrite's arithmetic overflows the input type
    # under ANSI while python's unbounded int does not.
    assert lo in examples and hi in examples
    # Sign and zero are always present: truncation vs flooring lives there.
    assert {0, 1, -1} <= set(examples)


def test_bigint_builtins_keep_the_float_precision_cliff():
    # (2^53, 2^53 + 1) is where int and float math diverge; narrowing the
    # integer examples must not drop it for the 64-bit type.
    assert {2**53, 2**53 + 1} <= set(_int_examples_for("bigint"))


@pytest.mark.parametrize(
    "spelling, shape",
    [
        ("decimal", (10, 0)),
        ("decimal(5)", (5, 0)),
        ("decimal(10,2)", (10, 2)),
        ("DECIMAL( 38 , 18 )", (38, 18)),
        ("decimal(39,0)", None),
        ("decimal(2,3)", None),
        ("decimalish", None),
    ],
)
def test_decimal_shape(spelling, shape):
    assert _decimal_shape(spelling) == shape


@pytest.mark.parametrize("stype", DECIMAL_TYPES)
def test_decimal_draws_are_exact_at_the_column_scale(stype):
    precision, scale = _decimal_shape(stype)
    bound = _decimal_bound(precision, scale)

    @settings(max_examples=200, database=None)
    @given(_strategy_for(stype))
    def prop(value):
        if value is None:
            return
        assert isinstance(value, Decimal)
        assert value.is_finite()
        assert value.copy_abs() <= bound
        # Exactly representable: no rounding between what python sees and
        # what the column stores.
        assert _exact_at_scale(value, scale)

    prop()


@pytest.mark.parametrize("stype", DECIMAL_TYPES)
def test_decimal_builtins_fit_and_include_the_extremes(stype):
    precision, scale = _decimal_shape(stype)
    bound = _decimal_bound(precision, scale)
    examples = _decimal_examples_for(stype)
    assert bound in examples and bound.copy_negate() in examples
    for d in examples:
        assert d.copy_abs() <= bound
        assert _exact_at_scale(d, scale)


def test_decimal_bound_is_exact_at_full_precision():
    assert str(_decimal_bound(38, 18)) == "9" * 20 + "." + "9" * 18
    assert _decimal_bound(10, 2) == Decimal("99999999.99")
    assert _decimal_bound(3, 3) == Decimal("0.999")


def test_decimal_builtins_carry_halves_only_where_the_scale_allows():
    # 2.5 is the banker's-rounding probe; it only exists with a fractional scale.
    assert Decimal("2.5") in _decimal_examples_for("decimal(10,2)")
    assert all(d == d.to_integral_value() for d in _decimal_examples_for("decimal(5,0)"))


@given(st.integers(min_value=-(2**70), max_value=2**70))
def test_representable_matches_the_integer_ranges(n):
    for stype, (lo, hi) in _INT_INPUT_RANGES.items():
        assert _representable(n, stype) == (lo <= n <= hi)


def test_representable_decimal_integer_digits():
    assert _representable(Decimal("99999999.99"), "decimal(10,2)")
    assert not _representable(Decimal("100000000"), "decimal(10,2)")
    assert not _representable(10**8, "decimal(10,2)")
    # Extra scale is rounded by Spark, not an overflow.
    assert _representable(Decimal("1.23456"), "decimal(10,2)")


def test_representable_ignores_bools_and_other_types():
    assert _representable(True, "tinyint")
    assert _representable("not a number", "int")
    assert _representable(1.5e300, "bigint")


class _AnsiSession:
    """Just enough session for hypothesis_check's ANSI check; SQL is stubbed."""

    class conf:
        @staticmethod
        def get(key):
            return "true"


def test_cross_param_examples_do_not_repeat_the_one_param_ones(monkeypatch):
    # The capped cross-param examples are where (hi, hi) overflow pairs and
    # partial-NULL rows live; a combo with fewer than two values is already a
    # one-param example and would only spend the cap.
    from ai_udf_transpile import verify
    from ai_udf_transpile.targets import KIND_CATALYST, TranspileResult

    seen: list[tuple] = []

    def record(spark, sql, rows, input_types, native=False):
        seen.extend(rows)
        return [row[0] for row in rows]  # the rewrite is right: every batch runs

    monkeypatch.setattr(verify, "_eval_sql_batch", record)
    src = "def first(a: int, b: int, c: int, d: int) -> int:\n    return a\n"
    ok, err = verify.hypothesis_check(
        source_text=src,
        captures={},
        result=TranspileResult(kind=KIND_CATALYST, sql="_udf_param_0"),
        input_types=["bigint"] * 4,
        return_type="bigint",
        spark=_AnsiSession(),
        max_examples=1,
    )
    assert ok, err
    explicit = seen[: verify._MAX_EXPLICIT_EXAMPLES]
    assert len(explicit) == verify._MAX_EXPLICIT_EXAMPLES
    assert len(explicit) == len(set(explicit)), "an example ran twice"


def _is_float32(value: float) -> bool:
    import math
    import struct

    if math.isnan(value):
        return True
    return struct.unpack("<f", struct.pack("<f", value))[0] == value


def test_double_builtins_carry_the_ieee_specials():
    # NaN ordering / equality (SPARK-58781, SPARK-59091, SPARK-61913), the
    # infinities, the signed zero, a subnormal, and the float32 / float64
    # precision cliffs.
    import math

    from ai_udf_transpile.verify import _double_examples_for

    examples = _double_examples_for("double")
    assert any(math.isnan(x) for x in examples)
    assert math.inf in examples and -math.inf in examples
    assert any(x == 0.0 and math.copysign(1.0, x) < 0 for x in examples)
    assert 5e-324 in examples and 0.1 in examples
    assert {2.0**53, 16777217.0} <= set(examples)


def test_float_builtins_are_what_a_float_column_stores():
    # A float column holds float32. Python must see the stored value, or a
    # correct rewrite of a float UDF mismatches on 1e16 (not a float32).
    import math

    from ai_udf_transpile.verify import _double_examples_for

    examples = _double_examples_for("float")
    assert all(_is_float32(x) for x in examples)
    assert any(math.isnan(x) for x in examples)
    assert math.inf in examples and -math.inf in examples
    assert 0.10000000149011612 in examples  # float32(0.1): the drift probe
    assert 16777217.0 not in examples  # rounds to 2^24 in float32
    assert len(examples) == len({repr(x) for x in examples}), "a float32 built-in repeats"


def test_float_draws_fit_the_column():
    @settings(max_examples=300, database=None)
    @given(_strategy_for("float"))
    def prop(value):
        assert value is None or _is_float32(value)

    prop()


def test_same_value_matches_nan_with_nan_and_nothing_else():
    from ai_udf_transpile.verify import _same_value, _within_tolerance

    nan = float("nan")
    assert _same_value(nan, float("nan"))
    assert _same_value([1.0, nan], [1.0, float("nan")])
    assert _same_value({"k": nan}, {"k": float("nan")})
    assert not _same_value(nan, 0.0)
    assert not _same_value(0.0, nan)
    assert not _same_value([nan], [0.0])
    assert _same_value(-0.0, 0.0)  # python ==: the sign of zero is not a value
    assert _same_value(True, 1)  # python == as before
    assert not _within_tolerance(nan, 1.0, 10.0)
    assert _within_tolerance(nan, float("nan"), 0.0)


def test_float_return_compares_what_the_column_stores():
    # A float return narrows both sides to float32: python's double 0.1 and
    # the rewrite's float 0.1f are the same stored answer.
    from ai_udf_transpile.verify import _as_returned

    assert _as_returned(0.1, "float") == _as_returned(0.10000000149011612, "float")
    assert _as_returned(0.1, "double") == 0.1
    assert _as_returned(1e39, "float") == float("inf")


def test_decimal_return_is_rounded_half_up_to_the_scale():
    from ai_udf_transpile.verify import _as_returned

    assert str(_as_returned(Decimal("0.125"), "decimal(22,2)")) == "0.13"
    assert str(_as_returned(Decimal("-0.375"), "decimal(22,2)")) == "-0.38"


def test_sampled_int_is_widened_for_a_double_column_only():
    from ai_udf_transpile.verify import _row_values

    row = _row_values((3, 3, True), ["double", "bigint", "double"])
    assert [type(v) for v in row.values()] == [float, int, bool]


@pytest.mark.parametrize(
    "sql, input_types, expected",
    [
        ("_udf_param_0 + 1", ["bigint"], "{0} + 1"),
        (
            "_udf_param_0 * _udf_param_0",
            ["double"],
            "CAST(_udf_param_0 AS DOUBLE) * CAST(_udf_param_0 AS DOUBLE)",
        ),
        # Only bigint and double are pinned; strings and narrow types are not.
        (
            "concat(_udf_param_0, _udf_param_1)",
            ["string", "bigint"],
            "concat(_udf_param_0, {1})",
        ),
        ("_udf_param_0 + 1", ["int"], "_udf_param_0 + 1"),
        # Inside a string literal or a quoted identifier it is text, not a placeholder.
        (
            "concat('_udf_param_0', _udf_param_0)",
            ["bigint"],
            "concat('_udf_param_0', {0})",
        ),
        ("'it''s _udf_param_0'", ["bigint"], "'it''s _udf_param_0'"),
        ("`_udf_param_0`", ["bigint"], "`_udf_param_0`"),
        # Whole tokens only: _udf_param_1 is not a prefix of _udf_param_10.
        (
            "_udf_param_10 + _udf_param_1",
            ["string", "bigint"] + ["string"] * 9,
            "_udf_param_10 + {1}",
        ),
        ("x_udf_param_0 + _udf_param_0x", ["bigint"], "x_udf_param_0 + _udf_param_0x"),
        # An apostrophe in a comment, or a raw literal's backslash, opens nothing.
        ("/* python's */ _udf_param_0 + 1", ["bigint"], "/* python's */ {0} + 1"),
        ("-- it's\n_udf_param_0 + 1", ["bigint"], "-- it's\n{0} + 1"),
        (r"length(r'\') + _udf_param_0", ["bigint"], r"length(r'\') + {0}"),
        # A placeholder past the declared arity stays as written.
        ("_udf_param_3", ["bigint"], "_udf_param_3"),
    ],
)
def test_pin_param_types(sql, input_types, expected):
    # `{N}` in expected is the bigint conversion of placeholder N.
    from ai_udf_transpile.verify import pin_param_types, pinned_param

    pins = [pinned_param(i, ["bigint"] * 2) for i in range(2)]
    assert pin_param_types(sql, input_types) == expected.format(*pins)


def test_every_param_null_is_an_explicit_example(monkeypatch):
    # python's None == None is True while SQL's NULL = NULL is NULL; the
    # one-param built-ins never set every param NULL at once.
    from ai_udf_transpile import verify
    from ai_udf_transpile.targets import KIND_CATALYST, TranspileResult

    seen: list[tuple] = []

    def record(spark, sql, rows, input_types, native=False):
        seen.extend(rows)
        return [True for _ in rows]

    monkeypatch.setattr(verify, "_eval_sql_batch", record)
    ok, err = verify.hypothesis_check(
        source_text="def same(a: int, b: int, c: float) -> bool:\n    return True\n",
        captures={},
        result=TranspileResult(kind=KIND_CATALYST, sql="true"),
        input_types=["bigint", "bigint", "double"],
        return_type="boolean",
        spark=_AnsiSession(),
        max_examples=1,
    )
    assert ok, err
    assert (None, None, None) in seen[: verify._MAX_EXPLICIT_EXAMPLES]


def test_too_large_for_a_row_counts_utf8_bytes(monkeypatch):
    from ai_udf_transpile import verify

    monkeypatch.setattr(verify, "_MAX_VALUE_BYTES", 8)
    assert verify._representable("x" * 7, "string")
    assert not verify._representable("x" * 8, "string")
    assert verify._representable("é" * 3, "string")  # 6 bytes
    assert not verify._representable("é" * 4, "string")  # 8 bytes, 4 chars
    assert not verify._representable(b"\0" * 8, "binary")
    assert verify._representable(12345678901, "bigint")


def _repeat_check(monkeypatch):
    """`s * min(n, 5)` against a rewrite that raises CAST_OVERFLOW exactly
    where the result passes _MAX_VALUE_BYTES, the way repeat() does past int32."""
    from ai_udf_transpile import verify
    from ai_udf_transpile.targets import KIND_CATALYST, TranspileResult

    def answer(args):
        s, n = args
        if s is None or n is None:
            return None  # python raises TypeError: anything goes
        value = s * min(n, 5)
        if len(value.encode("utf-8", "surrogatepass")) >= verify._MAX_VALUE_BYTES:
            raise ArithmeticError("[CAST_OVERFLOW] stand-in")
        return value

    def batch(spark, sql, rows, input_types, native=False):
        return [answer(args) for args in rows]

    def one(spark, sql, args, input_types, native=False):
        return answer(args)

    monkeypatch.setattr(verify, "_eval_sql_batch", batch)
    monkeypatch.setattr(verify, "_eval_sql", one)
    return verify.hypothesis_check(
        source_text="def rep(s: str, n: int) -> str:\n    return s * min(n, 5)\n",
        captures={},
        result=TranspileResult(kind=KIND_CATALYST, sql="repeat(_udf_param_0, least(_udf_param_1, 5))"),
        input_types=["string", "bigint"],
        return_type="string",
        spark=_AnsiSession(),
        max_examples=5,
        party_on_strings=True,
    )


def test_a_result_no_row_can_hold_is_out_of_contract(monkeypatch):
    # A python UDF cannot return a 2 GiB string, so a rewrite that raises
    # there (repeat's CAST_OVERFLOW) is not wrong. Shrunk to 4 bytes here.
    from ai_udf_transpile import verify

    monkeypatch.setattr(verify, "_MAX_VALUE_BYTES", 4)
    ok, err = _repeat_check(monkeypatch)
    assert ok, err


def test_a_raise_below_the_row_limit_is_still_rejected(monkeypatch):
    # The control: with the real limit, the same raises are on results a
    # python UDF does return, and the gate must reject them.
    from ai_udf_transpile import verify

    monkeypatch.setattr(verify, "_MAX_VALUE_BYTES", 4)
    monkeypatch.setattr(verify, "_too_large_for_a_row", lambda value: False)
    ok, err = _repeat_check(monkeypatch)
    assert not ok
    assert "sql raised" in err
