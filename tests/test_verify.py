# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest

from ai_udf_transpile.verify import VerifyFailed, exec_udf_source, load_python_udf, rejected_rewrite


def test_import_inside_function():
    src = """
def uses_math(x: float) -> float:
    import math
    return math.sin(x)
"""
    ns = exec_udf_source(src)
    assert ns["uses_math"](0.0) == 0.0


def test_module_level_math_from_captures():
    src = """
def uses_math(x: float) -> float:
    return math.sin(x)
"""
    ns = exec_udf_source(src, captures={"math": {"__module__": "math"}})
    assert ns["uses_math"](0.0) == 0.0


def test_on_demand_allowlist_import():
    src = """
def uses_math(x: float) -> float:
    return math.cos(x)
"""
    fn = load_python_udf(src)
    assert fn(0.0) == 1.0


def test_unknown_name_is_name_error():
    src = """
def uses_missing(x: int) -> int:
    return definitely_not_a_module.foo(x)
"""
    fn = load_python_udf(src)
    with pytest.raises(NameError):
        fn(1)


def test_numeric_tolerance_does_not_fuzzy_match_strings():
    from ai_udf_transpile.verify import _within_tolerance

    assert _within_tolerance(1.0, 1.0 + 1e-8, 1e-6)
    assert not _within_tolerance(1.0, 1.0 + 1e-4, 1e-6)
    assert not _within_tolerance(1.0, 1.0 + 1e-8, 0.0)
    assert not _within_tolerance("a", "b", 10.0)
    assert not _within_tolerance(True, False, 10.0)


def test_out_of_contract_only_examples_do_not_verify(ansi_session):
    from ai_udf_transpile.targets import TranspileResult
    from ai_udf_transpile.verify import hypothesis_check

    ok, err = hypothesis_check(
        source_text="def out_of_range(x: int) -> int:\n    return 2**63\n",
        captures={},
        result=TranspileResult(kind="catalyst", sql="NULL"),
        input_types=["bigint"],
        return_type="bigint",
        spark=ansi_session,
        max_examples=5,
    )
    assert not ok
    assert "no signal" in (err or "")


def test_batched_sql_result_must_fit_return_type(monkeypatch, ansi_session):
    import ai_udf_transpile.verify as verify
    from ai_udf_transpile.targets import TranspileResult

    monkeypatch.setattr(
        verify,
        "_eval_sql_batch",
        lambda spark, sql, rows, input_types, native=False: [2**63 for _ in rows],
    )
    ok, err = verify.hypothesis_check(
        source_text="def max_long(x: int) -> int:\n    return 2**63 - 1\n",
        captures={},
        result=TranspileResult(kind="catalyst", sql="_udf_param_0"),
        input_types=["bigint"],
        return_type="bigint",
        spark=ansi_session,
        max_examples=1,
        tolerance=1.0,
    )
    assert not ok
    assert "does not fit" in (err or "")


def test_no_function_raises():
    with pytest.raises(VerifyFailed):
        load_python_udf("x = 1")


def test_lambda_placeholder_scan():
    from ai_udf_transpile.verify import lambda_captures_placeholder

    outside = "transform(sequence(_udf_param_0, _udf_param_1), x -> date_format(x, 'yyyy-MM-dd'))"
    inside = "transform(sequence(0, 1), i -> concat(i, _udf_param_0))"
    assert not lambda_captures_placeholder(outside)
    assert lambda_captures_placeholder(inside)
    assert not lambda_captures_placeholder("_udf_param_0 + 1")
    # A quoted arrow must not start a lambda, and a quoted placeholder inside
    # a lambda is text, not a column reference.
    assert not lambda_captures_placeholder("concat('->', _udf_param_0)")
    assert not lambda_captures_placeholder("transform(arr, x -> concat(x, '_udf_param_0'))")


def test_reflect_and_process_builder_rejected_without_spark():
    from ai_udf_transpile.targets import TranspileResult
    from ai_udf_transpile.verify import hypothesis_check

    ok, err = hypothesis_check(
        source_text="def f(x: int) -> int:\n    return x\n",
        captures={},
        result=TranspileResult(kind="catalyst", sql="reflect('java.lang.Math', 'abs', _udf_param_0)"),
        input_types=["bigint"],
        return_type="bigint",
        spark=None,
    )
    assert not ok
    assert "reflect" in (err or "")

    ok, err = hypothesis_check(
        source_text="def f(x: int) -> int:\n    return x\n",
        captures={},
        result=TranspileResult(kind="catalyst", sql="`reflect` /* not a comment trick */ (1)"),
        input_types=["bigint"],
        return_type="bigint",
        spark=None,
    )
    assert not ok
    assert "reflect" in (err or "")

    ok, err = hypothesis_check(
        source_text="def f(x: int) -> int:\n    return x\n",
        captures={},
        result=TranspileResult(
            kind="java_udf",
            java_source="class T { ProcessBuilder p; }",
            class_name="T",
        ),
        input_types=["bigint"],
        return_type="bigint",
        spark=None,
    )
    assert not ok
    assert "ProcessBuilder" in (err or "")

    # Valid Java allows whitespace/comments between tokens of a qualified
    # name (`Runtime . getRuntime()` compiles), which a literal-string match
    # would miss entirely.
    ok, err = hypothesis_check(
        source_text="def f(x: int) -> int:\n    return x\n",
        captures={},
        result=TranspileResult(
            kind="java_udf",
            java_source="class T { Object r = Runtime./* get it */getRuntime(); }",
            class_name="T",
        ),
        input_types=["bigint"],
        return_type="bigint",
        spark=None,
    )
    assert not ok
    assert "forbidden API" in (err or "")

    # try_reflect is reflect with the exception swallowed -- the same
    # arbitrary static call, and it exists in Spark 4.3.
    assert rejected_rewrite(
        TranspileResult(kind="catalyst", sql="try_reflect('java.lang.System', 'getenv', 'HOME')")
    )
    # A column or alias that merely contains the word is not a call.
    assert not rejected_rewrite(TranspileResult(kind="catalyst", sql="upper(reflect_col)"))

    # Files, sockets, TLS and the environment are reachable without naming
    # java.io or java.net; so is reflection without naming getMethod.
    for body in (
        'return System.getenv("HOME");',
        'return java.nio.file.Files.exists(java.nio.file.Path.of("/etc/passwd"));',
        "return java.nio.channels.SocketChannel.class;",
        "return javax.net.ssl.SSLContext.class;",
        'return x.getClass().getDeclaredMethod("m");',
        "return x.getClass().getClassLoader();",
    ):
        assert rejected_rewrite(
            TranspileResult(
                kind="java_udf",
                java_source=f"class T {{ Object call(Object x) throws Exception {{ {body} }} }}",
                class_name="T",
            )
        ), body
    # ...while the charset constants a string rewrite does need still pass.
    assert not rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source=(
                "class T { Object call(Object x) { return "
                "((String) x).getBytes(java.nio.charset.StandardCharsets.UTF_8).length; } }"
            ),
            class_name="T",
        )
    )

    # Plain whitespace around the dot evades a literal match just as well.
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source="class T { Object r = Runtime . getRuntime(); }",
            class_name="T",
        )
    )

    # A `//` or `/*` inside a string literal is not a comment: blanking from
    # it to end-of-line would let a real call later on the line sail through.
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source='class T { String s = "http://x"; Object r = Runtime.getRuntime(); }',
            class_name="T",
        )
    )
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source='class T { String s = "/*"; Object r = Runtime.getRuntime(); String t = "*/"; }',
            class_name="T",
        )
    )

    # javac ends line comments at CR as well as LF, and translates \uXXXX
    # escapes before lexing -- so a comment can end mid-line and the dot need
    # not appear literally in the source at all.
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source="class T { Object r = // sneaky\rRuntime.getRuntime();\n}",
            class_name="T",
        )
    )
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source="class T { Object r = // sneaky \\u000d Runtime.getRuntime();\n}",
            class_name="T",
        )
    )
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source="class T { Object r = Runtime\\u002egetRuntime(); }",
            class_name="T",
        )
    )
    assert rejected_rewrite(
        TranspileResult(
            kind="java_udf",
            java_source="class T { Object p = new \\u0050rocessBuilder(); }",
            class_name="T",
        )
    )

    # A mention inside a string or text block, with no real call in the code,
    # must not be a false-positive rejection either.
    assert (
        rejected_rewrite(
            TranspileResult(
                kind="java_udf",
                java_source='class T { String s = "Runtime.getRuntime is blocked"; }',
                class_name="T",
            )
        )
        is None
    )
    assert (
        rejected_rewrite(
            TranspileResult(
                kind="java_udf",
                java_source='class T { String s = """Runtime.getRuntime() // ProcessBuilder"""; }',
                class_name="T",
            )
        )
        is None
    )


def test_decimal_return_fits_only_after_rounding_to_the_scale():
    """Spark rounds to the scale (HALF_UP) before checking precision."""
    from decimal import Decimal

    from ai_udf_transpile.verify import _representable

    assert not _representable(Decimal("99999999.995"), "decimal(10,2)")  # rounds to 100000000.00
    assert _representable(Decimal("99999999.994"), "decimal(10,2)")
    assert _representable(Decimal("1.23456"), "decimal(10,2)")  # extra scale that rounds in range
    assert not _representable(Decimal("NaN"), "decimal(10,2)")
    assert not _representable(10**400, "decimal(38,18)")


def test_diagonal_combos_match_the_sorted_product_lazily():
    import itertools

    from ai_udf_transpile.verify import _diagonal_combos

    for sizes in ([], [1], [3], [2, 3], [4, 1, 3], [3, 3, 3, 2]):
        expected = sorted(itertools.product(*(range(n) for n in sizes)), key=lambda c: (sum(c), c))
        assert list(_diagonal_combos(sizes)) == expected
    assert list(_diagonal_combos([2, 0])) == []
    # Eight 11-value params: 214M combos, but taking the first few is instant.
    first = list(itertools.islice(_diagonal_combos([11] * 8), 160))
    assert len(first) == 160 and first[0] == (0,) * 8
