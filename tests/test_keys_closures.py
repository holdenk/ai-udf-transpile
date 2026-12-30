# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
import enum
import inspect
import json
import textwrap

import pytest

from ai_udf_transpile.keys import (
    canonical_source,
    canonical_source_from_func,
    canonical_source_text,
    closure_fingerprint,
    extract_captures,
    free_names,
    udf_function_ast,
    udf_key,
)
from ai_udf_transpile.verify import load_python_udf


def _ast(func) -> ast.FunctionDef:
    return ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]


def test_offset_10_vs_20_are_different_keys():
    def make(offset: int):
        def add_offset(x: int) -> int:
            return x + offset

        return add_offset

    a = make(10)
    b = make(20)
    ast_a, ast_b = _ast(a), _ast(b)
    cap_a = extract_captures(a, ast_a, ["x"])
    cap_b = extract_captures(b, ast_b, ["x"])
    assert cap_a is not None and cap_b is not None
    assert cap_a != cap_b
    key_a = udf_key(
        canonical_source(ast_a),
        ["x"],
        ["bigint"],
        "bigint",
        "5.0.0",
        closure_fingerprint(cap_a),
    )
    key_b = udf_key(
        canonical_source(ast_b),
        ["x"],
        ["bigint"],
        "bigint",
        "5.0.0",
        closure_fingerprint(cap_b),
    )
    assert key_a != key_b


def test_same_offset_same_key():
    def make(offset: int):
        def add_offset(x: int) -> int:
            return x + offset

        return add_offset

    a = make(10)
    b = make(10)
    ast_a, ast_b = _ast(a), _ast(b)
    cap_a = extract_captures(a, ast_a, ["x"])
    cap_b = extract_captures(b, ast_b, ["x"])
    key_a = udf_key(canonical_source(ast_a), ["x"], ["bigint"], "bigint", "5.0.0", closure_fingerprint(cap_a))
    key_b = udf_key(canonical_source(ast_b), ["x"], ["bigint"], "bigint", "5.0.0", closure_fingerprint(cap_b))
    assert key_a == key_b


def test_closing_over_function_declines():
    def helper(x):
        return x

    def uses_helper(x: int) -> int:
        return helper(x)

    captured = extract_captures(uses_helper, _ast(uses_helper), ["x"])
    assert captured is None


def test_stdlib_module_is_allowed():
    import math

    def uses_math(x: float) -> float:
        return math.sin(x)

    captured = extract_captures(uses_math, _ast(uses_math), ["x"])
    assert captured is not None
    assert captured["math"]["__module__"] == "math"


def test_input_types_in_key():
    src = "def f(x: int) -> int:\n    return x"
    k1 = udf_key(src, ["x"], ["bigint"], "bigint", "5.0.0", "")
    k2 = udf_key(src, ["x"], ["bigint"], "int", "5.0.0", "")
    assert k1 != k2


def test_inner_lambda_parameter_does_not_shadow_outer_free_var():
    code = "def my_udf(x):\n    mapper = lambda a: a * 2\n    return mapper(x) + a\n"
    fn = ast.parse(code).body[0]
    assert free_names(fn) == {"a"}


def test_inner_function_parameter_does_not_shadow_outer_free_var():
    code = "def my_udf(x):\n    def helper(y):\n        return x + y + z\n    return helper(x)\n"
    fn = ast.parse(code).body[0]
    assert free_names(fn) == {"z"}


def test_walrus_in_helper_default_binds_in_enclosing_function():
    code = "def f(x):\n    def helper(a=(y := x)): return a\n    return y\n"
    fn = ast.parse(code).body[0]
    assert free_names(fn) == set()


def test_walrus_in_comprehension_binds_in_enclosing_function():
    code = "def f(x):\n    [y := i for i in [x]]\n    return y\n"
    fn = ast.parse(code).body[0]
    assert free_names(fn) == set()


def test_walrus_in_lambda_is_local_to_lambda():
    code = "def f(x): return (lambda: ((y := x), y)[1])()\n"
    fn = ast.parse(code).body[0]
    assert free_names(fn) == set()


def test_comprehension_targets_visible_to_later_generators_and_lambdas():
    code = "def f(x): return [g() for i in [x] for g in [lambda: j] for j in [i]]\n"
    fn = ast.parse(code).body[0]
    assert free_names(fn) == set()


class _Mode(str, enum.Enum):
    PROD = "prod"


@pytest.mark.parametrize(
    "value, stored",
    [
        (b"salt", {"__hex__": b"salt".hex()}),
        (("a", (1, b"x")), {"__tuple__": ["a", {"__tuple__": [1, {"__hex__": "78"}]}]}),
        (_Mode.PROD, None),  # str(MODE) is not "prod"
    ],
)
def test_captures_survive_storage_or_decline(value, stored):
    def f(x: int) -> str:
        return str(value) + str(x)

    captures = extract_captures(f, _ast(f), ["x"])
    if stored is None:
        assert captures is None
        return
    assert captures == {"value": stored}
    assert json.loads(json.dumps(captures)) == captures
    assert closure_fingerprint({"value": value}) == closure_fingerprint(captures)


def test_local_annotation_is_not_a_capture():
    fn = ast.parse("def f(x):\n    y: Optional[int] = x\n    return y\n").body[0]
    assert free_names(fn) == set()


def test_nonlocal_of_the_udfs_own_local_is_keyed():
    def total(x: int) -> int:
        t = 0

        def add(k):
            nonlocal t
            t += k

        add(x)
        return t

    assert extract_captures(total, _ast(total), ["x"]) == {}


def test_outer_rebinding_and_bound_receiver_decline():
    seen = 0

    def counts(x: int) -> int:
        nonlocal seen
        seen += x
        return seen

    def resets(x: int) -> int:
        global _SEED
        _SEED = x
        return _SEED

    class Adder:
        k = 1

        def add(self, x: int) -> int:
            return x + self.k

    assert extract_captures(counts, _ast(counts), ["x"]) is None
    assert extract_captures(resets, _ast(resets), ["x"]) is None
    assert extract_captures(Adder().add, _ast(Adder.add), ["x"]) is None


def test_nested_def_keeps_its_multiline_string():
    def text(x: int) -> str:
        return """a
            b"""

    # Spark hands over a parse of the dedented source.
    keyed = udf_function_ast(text, _ast(text))
    assert ast.literal_eval(keyed.body[0].value) == text(1)


def test_stored_source_keeps_its_key_when_rebuilt():
    source = 'def f(x):\n    """One.\n    \n    Two."""\n    return x'  # a blank line with spaces
    assert canonical_source_from_func(load_python_udf(source)) == canonical_source_text(source) == source
