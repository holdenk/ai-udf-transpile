# SPDX-License-Identifier: Apache-2.0
"""Canonical source, literal/stdlib captures, and the cache key."""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import inspect
import json
import symtable
import sys
from types import FrameType, FunctionType, ModuleType
from typing import Any, Callable, Optional, cast

ALLOWED_LITERAL_TYPES = (int, float, bool, str, bytes, type(None))
# Not the builtins module's own attributes: a function's ``__name__`` is its module's global.
BUILTIN_NAMES = set(dir(builtins)) - {"__name__", "__doc__", "__package__", "__loader__", "__spec__"}


def canonical_source(function_ast: ast.AST) -> str:
    return ast.unparse(function_ast)


def canonical_source_text(src: str) -> str:
    tree = ast.parse(src.strip())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    return ast.unparse(fn)


def def_statement(func: Any) -> ast.FunctionDef:
    """The ``def`` of a live function, as it reads in its file.

    Never dedented: ``textwrap.dedent`` (and so Spark's own parse) also strips
    the lines inside a multi-line string, which changes the constant.
    """
    try:
        src = inspect.getsource(func)
        nested = src[:1].isspace()
        node = ast.parse("if 1:\n" + src if nested else src).body[0]
        if nested:
            node = cast(ast.If, node).body[0]
        # Any other name is the def around a lambda, or the one behind a wrapper.
        if isinstance(node, ast.FunctionDef) and node.name == func.__code__.co_name:
            return node
    except (AttributeError, OSError, SyntaxError, TypeError):
        pass
    raise ValueError("needs the source of a def statement (a lambda has no annotations to key)")


def canonical_source_from_func(func: Any) -> str:
    return canonical_source(def_statement(func))


def dotted_parts(node: Optional[ast.AST]) -> Optional[list[str]]:
    """``F.udf`` -> ``["F", "udf"]``; anything but a Name/Attribute chain -> None."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return parts[::-1]


def decorator_callee(decorator: ast.AST) -> ast.AST:
    """``@udf(LongType())`` and ``@udf`` both name ``udf``."""
    return decorator.func if isinstance(decorator, ast.Call) else decorator


def is_pyspark_udf_qualname(qualname: Optional[str]) -> bool:
    """``pyspark.sql.functions.udf`` and friends; never ``pandas_udf``."""
    return qualname is not None and qualname.startswith("pyspark.") and qualname.rsplit(".", 1)[-1] == "udf"


def strip_udf_decorators(
    function_ast: ast.FunctionDef,
    is_udf_decorator: Callable[[list[str]], bool],
) -> ast.FunctionDef:
    """Drop the PySpark ``@udf`` decorator(s) from a def, leaving the rest.

    ``@udf(returnType=...)`` hands Spark the undecorated function, but
    ``inspect.getsource`` still returns the decorator line, so without this
    the decorator is part of the canonical source and ``udf`` becomes a
    (non-stdlib, so uncacheable) capture: every decorated UDF declined. The
    decorator only says how Spark wraps the function, not what it computes.
    Returns the input node unchanged when there is nothing to drop, so keys
    of undecorated UDFs are unaffected. Never mutates the caller's node.
    """
    keep = []
    for decorator in function_ast.decorator_list:
        parts = dotted_parts(decorator_callee(decorator))
        if parts is not None and is_udf_decorator(parts):
            continue
        keep.append(decorator)
    if len(keep) == len(function_ast.decorator_list):
        return function_ast
    clone = copy.copy(function_ast)
    clone.decorator_list = keep
    return clone


def runtime_udf_decorator_check(func: Any) -> Callable[[list[str]], bool]:
    """``is_udf_decorator`` for a live function: resolve the name in its globals."""

    def check(parts: list[str]) -> bool:
        try:
            value = _resolve_name(func, parts[0])
        except (KeyError, ValueError):
            return False
        for attr in parts[1:]:
            value = getattr(value, attr, None)
            if value is None:
                return False
        module = getattr(value, "__module__", None) or ""
        name = getattr(value, "__name__", None) or ""
        return is_pyspark_udf_qualname(f"{module}.{name}")

    return check


def udf_function_ast(func: Any, function_ast: ast.FunctionDef) -> ast.FunctionDef:
    """The def node the cache keys: the function's own ``def`` (Spark's parse when its
    source cannot be read), minus a PySpark ``@udf`` decorator."""
    try:
        function_ast = def_statement(func)
    except ValueError:
        pass
    return strip_udf_decorators(function_ast, runtime_udf_decorator_check(func))


def _is_allowed_literal(value: Any) -> bool:
    # Exact types: a str Enum or np.float64 stored as its plain value behaves differently.
    if type(value) is tuple:
        return all(_is_allowed_literal(v) for v in value)
    return type(value) in ALLOWED_LITERAL_TYPES


def is_stdlib(module_name: str) -> bool:
    return module_name.split(".")[0] in sys.stdlib_module_names


def _stable(value: Any) -> Any:
    """A capture's JSON form, which ``verify._hydrate_captures`` decodes. Idempotent."""
    if isinstance(value, tuple):
        return {"__tuple__": [_stable(v) for v in value]}
    if isinstance(value, bytes):
        return {"__hex__": value.hex()}
    if isinstance(value, ModuleType):
        return {"__module__": value.__name__}
    return value


def capture_value(name: str, value: Any) -> dict[str, Any]:
    """What the global ``name`` adds to a UDF's captures; ValueError when it cannot be keyed.

    Allowed: literals (and tuples thereof), stdlib modules, and names that resolve
    to the matching builtin (nothing to capture).
    """
    if name in BUILTIN_NAMES and value is getattr(builtins, name):
        return {}
    if isinstance(value, ModuleType):
        if not is_stdlib(value.__name__):
            raise ValueError(f"captures non-stdlib module {value.__name__!r} as {name!r}")
    elif not _is_allowed_literal(value):
        raise ValueError(
            f"captures {name!r}, a {type(value).__name__} (only literals and stdlib modules key)"
        )
    return {name: _stable(value)}


def free_names(function_ast: ast.FunctionDef) -> set[str]:
    """Names the UDF body, defaults and decorators load from its closure/globals.

    Annotations are compile-time metadata, so a ``t: datetime`` annotation must
    not turn ``datetime`` into a capture. ValueError for a function that
    declares a ``global``, or a ``nonlocal`` of an enclosing function: a name
    it rebinds is not a constant.
    """
    function_ast = copy.deepcopy(function_ast)
    for node in ast.walk(function_ast):
        if isinstance(node, ast.Global):
            raise ValueError("uses global")
        if isinstance(node, ast.arg):
            node.annotation = None
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node.returns = None
        elif isinstance(node, ast.AnnAssign):
            node.annotation = ast.Constant(None)
    try:
        module = symtable.symtable(ast.unparse(function_ast), "<udf>", "exec")
    except SyntaxError as exc:  # no binding for nonlocal
        raise ValueError(str(exc)) from exc
    names: set[str] = set()
    tables: list[symtable.SymbolTable] = [module]
    while tables:
        table = tables.pop()
        # is_local too: symtable takes a function named "top" for the module scope.
        names.update(s.get_name() for s in table.get_symbols() if s.is_global() and not s.is_local())
        tables.extend(table.get_children())
    return names - {function_ast.name}


def _resolve_name(func: Any, name: str) -> Any:
    if isinstance(func, FunctionType) and func.__closure__ and func.__code__.co_freevars:
        for var, cell in zip(func.__code__.co_freevars, func.__closure__):
            if var == name:
                return cell.cell_contents
    globals_dict = getattr(func, "__globals__", None) or {}
    if name in globals_dict:
        return globals_dict[name]
    raise KeyError(name)


def extract_captures(
    func: Any,
    function_ast: ast.FunctionDef,
    public_params: list[str],
) -> Optional[dict[str, Any]]:
    """The UDF's captures in their stored form (``capture_value``), or None when it cannot be keyed."""
    if len(function_ast.args.args) != len(public_params):
        return None  # a bound receiver, whose state is not in the key
    captures: dict[str, Any] = {}
    try:
        for name in sorted(free_names(function_ast)):
            try:
                value = _resolve_name(func, name)
            except (KeyError, ValueError):
                if name in BUILTIN_NAMES:
                    continue
                return None
            captures.update(capture_value(name, value))
    except ValueError:
        return None
    return captures


def closure_fingerprint(captures: dict[str, Any]) -> str:
    if not captures:
        return ""
    payload = json.dumps(
        {k: _stable(v) for k, v in sorted(captures.items())},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def udf_key(
    source: str,
    params: list[str],
    input_types: list[str],
    return_type: str,
    spark_version: str,
    fingerprint: str,
) -> str:
    material = "\0".join(
        [
            source,
            ",".join(params),
            json.dumps(list(input_types), separators=(",", ":")),
            return_type,
            spark_version,
            fingerprint,
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def func_from_spark_stack() -> Optional[Any]:
    """Best-effort: Spark's ``_transpile_func`` holds ``func`` in a parent frame."""
    frame: Optional[FrameType] = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == "_transpile_func" and "func" in frame.f_locals:
            return frame.f_locals["func"]
        frame = frame.f_back
    return None
