# SPDX-License-Identifier: Apache-2.0
"""Canonical source, literal/stdlib captures, and the cache key."""

from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import inspect
import json
import sys
import textwrap
from types import FrameType, FunctionType, ModuleType
from typing import Any, Callable, Optional

ALLOWED_LITERAL_TYPES = (int, float, bool, str, bytes, type(None))
BUILTIN_NAMES = set(dir(builtins))


def canonical_source(function_ast: ast.AST) -> str:
    return ast.unparse(function_ast)


def canonical_source_text(src: str) -> str:
    tree = ast.parse(textwrap.dedent(src).strip())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    return ast.unparse(fn)


def canonical_source_from_func(func: Any) -> str:
    src = textwrap.dedent(inspect.getsource(func))
    return canonical_source_text(src)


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
    """The def node the cache keys: Spark's parse, minus a PySpark ``@udf`` decorator."""
    if func is None:
        return function_ast
    return strip_udf_decorators(function_ast, runtime_udf_decorator_check(func))


def _is_allowed_literal(value: Any) -> bool:
    if isinstance(value, ALLOWED_LITERAL_TYPES):
        return True
    if isinstance(value, tuple):
        return all(_is_allowed_literal(v) for v in value)
    return False


def _is_stdlib_module(mod: ModuleType) -> bool:
    name = (getattr(mod, "__name__", "") or "").split(".")[0]
    stdlib: frozenset[str] = getattr(sys, "stdlib_module_names", frozenset())
    return bool(name) and name in stdlib


def _stable(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_stable(v) for v in value]
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    if isinstance(value, ModuleType):
        return {"__module__": value.__name__}
    return value


def _collect_scope_stores(stmts: list[ast.stmt]) -> set[str]:
    bound: set[str] = set()
    stack: list[ast.AST] = list(stmts)
    while stack:
        curr = stack.pop()
        if isinstance(curr, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(curr.name)
            kw_defs = [k for k in curr.args.kw_defaults if k is not None]
            for d in curr.decorator_list + curr.args.defaults + kw_defs:
                stack.append(d)
            continue
        if isinstance(curr, ast.ClassDef):
            bound.add(curr.name)
            for d in curr.decorator_list + curr.bases + [k.value for k in curr.keywords]:
                stack.append(d)
            continue
        if isinstance(curr, ast.Lambda):
            kw_defs = [k for k in curr.args.kw_defaults if k is not None]
            for d in curr.args.defaults + kw_defs:
                stack.append(d)
            continue
        if isinstance(curr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            # PEP 572: walrus targets in comprehensions bind in the containing function scope
            for n in ast.walk(curr):
                if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
                    bound.add(n.target.id)
            continue
        if isinstance(curr, ast.Name) and isinstance(curr.ctx, ast.Store):
            bound.add(curr.id)
        elif isinstance(curr, ast.Import):
            for alias in curr.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(curr, ast.ImportFrom):
            for alias in curr.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(curr, ast.ExceptHandler) and curr.name:
            bound.add(curr.name)
        elif isinstance(curr, (ast.MatchAs, ast.MatchStar)) and curr.name:
            bound.add(curr.name)
        elif isinstance(curr, ast.MatchMapping) and curr.rest:
            bound.add(curr.rest)
        for child in ast.iter_child_nodes(curr):
            stack.append(child)
    return bound


def free_names(function_ast: ast.FunctionDef, public_params: list[str]) -> set[str]:
    """Names the UDF body loads from its closure/globals.

    Annotations are compile-time metadata (never evaluated at runtime under
    ``from __future__ import annotations``, and only at def time otherwise),
    so a ``t: datetime`` annotation must not turn ``datetime`` into a
    capture. Default values are runtime-relevant and are still visited.
    Scopes of nested functions, lambdas, and comprehensions are isolated so
    their parameters and local variables do not shadow outer free names.
    """
    names: set[str] = set()
    scopes: list[set[str]] = []

    def _arg_names(args_node: ast.arguments) -> set[str]:
        res: set[str] = set()
        for a in args_node.args + args_node.posonlyargs + args_node.kwonlyargs:
            res.add(a.arg)
        if args_node.vararg:
            res.add(args_node.vararg.arg)
        if args_node.kwarg:
            res.add(args_node.kwarg.arg)
        return res

    class _Visitor(ast.NodeVisitor):
        def visit_arg(self, node: ast.arg) -> None:
            return  # skip arg annotations

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            is_root = node is function_ast
            for dec in node.decorator_list:
                self.visit(dec)
            for d in node.args.defaults + [k for k in node.args.kw_defaults if k is not None]:
                self.visit(d)

            scope = _arg_names(node.args)
            if is_root:
                scope.update(public_params)
                scope.add(node.name)
            scope.update(_collect_scope_stores(node.body))
            scopes.append(scope)

            for stmt in node.body:
                self.visit(stmt)
            scopes.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            is_root = node is function_ast
            for dec in node.decorator_list:
                self.visit(dec)
            for d in node.args.defaults + [k for k in node.args.kw_defaults if k is not None]:
                self.visit(d)

            scope = _arg_names(node.args)
            if is_root:
                scope.update(public_params)
                scope.add(node.name)
            scope.update(_collect_scope_stores(node.body))
            scopes.append(scope)

            for stmt in node.body:
                self.visit(stmt)
            scopes.pop()

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            for dec in node.decorator_list:
                self.visit(dec)
            for base in node.bases:
                self.visit(base)
            for kw in node.keywords:
                self.visit(kw.value)
            scope = _collect_scope_stores(node.body)
            scopes.append(scope)
            for stmt in node.body:
                self.visit(stmt)
            scopes.pop()

        def visit_Lambda(self, node: ast.Lambda) -> None:
            for d in node.args.defaults + [k for k in node.args.kw_defaults if k is not None]:
                self.visit(d)
            scope = _arg_names(node.args)
            for n in ast.walk(node.body):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(n, ast.NamedExpr) and isinstance(n.target, ast.Name):
                    scope.add(n.target.id)
            scopes.append(scope)
            self.visit(node.body)
            scopes.pop()

        def _visit_comp(self, generators: list[ast.comprehension], visit_elts: list) -> None:
            if not generators:
                for elt in visit_elts:
                    self.visit(elt)
                return
            # First iterable is evaluated in the enclosing scope
            self.visit(generators[0].iter)
            # Register all generator targets in comprehension scope before visiting remaining expressions
            comp_scope: set[str] = set()
            for gen in generators:
                for n in ast.walk(gen.target):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        comp_scope.add(n.id)
            scopes.append(comp_scope)
            for gen in generators[1:]:
                self.visit(gen.iter)
            for gen in generators:
                for if_clause in gen.ifs:
                    self.visit(if_clause)
            for elt in visit_elts:
                self.visit(elt)
            scopes.pop()

        def visit_ListComp(self, node: ast.ListComp) -> None:
            self._visit_comp(node.generators, [node.elt])

        def visit_SetComp(self, node: ast.SetComp) -> None:
            self._visit_comp(node.generators, [node.elt])

        def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
            self._visit_comp(node.generators, [node.elt])

        def visit_DictComp(self, node: ast.DictComp) -> None:
            self._visit_comp(node.generators, [node.key, node.value])

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load):
                if not any(node.id in s for s in scopes):
                    names.add(node.id)

    _Visitor().visit(function_ast)
    return names


def _resolve_name(func: Any, name: str) -> Any:
    if func is None:
        raise KeyError(name)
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
    """Return a JSON-serialisable capture dict, or None when the UDF cannot be keyed.

    Allowed: literals (and tuples thereof), stdlib modules, and names that resolve
    to the matching builtin. Anything else declines.
    """
    names = free_names(function_ast, public_params)
    if not names:
        return {}
    if func is None:
        # Free names with no live function: builtins-only is OK.
        if names <= BUILTIN_NAMES:
            return {}
        return None
    captures: dict[str, Any] = {}
    for name in sorted(names):
        try:
            value = _resolve_name(func, name)
        except (KeyError, ValueError):
            if name in BUILTIN_NAMES:
                continue
            return None
        if name in BUILTIN_NAMES and value is getattr(builtins, name, object()):
            continue
        if _is_allowed_literal(value):
            captures[name] = value
            continue
        if isinstance(value, ModuleType) and _is_stdlib_module(value):
            captures[name] = {"__module__": value.__name__}
            continue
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
