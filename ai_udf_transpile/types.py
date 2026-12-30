# SPDX-License-Identifier: Apache-2.0
"""Type-known gate: we only queue UDFs whose inputs and output are concrete atomics."""

from __future__ import annotations

import ast
import re
from typing import Any, Optional

# Python annotation → (input category, Spark simpleString used in the cache key / DDL)
ANNOTATION_MAP: dict[str, tuple[str, str]] = {
    "int": ("numeric", "bigint"),
    "float": ("numeric", "double"),
    "str": ("string", "string"),
    "bool": ("bool", "boolean"),
    "bytes": ("binary", "binary"),
    # `datetime` and `datetime.datetime` both resolve to the name "datetime".
    "datetime": ("timestamp", "timestamp"),
}

# Reverse map for the register_impl input_types path: simple strings the
# cache keys use → input category.
_SIMPLE_TO_CATEGORY: dict[str, str] = {simple: category for category, simple in ANNOTATION_MAP.values()}


def categories_for_spark_types(input_types: list[str]) -> list[str]:
    """Best-effort input categories for simple-type strings (register_impl input_types path)."""
    out: list[str] = []
    for simple in input_types:
        t = simple.strip().lower()
        if t in _SIMPLE_TO_CATEGORY:
            out.append(_SIMPLE_TO_CATEGORY[t])
        elif t.startswith("map<"):
            out.append("map")
        elif t.startswith("array<"):
            out.append("array")
        else:
            # Unknown simple type: numeric is the historical default.
            out.append("numeric")
    return out


# DDL type strings -> Spark simpleString, for _parse_datatype_string parity.
_DDL_SIMPLE = {
    "tinyint": "tinyint",
    "byte": "tinyint",
    "smallint": "smallint",
    "short": "smallint",
    "int": "int",
    "integer": "int",
    "bigint": "bigint",
    "long": "bigint",
    "float": "float",
    "real": "float",
    "double": "double",
    "string": "string",
    "boolean": "boolean",
    "binary": "binary",
}
_DECIMAL_RE = re.compile(r"^(?:decimal|dec|numeric)\s*(?:\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\))?$")

_ATOMIC_RETURN_TYPE_NAMES = {
    "ByteType",
    "ShortType",
    "IntegerType",
    "LongType",
    "FloatType",
    "DoubleType",
    "DecimalType",
    "NumericType",
    "StringType",
    "BooleanType",
    "BinaryType",
}


def annotation_name(annotation: Optional[ast.AST]) -> Optional[str]:
    if annotation is None:
        return None
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        return annotation.value
    if isinstance(annotation, ast.Attribute):
        return annotation.attr
    return None


def _annotation_mapping(annotation: Optional[ast.AST]) -> Optional[tuple[str, str]]:
    """(category, Spark simpleString) for an annotation, or None when unknown."""
    name = annotation_name(annotation)
    if name is not None:
        return ANNOTATION_MAP.get(name)
    if isinstance(annotation, ast.Subscript) and annotation_name(annotation.value) in {
        "dict",
        "Dict",
    }:
        slice_ = annotation.slice
        elts = slice_.elts if isinstance(slice_, ast.Tuple) else [slice_]
        if len(elts) == 2 and all(annotation_name(e) == "str" for e in elts):
            return ("map", "map<string,string>")
    if isinstance(annotation, ast.Subscript) and annotation_name(annotation.value) in {
        "list",
        "List",
    }:
        if annotation_name(annotation.slice) == "str":
            return ("array", "array<string>")
        # list[list[str]] -> array<array<string>> (flatten-style UDFs).
        inner = annotation.slice
        if (
            isinstance(inner, ast.Subscript)
            and annotation_name(inner.value) in {"list", "List"}
            and annotation_name(inner.slice) == "str"
        ):
            return ("array", "array<array<string>>")
    return None


def _mapped_params(function_ast: ast.FunctionDef, public_params: list[str], part: int) -> Optional[list[str]]:
    """One part of ANNOTATION_MAP's (category, simpleString) per public param."""
    n = len(public_params)
    out: list[str] = []
    for arg in function_ast.args.args[-n:] if n else []:
        mapped = _annotation_mapping(arg.annotation)
        if mapped is None:
            return None
        out.append(mapped[part])
    return out


def input_categories(function_ast: ast.FunctionDef, public_params: list[str]) -> Optional[list[str]]:
    return _mapped_params(function_ast, public_params, 0)


def input_spark_types(function_ast: ast.FunctionDef, public_params: list[str]) -> Optional[list[str]]:
    return _mapped_params(function_ast, public_params, 1)


def simple_from_ddl(text: str) -> Optional[str]:
    """The simpleString of an atomic DDL type ("long" -> "bigint"), else None."""
    t = " ".join(text.lower().split())
    m = _DECIMAL_RE.match(t)
    if m:
        return f"decimal({m.group(1) or 10},{m.group(2) or 0})"
    return _DDL_SIMPLE.get(t)


def return_spark_type(return_type: Any) -> Optional[str]:
    """The simpleString Spark reports for an atomic return type, or an array of one."""
    if isinstance(return_type, str):
        text = return_type.strip().lower()
        if text.startswith("array<") and text.endswith(">"):
            element = simple_from_ddl(text[6:-1])
            return element and f"array<{element}>"
        return simple_from_ddl(text)
    try:
        simple = str(return_type.simpleString())
    except Exception:
        simple = ""
    known = return_spark_type(simple)
    if known is None and type(return_type).__name__ in _ATOMIC_RETURN_TYPE_NAMES:
        return simple or type(return_type).__name__
    return known


def types_known(
    function_ast: ast.FunctionDef,
    public_params: list[str],
    return_type: Any,
) -> bool:
    if input_spark_types(function_ast, public_params) is None:
        return False
    return return_spark_type(return_type) is not None
