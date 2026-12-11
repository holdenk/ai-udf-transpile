"""Corpus: every public UDF in the plugin's fixture module (backends/fake.py), typed from its annotations."""

import datetime
import inspect
import typing

from pyspark.sql.types import ArrayType, BooleanType, DoubleType, LongType, StringType, TimestampType

_SIMPLE = {
    int: LongType(),
    float: DoubleType(),
    str: StringType(),
    bool: BooleanType(),
    datetime.datetime: TimestampType(),
}
# column kinds the data generator supports (perf runs); other types are fill-only
_KIND = {int: "int", float: "float", str: "str", bool: "bool"}


def _spark_type(t):
    if t in _SIMPLE:
        return _SIMPLE[t]
    if typing.get_origin(t) is list:
        inner = _spark_type(typing.get_args(t)[0])
        return ArrayType(inner) if inner is not None else None
    return None


def corpus() -> dict:
    """name -> (fn, return type, input kinds or None, nullable, pandas_ok)."""
    from ai_udf_transpile.backends import fake

    out = {}
    for name, fn in vars(fake).items():
        if name.startswith("_") or not inspect.isfunction(fn) or fn.__module__ != fake.__name__:
            continue
        if name in ("fixtures_for",):
            continue
        try:
            hints = typing.get_type_hints(fn)
        except Exception:
            continue
        rt = _spark_type(hints.get("return"))
        params = [hints.get(p) for p in inspect.signature(fn).parameters]
        if rt is None or any(_spark_type(p) is None for p in params):
            continue
        kinds = [_KIND.get(p) for p in params]
        # not null-tolerant unless the registry (aibench.functions) says so
        out[name] = (fn, rt, None if None in kinds else kinds, False, False)
    return out
