# SPDX-License-Identifier: Apache-2.0
"""Best-effort capture of real input values seen by the Python UDF.

Opt-in via ``spark.sql.experimental.aiUdfTranspile.sampling=true`` (off by
default: it copies real argument values into the catalog file). When on, on
a cache miss the transpiler wraps the UDF's ``func`` (before PySpark
pickles it) with a sampler that records a few argument tuples per executor
process into the catalog's ``samples`` table. Purely random strings can make
a wrong rewrite look fine -- a JSON-parser UDF raises on random text and so
does the SQL side, a vacuous match -- so the worker feeds these real rows to
Hypothesis as explicit examples.

Two transports. Default: executors write the sqlite file directly, a no-op
when it is not reachable from them (cluster mode, driver-local path). Opt-in
``...sampling.accumulator=true``: executors send distinct rows to the driver
in a Spark accumulator and the driver writes the file, so it works on any
cluster. Built-in string examples run only when partyOnStrings is set.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Deterministic strings always tried for string-typed params, samples or not.
BUILTIN_STRING_EXAMPLES: tuple[str, ...] = (
    "",
    " ",
    "0",
    "-1",
    "1e5",
    "null",
    "true",
    "{}",
    "[]",
    '{"a": 1}',
    "not json",
    "nan",  # float-parseable: catches rewrites missing isnan guards
    "inf",  # float-parseable: int(float('inf')) raises in Python
    "2015-01-01 00:00:00",  # valid '%Y-%m-%d %H:%M:%S' timestamp
    "é",
    "ß",  # full case mapping (SS): catches ASCII-only upper rewrites
    "a.b",  # regex metachar: catches unescaped split(s, '.') rewrites
    "1_000",  # python int() accepts underscores; casts reject them
    "-5",  # sign: catches lpad-for-zfill rewrites ('0-5' vs '-05')
    "2147483648",  # past int32: try_cast(... as int) is NULL, python int() succeeds
    # Tab, newline and NBSP around the text: python strip()/split() remove all
    # three, SQL trim() none of them (and trim(BOTH ' \t\n\r\f\v' ...) not NBSP).
    "\t a \n",
    # A code point past U+FFFF: python len() / s[i] / s[::-1] count it once,
    # Java String.length() / charAt / substring count two UTF-16 units.
    "a\U0001f600b",
    # Final sigma: python lower() gives 'οδος'; a Java UDF lowering one char
    # at a time (Character.toLowerCase) gives 'οδοσ'. SPARK-59816.
    "ΟΔΟΣ",
    # python 'İ'.lower() is two code points ('i' + U+0307): lower() can grow a
    # string, which per-char rewrites and length arithmetic miss.
    "İ",
)

# Deterministic numerics always tried for numeric-typed params: sign mixes
# (truncation vs flooring), banker's-rounding halves, and a value that
# overflows int32 on cast.
# 2**31 and -(2**31)-1 sit outside int32. 2**40 is still exact in float64
# (the floor(x / y) trick breaks at 2**53, which these examples do not reach).
BUILTIN_INT_EXAMPLES: tuple[int, ...] = (
    2**31,
    -(2**31) - 1,
    2**40,
    # 2^53 region: where int/float math diverges (the prompt's floor(x / y)
    # trick); without these a backend ignoring "past 2^53, DECLINE" passes vacuously.
    2**53 - 1,
    2**53,
    2**53 + 1,
    0,
    1,
    -1,
    7,
    -7,
    3,
    -3,
    2**31 - 1,
    -(2**31),
)
BUILTIN_BOOL_EXAMPLES: tuple[bool, ...] = (True, False)
# Deterministic doubles always tried for double / float params. A float
# column holds float32, so verify rounds these to float32 for it
# (verify._double_examples_for): python must see what the column stores.
BUILTIN_DOUBLE_EXAMPLES: tuple[float, ...] = (
    0.0,
    1.0,
    -1.0,
    # NaN: Spark orders NaN above +inf and calls NaN = NaN true, so `x > 0`,
    # `a == b`, `a != b`, greatest/least and sort-based rewrites all disagree
    # with python, where every NaN comparison but != is False (SPARK-58781,
    # SPARK-59091, SPARK-61913). Early in the list: the capped cross-param
    # combos reach (NaN, NaN) and (1.0, NaN).
    float("nan"),
    0.5,
    2.5,  # banker's rounding: python round(2.5) is 2, Spark round is 3
    -2.5,
    3.5,
    float("inf"),
    float("-inf"),
    -0.0,  # falsy, equal to 0.0, and str() spells the sign: '-0.0'
    # Not exact in binary: float32 0.1 is 0.10000000149011612, so a rewrite
    # left computing in float32 (x * x on a float column) drifts from python's
    # double math (SPARK-59089); and 3 * 0.1 is 0.30000000000000004 in python
    # but 0.3 with Spark's DECIMAL literal 0.1.
    0.1,
    1e16,
    # 1e37: python round(1e37) returns a 38-digit int no bigint column can hold --
    # out of contract for an `-> int` UDF, so verification skips the comparison
    # (a real python UDF execution would fail to fit the value into LongType too).
    1e37,
    2.0**53,  # x + 1 == x: past here doubles skip odd integers
    16777217.0,  # 2^24 + 1: exact as a double, rounds to 2^24 in float32
    5e-324,  # smallest subnormal
)

# Small subset cross-combined across params for multi-param UDFs: the built-ins
# above vary one param at a time (others NULL), so a pair like (valid
# timestamp, 'nan') is never tried -- exactly the region where coercion guards
# (isnan, length gates, strict parsing) get exercised. Kept small: the cross
# product is quadratic.
CROSS_STRING_EXAMPLES: tuple[str, ...] = (
    "2015-01-01 00:00:00",
    "2015-01-01",  # date-only: strict strptime rejects, lenient parse accepts
    "0",
    "3.9",
    "-1",
    "1e5",
    "nan",
    "inf",
    "",
    "not json",
)

# Deterministic lists always tried for array<string>-typed params: empty,
# singletons, and a multi-element list with an empty-string member.
BUILTIN_ARRAY_EXAMPLES: tuple[list, ...] = (
    [],
    [""],
    ["0"],
    ["a", "b"],
    ["14503", "13403", "11518"],  # LAC-style codes (membership-test UDFs)
)

# Deterministic lists-of-lists for array<array<string>> params: empties at
# both levels, a duplicate across inners (kills array_distinct rewrites), a
# null element (flatten preserves it; explode/collect_list-style rewrites
# drop it), and LAC-style codes.
BUILTIN_NESTED_ARRAY_EXAMPLES: tuple[list, ...] = (
    [],
    [[]],
    [["a"]],
    [["a", "b"], ["c"]],
    [["x", "y"], ["x"]],
    [["a", None], []],
)

# Deterministic maps always tried for map<string,string>-typed params: values
# that are valid JSON, valid Python literals, both, or neither.
BUILTIN_MAP_EXAMPLES: tuple[dict, ...] = (
    {},
    {"a": "1"},
    {"a": "plain"},
    {"k": '{"x": 1}'},
    {"k": "[1, 2]"},
    {"k": "{'x': 1}"},
    {"k": "None"},
    {"k": "True"},
    {"k": "null"},
)


def _builtin_timestamps() -> tuple:
    import datetime as dt

    return (
        None,  # NULL handling is where timestamp rewrites diverge
        dt.datetime(1970, 1, 1),  # epoch zero
        dt.datetime(1960, 6, 1),  # pre-1970: negative epoch
        dt.datetime(2038, 1, 19, 3, 14, 7),  # 32-bit time_t rollover
        dt.datetime(2016, 2, 29),  # leap day
        dt.datetime(2015, 1, 1),
    )


# Deterministic timestamps always tried for timestamp-typed params.
BUILTIN_TIMESTAMP_EXAMPLES: tuple = _builtin_timestamps()

_MAX_STORED_SAMPLES = 64

_process_lock = threading.Lock()
_process_seen: dict[str, int] = {}


def _encode(value: Any) -> Any:
    import datetime as _dt

    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    if isinstance(value, (int, float, bool, str)) or value is None:
        return value
    if isinstance(value, _dt.datetime):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, dict):
        # map<string,string> args are real values, tagged so they cannot be
        # confused with the __bytes__ / __repr__ marker dicts.
        return {"__map__": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, (list, tuple)):
        # array<string> args (pyspark hands array columns to the UDF as
        # lists); tuples tagged so tuple-specific ops round-trip.
        tag = "__tuple__" if isinstance(value, tuple) else "__array__"
        return {tag: [_encode(v) for v in value]}
    return {"__repr__": repr(value)[:200]}


class _Undecodable(Exception):
    """A sample value we cannot faithfully reconstruct (e.g. __repr__)."""


def _decode_value(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    if "__bytes__" in item:
        try:
            return bytes.fromhex(item["__bytes__"])
        except Exception:
            raise _Undecodable
    if "__map__" in item:
        try:
            return {_decode_value(k): _decode_value(v) for k, v in item["__map__"]}
        except Exception:
            raise _Undecodable
    if "__datetime__" in item:
        import datetime as _dt

        try:
            return _dt.datetime.fromisoformat(item["__datetime__"])
        except Exception:
            raise _Undecodable
    if "__array__" in item:
        # Recurse: array<array<string>> args encode as nested markers.
        try:
            return [_decode_value(v) for v in item["__array__"]]
        except Exception:
            raise _Undecodable
    if "__tuple__" in item:
        try:
            return tuple(_decode_value(v) for v in item["__tuple__"])
        except Exception:
            raise _Undecodable
    raise _Undecodable  # __repr__ placeholders are not real values


def decode_args(text: str) -> Optional[list]:
    try:
        data = json.loads(text)
    except Exception:
        return None
    if not isinstance(data, list):
        return None
    try:
        return [_decode_value(item) for item in data]
    except _Undecodable:
        return None


def record_samples(sqlite_path: str, udf_key: str, samples: list[list]) -> bool:
    """Insert arg tuples into the samples table. Never raises; False if nothing was stored."""
    if not sqlite_path or not samples:
        return False
    try:
        conn = sqlite3.connect(sqlite_path, timeout=10)
        try:
            conn.execute("PRAGMA busy_timeout=10000")
            conn.executemany(
                "INSERT INTO samples (udf_key, args_json, created_at) "
                "VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%S','now'))",
                [(udf_key, json.dumps([_encode(v) for v in args])) for args in samples],
            )
            conn.execute(
                "DELETE FROM samples WHERE udf_key = ? AND rowid NOT IN ("
                "SELECT rowid FROM samples WHERE udf_key = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                (udf_key, udf_key, _MAX_STORED_SAMPLES),
            )
            conn.commit()
            return True
        finally:
            conn.close()
    except Exception:
        logger.debug("record_samples failed", exc_info=True)
        return False


def _make_param(cap: int) -> Any:
    """Accumulator param that dedupes rows and keeps the first ``cap``.

    Defined inside a function so cloudpickle ships it by value: executors
    need pyspark, not this package. Runs on workers (per-task delta) and on
    the driver (merge of deltas).
    """
    from pyspark.accumulators import AccumulatorParam

    class _SamplesParam(AccumulatorParam):
        def zero(self, value: Any) -> list:
            return []

        def addInPlace(self, acc: list, update: list) -> list:
            out = list(acc)
            seen = {repr(row) for row in out}
            for row in update:
                if len(out) >= cap:
                    break
                key = repr(row)
                if key not in seen:
                    seen.add(key)
                    out.append(row)
            return out

    return _SamplesParam()


def maybe_record(sqlite_path: str, udf_key: str, args: list, max_samples: int) -> None:
    """Record one arg tuple, throttled to ``max_samples`` per process per key.

    Module-level so the sampling wrapper can reference it by reference under
    cloudpickle; keeps the lock/dict out of the pickled closure.
    """
    try:
        if not any(v is not None for v in args):
            return
        with _process_lock:
            seen = _process_seen.get(udf_key, 0)
            if seen >= max_samples:
                return
            _process_seen[udf_key] = seen + 1
        record_samples(sqlite_path, udf_key, [args])
    except Exception:
        pass


def wrap_for_sampling(
    func: Callable[..., Any],
    udf_key: str,
    sqlite_path: str,
    max_samples: int,
) -> Callable[..., Any]:
    """Default transport: executors write rows straight into ``sqlite_path``.

    Wraps ``func`` so the first ``max_samples`` non-all-None calls per process
    are recorded. Only works where executors can write that path (local mode,
    shared filesystem). The wrapper never changes the return value or raises.
    """

    def _sampling_wrapper(*args: Any) -> Any:
        maybe_record(sqlite_path, udf_key, list(args), max_samples)
        return func(*args)

    return _sampling_wrapper


def wrap_for_sampling_accumulator(
    func: Callable[..., Any],
    udf_key: str,
    param_names: list[str],
    sqlite_path: str,
    max_samples: int,
    sc: Any,
) -> Callable[..., Any]:
    """Opt-in transport: send distinct non-all-None arg tuples to the driver.

    Per Python worker process: stop after ``max_samples`` distinct rows or
    ``max_samples * 50`` calls. Never changes the return value or raises.
    Only closure variables, stdlib and pyspark are referenced, so the wrapper
    pickles by value and runs on workers without this package.
    """
    acc = sc.accumulator([], _make_param(_MAX_STORED_SAMPLES))
    _register_sink(acc, udf_key, sqlite_path)
    max_attempts = max_samples * 50
    box: list[dict] = []

    def _shared() -> dict:
        # Python workers are reused across tasks; module state outlives each
        # task's fresh unpickle of this closure, so park the quota there.
        import pyspark.accumulators as home

        state = home.__dict__.setdefault("_aut_sampling", {})
        shared: dict = state.setdefault(f"{udf_key}:{acc.aid}", {"seen": set(), "calls": 0, "done": False})
        box.append(shared)
        return shared

    def _take(shared: dict, args: tuple, kwargs: dict) -> None:
        shared["calls"] += 1
        if shared["calls"] > max_attempts:
            shared["done"] = True
            return
        row = list(args) + [kwargs.get(name) for name in param_names[len(args) :]]
        if all(v is None for v in row):
            return
        key = repr(row)
        if key in shared["seen"]:
            return
        shared["seen"].add(key)
        acc.add([row])
        if len(shared["seen"]) >= max_samples:
            shared["done"] = True

    def _sampling_wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            shared = box[0] if box else _shared()
            if not shared["done"]:
                _take(shared, args, kwargs)
        except Exception:
            pass
        return func(*args, **kwargs)

    return _sampling_wrapper


# Driver side: [accumulator, udf_key, sqlite_path, rows_written].
_sinks: list[list] = []
_sinks_lock = threading.Lock()
_flusher: Optional[threading.Thread] = None


def flush_samples() -> None:
    """Write accumulated rows to SQLite. Called by the flusher and before reads. Never raises."""
    try:
        with _sinks_lock:
            for sink in list(_sinks):
                acc, udf_key, path, written = sink
                rows = acc.value
                if len(rows) > written and record_samples(path, udf_key, rows[written:]):
                    sink[3] = written = len(rows)
                if written >= _MAX_STORED_SAMPLES:
                    _sinks.remove(sink)
    except Exception:
        logger.debug("flush_samples failed", exc_info=True)


def _flush_forever() -> None:
    while True:
        time.sleep(0.5)
        flush_samples()


def _register_sink(acc: Any, udf_key: str, sqlite_path: str) -> None:
    global _flusher
    with _sinks_lock:
        _sinks.append([acc, udf_key, sqlite_path, 0])
        if _flusher is None:
            _flusher = threading.Thread(target=_flush_forever, name="aut-sample-flusher", daemon=True)
            _flusher.start()


def udf_instance_from_spark_stack() -> Any:
    """Best-effort: the UserDefinedFunction being constructed holds ``self``
    in a parent frame of the transpiler call."""
    import inspect as _inspect

    try:
        from pyspark.sql.udf import UserDefinedFunction
    except Exception:
        return None
    current = _inspect.currentframe()
    frame = current.f_back if current is not None else None
    try:
        while frame is not None:
            candidate = frame.f_locals.get("self")
            if isinstance(candidate, UserDefinedFunction):
                return candidate
            frame = frame.f_back
    finally:
        del frame, current
    return None
