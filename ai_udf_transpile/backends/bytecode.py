# SPDX-License-Identifier: Apache-2.0
"""Deterministic backend: walk CPython bytecode and emit Catalyst SQL.

No AI in the loop. The bytecode is the source of truth, so the rewrite is
exact for the ops we support. Anything we do not recognise (CALL, IMPORT,
LOAD_ATTR, BUILD_*, ...) is a BackendDecline at Python time -- before any
SQL is emitted or verified.

Supports the common single-expression and if/else shapes:
  - arithmetic (+, -, *, /, %, unary -)
  - comparisons (<, <=, ==, !=, >, >=, is, is not)
  - boolean and/or via short-circuit jumps
  - if/else via POP_JUMP_IF_FALSE / POP_JUMP_IF_NOT_NONE

Python truthiness is not SQL truthiness (None and 0 and '' are falsy;
CASE WHEN NULL falls through but NOT NULL is NULL), so every jump
condition and `not` operand goes through _truth(), built from the kind
the symbolic stack tracks for each fragment.

% is floored in Python but truncated in Spark, so the emitted SQL carries
the sign-correction CASE (same form the fake backend uses).  == and != use
<=> (null-safe) because Python returns False for None == x but Spark's ==
returns NULL.  // and ** are declined: Spark has no infix // or **.

A double can be NaN, which Spark orders above +inf and calls equal to
itself; in Python every NaN comparison but != is False. Values that may be
NaN carry the "float" kind, and comparisons on them get isnan guards
(SPARK-58781, SPARK-59091). Float constants are emitted as double literals
(0.1D): a bare 0.1 is a DECIMAL in Spark, and 3 * 0.1 is then 0.3, not
python's 0.30000000000000004.

An integer compared with a double is declined unless one is a literal the
rounding to double cannot change: Spark compares them as doubles, python
exactly.
"""

from __future__ import annotations

import dis
import re
import sys
import types
from typing import Any, Optional

from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.keys import canonical_source_text
from ai_udf_transpile.targets import KIND_CATALYST, TranspileJob, TranspileResult

# Instructions with no effect on the symbolic stack.
_SKIP = {"RESUME", "NOP", "CACHE", "TO_BOOL", "EXTENDED_ARG"}

# Budget on branch-path walks: _branch re-walks the shared tail once per
# path, so N sequential branch points can mean 2^N walks. Real UDFs use a
# handful; past this the backend declines instead of hanging the worker.
_RANGE_EVAL_BUDGET = 2_000

# input_types -> truthiness class. "other" params are declined if a jump
# or `not` consumes them (no faithful generic SQL).
_TRUTH_KINDS: dict[str, str] = {
    "boolean": "bool",
    "bool": "bool",
    "string": "string",
    "bigint": "numeric",
    "long": "numeric",
    "int": "numeric",
    "integer": "numeric",
    "smallint": "numeric",
    "tinyint": "numeric",
    "byte": "numeric",
    "short": "numeric",
    "double": "float",
    "float": "float",
}

# Kinds that are numbers. "float" is a number that may be NaN.
_NUMERIC_KINDS = ("numeric", "float")

# A finite double literal as _const_sql spells it: never NaN, so no guard.
_FINITE_DOUBLE_LITERAL = re.compile(r"-?[0-9.]+(?:e[+-]?[0-9]+)?D", re.IGNORECASE)
_INT_LITERAL = re.compile(r"-?[0-9]+")


def _truth_kind(spark_type: str) -> str:
    """Kind for a (possibly parameterized) type spelling: decimal(10,2),
    varchar(20) and friends must not fall to "other" and decline."""
    name = spark_type.strip().lower()
    if name.startswith("decimal"):
        return "numeric"
    if name.startswith(("varchar", "char")):
        return "string"
    return _TRUTH_KINDS.get(name, "other")


def function_code(source_text: str) -> tuple[str, types.CodeType]:
    """(canonical source, its function's code object), or a decline."""
    # The walkers are written against 3.13 instruction shapes (fused
    # TO_BOOL/RETURN_CONST/LOAD_FAST_LOAD_FAST, jump-argval rules).
    # Other versions decline rather than emit code from mismatched
    # bytecode -- fail closed.
    if sys.version_info[:2] != (3, 13):
        raise BackendDecline(f"CPython 3.13 bytecode required (running {sys.version.split()[0]})")
    try:
        key = canonical_source_text(source_text)
    except Exception as exc:
        raise BackendDecline("could not parse source text") from exc
    module = compile(key, "<bytecode-backend>", "exec")
    code = next((c for c in module.co_consts if isinstance(c, types.CodeType)), None)
    if code is None:
        raise BackendDecline("no function code object found")
    if code.co_exceptiontable:
        raise BackendDecline("try/except not supported")
    return key, code


class BytecodeBackend:
    name = "bytecode"

    def run(self, job: TranspileJob, sandbox: Any) -> TranspileResult:
        try:
            _, func_code = function_code(job.source_text)
            param_kinds = [_truth_kind(t) for t in job.input_types]
            evaluator = _Evaluator(job.param_names, func_code, param_kinds)
            result = evaluator.evaluate(list(dis.get_instructions(func_code)))
        except BackendDecline:
            raise
        except Exception as exc:
            # A deterministic backend's crash is deterministic: decline
            # (and cool down) instead of burning retries on it.
            raise BackendDecline(f"bytecode walk failed: {type(exc).__name__}: {exc}") from exc
        if result is None:
            raise BackendDecline("function has no return path")
        (sandbox / "OUT.sql").write_text(result[0] + "\n", encoding="utf-8")
        return TranspileResult(kind=KIND_CATALYST, sql=result[0])


# One entry per value on the symbolic stack: (sql, truthiness kind).
# kind is one of "bool", "numeric", "float" (a number that may be NaN),
# "string", "null", "mixed", "other".
_Entry = tuple[str, str]


class _Evaluator:
    def __init__(self, param_names: list[str], code: types.CodeType, param_kinds: list[str]):
        self.param_names = param_names
        self.co_consts = code.co_consts
        self.param_kinds = param_kinds

    def evaluate(self, instrs: list[dis.Instruction]) -> Optional[_Entry]:
        self._idx = {ins.offset: n for n, ins in enumerate(instrs)}
        self._budget = _RANGE_EVAL_BUDGET
        return self._eval_range(instrs, 0, len(instrs), [])

    def _eval_range(
        self,
        instrs: list[dis.Instruction],
        start: int,
        end: int,
        stack: list[_Entry],
    ) -> Optional[_Entry]:
        # Every branch walks its shared tail once per path, so N branch
        # points can mean 2^N walks. Real UDFs use a handful; the budget
        # turns a pathological if/elif chain into a decline instead of a
        # driver hang.
        self._budget -= 1
        if self._budget < 0:
            raise BackendDecline(f"more than {_RANGE_EVAL_BUDGET} branch paths -- too many jumps")
        i = start
        while i < end:
            ins = instrs[i]
            op = ins.opname
            if op in _SKIP:
                i += 1
                continue
            if op in ("LOAD_FAST", "LOAD_FAST_LOAD_FAST"):
                names = ins.argval if op == "LOAD_FAST_LOAD_FAST" else (ins.argval,)
                if not isinstance(names, tuple):
                    raise BackendDecline(f"{op} without name")
                for nm in names:
                    if nm not in self.param_names:
                        raise BackendDecline(f"{op} unknown var {nm}")
                    idx = self.param_names.index(nm)
                    stack.append((f"_udf_param_{idx}", self.param_kinds[idx]))
                i += 1
                continue
            if op == "LOAD_CONST":
                sql, kind = self._const_sql(ins.argval)
                stack.append((sql, kind))
                i += 1
                continue
            if op == "RETURN_VALUE":
                return stack[-1] if stack else None
            if op == "RETURN_CONST":
                return self._const_sql(ins.argval)
            if op == "POP_TOP":
                stack.pop()
                i += 1
                continue
            if op == "COPY":
                stack.append(stack[-(ins.arg or 1)])
                i += 1
                continue
            if op == "SWAP":
                n = ins.arg or 2  # dead in 3.13 (SWAP arg >= 2); keep the honest default
                stack[-1], stack[-n] = stack[-n], stack[-1]
                i += 1
                continue
            if op == "BINARY_OP":
                (b_sql, b_kind), (a_sql, a_kind) = stack.pop(), stack.pop()
                r = ins.argrepr
                if r == "%":
                    self._numeric_only(r, a_kind, b_kind)
                    stack.append((_floored(a_sql, b_sql), _arith_kind(a_kind, b_kind)))
                elif r == "+":
                    if {a_kind, b_kind} in ({"string"}, {"string", "null"}):
                        stack.append((f"concat({a_sql}, {b_sql})", "string"))
                    else:
                        self._numeric_only(r, a_kind, b_kind)
                        stack.append((f"({a_sql} + {b_sql})", _arith_kind(a_kind, b_kind)))
                elif r in ("-", "*", "/"):
                    self._numeric_only(r, a_kind, b_kind)
                    # int / int is a double in Spark too.
                    kind = "float" if r == "/" else _arith_kind(a_kind, b_kind)
                    stack.append((f"({a_sql} {r} {b_sql})", kind))
                else:
                    raise BackendDecline(f"unsupported BINARY_OP {r!r}")
                i += 1
                continue
            if op == "UNARY_NEGATIVE":
                a_sql, a_kind = stack.pop()
                self._numeric_only("unary -", a_kind, None)
                # The space: `--5` starts a SQL comment.
                stack.append((f"(- {a_sql})", _arith_kind(a_kind, None)))
                i += 1
                continue
            if op == "UNARY_NOT":
                sql = self._not_sql(stack.pop())
                stack.append((sql, "bool"))
                i += 1
                continue
            if op == "COMPARE_OP":
                (b_sql, b_kind), (a_sql, a_kind) = stack.pop(), stack.pop()
                if ins.argval not in ("<", "<=", "==", "!=", ">", ">="):
                    raise BackendDecline(f"unsupported COMPARE_OP {ins.argval!r}")
                if not self._comparable(a_kind, b_kind):
                    # Spark would implicitly coerce ('5' == 5 is true in SQL,
                    # False in python) or fail analysis: not a rewrite, a lie.
                    raise BackendDecline(f"comparison of {a_kind} and {b_kind} operands not supported")
                stack.append((_compare_sql(ins.argval, (a_sql, a_kind), (b_sql, b_kind)), "bool"))
                i += 1
                continue
            if op == "IS_OP":
                (b_sql, b_kind), (a_sql, a_kind) = stack.pop(), stack.pop()
                kw = "IS NOT" if ins.arg else "IS"
                if b_sql == "NULL":
                    stack.append((f"({a_sql} {kw} NULL)", "bool"))
                elif a_sql == "NULL":
                    stack.append((f"({b_sql} {kw} NULL)", "bool"))
                else:
                    raise BackendDecline("IS_OP on non-None not supported")
                i += 1
                continue
            if op in ("POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE"):
                cond = self._truth(stack.pop())
                return self._branch(instrs, i, end, stack, cond, op == "POP_JUMP_IF_TRUE")
            if op in ("POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE"):
                cond = stack.pop()[0]
                return self._branch(instrs, i, end, stack, f"{cond} IS NULL", op == "POP_JUMP_IF_NONE")
            raise BackendDecline(f"unsupported bytecode: {op}")
        # Fall-through with no RETURN: a branch's top-of-stack is the result
        # (short-circuit and/or fall through to a shared RETURN_VALUE).
        return stack[-1] if stack else None

    def _branch(
        self,
        instrs: list[dis.Instruction],
        i: int,
        end: int,
        stack: list[_Entry],
        cond: str,
        jump_if_cond: bool,
    ) -> _Entry:
        """Split at a conditional jump.  Both sub-ranges run to `end` so shared
        code after the join point (e.g. the NOT in `not (a and b)`) is seen by
        both branches.  jump_if_cond=True means the jump target is the THEN
        case; False means the fall-through is."""
        target = self._idx.get(instrs[i].argval)
        if target is None or not (i < target <= end):
            raise BackendDecline(f"jump target {instrs[i].argval!r} out of range")
        fall = self._eval_range(instrs, i + 1, end, list(stack))
        jump = self._eval_range(instrs, target, end, list(stack))
        if fall is None or jump is None:
            raise BackendDecline("branch with no return")
        then, other = (jump, fall) if jump_if_cond else (fall, jump)
        if then[1] == other[1]:
            kind = then[1]
        elif then[1] in _NUMERIC_KINDS and other[1] in _NUMERIC_KINDS:
            kind = "float"
        else:
            kind = "mixed"
        return (f"CASE WHEN {cond} THEN {then[0]} ELSE {other[0]} END", kind)

    def _truth(self, entry: _Entry) -> str:
        """SQL matching Python truthiness: None, 0, and '' are falsy."""
        sql, kind = entry
        if kind == "bool":
            return sql
        if kind in _NUMERIC_KINDS:
            # NaN <> 0 is true in Spark and bool(nan) is True: no guard.
            return f"({sql} IS NOT NULL AND {sql} <> 0)"
        if kind == "string":
            return f"({sql} IS NOT NULL AND length({sql}) > 0)"
        raise BackendDecline(f"no truthiness SQL for a {kind or 'unknown'}-typed value")

    def _not_sql(self, entry: _Entry) -> str:
        """`not v`. NOT NULL is NULL in SQL, but `not None` is True."""
        cond = self._truth(entry)
        return f"CASE WHEN {cond} THEN false ELSE true END"

    def _numeric_only(self, op: str, a_kind: Optional[str], b_kind: Optional[str]) -> None:
        # numeric only, NULL folds in. "other" params (timestamp/binary/array)
        # are declined: python raises on ts + 5 and Spark would happily
        # date-shift -- inventing semantics the function never had.
        for kind in (a_kind, b_kind):
            if kind is not None and kind not in ("numeric", "float", "null"):
                raise BackendDecline(f"{op!r} on a {kind} operand not supported")

    @staticmethod
    def _comparable(a_kind: str, b_kind: str) -> bool:
        """True when Spark compares these without changing python semantics.

        NULL folds with anything (python returns False for None == x, and
        NULL <=> x is false). Anything else must be the same class: Spark's
        implicit string->number coercion makes '5' == 5 true in SQL where
        python says False.
        """
        if a_kind == "null" or b_kind == "null":
            return True
        if a_kind in _NUMERIC_KINDS and b_kind in _NUMERIC_KINDS:
            return True
        return a_kind == b_kind and a_kind in ("string", "bool")

    def _const_sql(self, val: Any) -> _Entry:
        if val is None:
            return "NULL", "null"
        if val is True:
            return "true", "bool"
        if val is False:
            return "false", "bool"
        if isinstance(val, float):
            if val != val:
                return "cast('NaN' as double)", "float"
            if val == float("inf"):
                return "cast('Infinity' as double)", "float"
            if val == float("-inf"):
                return "cast('-Infinity' as double)", "float"
            # 0.1D, 1e+16D: a double literal. A bare 0.1 is a DECIMAL in
            # Spark, so x * 0.1 would compute in decimal, not python's double.
            return f"{val!r}D", "float"
        if isinstance(val, int):
            return str(val), "numeric"
        if isinstance(val, str):
            if "\\" in val:
                raise BackendDecline("backslash in string const not supported")
            return f"'{val.replace(chr(39), chr(39) + chr(39))}'", "string"
        raise BackendDecline(f"unsupported const type {type(val).__name__}")


def _arith_kind(a_kind: Optional[str], b_kind: Optional[str]) -> str:
    """A result that may be NaN when an operand may (inf - inf, 0 * inf)."""
    return "float" if "float" in (a_kind, b_kind) else "numeric"


def _may_be_nan(entry: _Entry) -> bool:
    sql, kind = entry
    return kind == "float" and not _FINITE_DOUBLE_LITERAL.fullmatch(sql)


# Past 2^53 a double holds only integers, and Spark compares an integer with
# a double by rounding the integer to double: 2^53 + 1 == 2^53.0 is true
# there and False in python, which compares int and float exactly.
_EXACT_DOUBLE_LIMIT = 2.0**53


def _exact_for_integer_compare(literal: _Entry, other: _Entry) -> _Entry:
    """A float literal compared with an integer operand, written so the
    comparison stays exact: past 2^53 as the integer it is (a bigint, or a
    DECIMAL(p, 0) up to 38 digits). Below 2^53, or past every DECIMAL, double
    rounding cannot change the answer, so the double literal stays."""
    sql, kind = literal
    if kind != "float" or other[1] != "numeric" or not _FINITE_DOUBLE_LITERAL.fullmatch(sql):
        return literal
    value = float(sql[:-1])
    if abs(value) < _EXACT_DOUBLE_LIMIT:
        return literal
    exact = str(int(value))
    if len(exact.lstrip("-")) > 38:
        return literal
    return exact, "numeric"


def _exact_as_double(sql: str) -> bool:
    """A literal that Spark's rounding to double leaves unchanged."""
    if _INT_LITERAL.fullmatch(sql):
        return float(sql) == int(sql)
    return _FINITE_DOUBLE_LITERAL.fullmatch(sql) is not None


def _compare_sql(op: str, a: _Entry, b: _Entry) -> str:
    """`a op b` with python's NaN semantics.

    Spark: NaN = NaN, and NaN > every other double. Python: every comparison
    with NaN is False except !=, which is True. NULL needs no care: isnan(NULL)
    is false, and python raises on None < x.
    """
    a, b = _exact_for_integer_compare(a, b), _exact_for_integer_compare(b, a)
    if {a[1], b[1]} == {"numeric", "float"} and not (_exact_as_double(a[0]) or _exact_as_double(b[0])):
        raise BackendDecline("comparison of an integer and a double is inexact in Spark past 2^53")
    a_sql, b_sql = a[0], b[0]
    nan_sides = [e[0] for e in (a, b) if _may_be_nan(e)]
    if op == "==":
        if nan_sides:
            # One guard is enough: a non-NaN value is never <=> NaN.
            return f"(({a_sql} <=> {b_sql}) AND NOT isnan({nan_sides[0]}))"
        return f"({a_sql} <=> {b_sql})"
    if op == "!=":
        if nan_sides:
            return f"((NOT ({a_sql} <=> {b_sql})) OR isnan({nan_sides[0]}))"
        return f"(NOT ({a_sql} <=> {b_sql}))"
    if nan_sides:
        guards = " AND ".join(f"NOT isnan({side})" for side in nan_sides)
        return f"({guards} AND {a_sql} {op} {b_sql})"
    return f"({a_sql} {op} {b_sql})"


def _floored(a: str, b: str) -> str:
    """SQL matching Python's floor semantics for %.

    Spark's % truncates toward zero; Python floors.  The fix is the
    truncated result plus a sign-correction when signs differ and remainder
    is non-zero.
    """
    base = f"({a} % {b})"
    return f"({base} + CASE WHEN {base} <> 0 AND (({a} < 0) <> ({b} < 0)) THEN {b} ELSE 0 END)"
