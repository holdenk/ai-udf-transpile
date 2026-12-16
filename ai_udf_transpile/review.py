# SPDX-License-Identifier: Apache-2.0
"""Review records: annotations, approvals of a UDF's tests, and their digests (see BASIC_UI.md).

Annotations describe what a string input really holds, e.g.::

    {
      "params": {
        "payload": {
          "format": "json",
          "fields": {
            "name": {"type": "string", "presence": "always"},
            "age": {"type": "int", "presence": "sometimes"},
            "tags": {"type": "array", "items": {"type": "string"}, "presence": "sometimes"}
          }
        },
        "day": {"format": "date", "pattern": "%Y-%m-%d", "nullable": false},
        "code": {"format": "enum", "values": ["A", "B"]},
        "qty": {"format": "number", "kind": "int"}
      },
      "examples": [["{\\"name\\": \\"x\\"}", "2024-01-01", "A", "3"]],
      "notes": "free text for the next reviewer"
    }
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from ai_udf_transpile import conf

DEFAULT_PROJECT = "default"
SPEC_VERSION = 1

SCOPE_TESTS = "tests"
SCOPE_CODE = "code"
APPROVE = "approve"
REJECT = "reject"

FORMATS = frozenset({"json", "date", "number", "enum"})
PRESENCE = frozenset({"always", "sometimes"})
FIELD_TYPES = frozenset({"string", "int", "float", "bool", "null", "object", "array"})
NUMBER_KINDS = frozenset({"int", "float"})
_MAX_DEPTH = 4

# TranspileResult fields a seed or review file carries (source only: Java is recompiled).
REWRITE_FIELDS = ("kind", "sql", "java_source", "rust_source", "class_name", "entry")


class AnnotationError(ValueError):
    pass


class AnnotationConflict(Exception):
    """The annotations changed since the caller read them."""


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def code_digest(
    source_text: str,
    param_names: list[str],
    input_types: list[str],
    return_type: str,
    closure_fingerprint: str,
) -> str:
    return _sha([source_text, list(param_names), list(input_types), return_type, closure_fingerprint])


def row_code_digest(row: Any) -> str:
    return code_digest(
        row.source_text, row.param_names, row.input_types, row.return_type, row.closure_fingerprint
    )


def now() -> str:
    """Review timestamps carry microseconds; older second-resolution values still sort before them."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


def datable(stamp: Any) -> bool:
    """A record from elsewhere keeps its time only if it has one and it is not in the future.

    Restamping would make it the newest decision on every pull; a future one outvotes everything after.
    """
    return isinstance(stamp, str) and bool(stamp) and stamp <= now()


def current_project(spark: Any = None) -> str:
    return conf.get_value(conf.PROJECT, spark, DEFAULT_PROJECT).strip() or DEFAULT_PROJECT


# -- annotations --------------------------------------------------------------


def _one_of(value: Any, allowed: Any, where: str, what: str) -> str:
    """``value`` if it is one of the ``allowed`` names; a list or object is refused, not hashed."""
    if not isinstance(value, str) or value not in allowed:
        raise AnnotationError(f"{where}: {what} {value!r} not one of {sorted(allowed)}")
    return value


def _field(spec: Any, where: str, depth: int) -> dict:
    if not isinstance(spec, dict):
        raise AnnotationError(f"{where}: expected an object")
    ftype = _one_of(spec.get("type", "string"), FIELD_TYPES, where, "type")
    presence = _one_of(spec.get("presence", "always"), PRESENCE, where, "presence")
    out: dict[str, Any] = {"type": ftype, "presence": presence}
    if depth >= _MAX_DEPTH and ftype in ("object", "array"):
        raise AnnotationError(f"{where}: nested deeper than {_MAX_DEPTH}")
    if ftype == "object":
        out["fields"] = _fields(spec.get("fields", {}), where, depth + 1)
    if ftype == "array":
        items = spec.get("items", {})
        if not isinstance(items, dict):
            raise AnnotationError(f"{where}[]: expected an object")
        out["items"] = _field({**items, "presence": "always"}, f"{where}[]", depth + 1)
        out["items"].pop("presence")
    return out


def _fields(spec: Any, where: str, depth: int) -> dict:
    if not isinstance(spec, dict):
        raise AnnotationError(f"{where}.fields: expected an object of field name -> spec")
    return {str(name): _field(sub, f"{where}.{name}", depth) for name, sub in sorted(spec.items())}


def _param(name: str, spark_type: str, spec: Any) -> dict:
    where = f"params.{name}"
    if not isinstance(spec, dict):
        raise AnnotationError(f"{where}: expected an object")
    if spark_type.strip().lower() != "string":
        raise AnnotationError(f"{where}: formats annotate string inputs, not {spark_type}")
    fmt = _one_of(spec.get("format"), FORMATS, where, "format")
    out: dict[str, Any] = {"format": fmt, "nullable": bool(spec.get("nullable", True))}
    if fmt == "json":
        out["fields"] = _fields(spec.get("fields", {}), where, 1)
    elif fmt == "date":
        pattern = spec.get("pattern", "%Y-%m-%d")
        if not isinstance(pattern, str) or "%" not in pattern:
            raise AnnotationError(f"{where}: pattern must be a strftime pattern")
        out["pattern"] = pattern
    elif fmt == "enum":
        values = spec.get("values")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values):
            raise AnnotationError(f"{where}: enum needs a non-empty list of string values")
        out["values"] = list(values)
    elif fmt == "number":
        out["kind"] = _one_of(spec.get("kind", "float"), NUMBER_KINDS, where, "kind")
    return out


def validate_annotations(data: Any, param_names: list[str], input_types: list[str]) -> dict:
    """Canonical form of ``data`` for this signature. Raises AnnotationError with the offending path."""
    if not data:
        return {}
    if not isinstance(data, dict):
        raise AnnotationError("annotations: expected an object")
    unknown = set(data) - {"params", "examples", "notes"}
    if unknown:
        raise AnnotationError(f"annotations: unknown keys {sorted(unknown)}")
    types = dict(zip(param_names, input_types))
    params = data.get("params", {})
    if not isinstance(params, dict):
        raise AnnotationError("params: expected an object of param name -> annotation")
    out: dict[str, Any] = {}
    missing = set(params) - set(types)
    if missing:
        raise AnnotationError(f"params: no such parameter(s) {sorted(missing)}; have {param_names}")
    if params:
        out["params"] = {name: _param(name, types[name], spec) for name, spec in sorted(params.items())}
    examples = data.get("examples", [])
    if not isinstance(examples, list):
        raise AnnotationError("examples: expected a list of argument rows")
    for i, row in enumerate(examples):
        if not isinstance(row, list) or len(row) != len(param_names):
            raise AnnotationError(f"examples[{i}]: expected a list of {len(param_names)} argument(s)")
    if examples:
        out["examples"] = [list(row) for row in examples]
    notes = data.get("notes")
    if notes:
        out["notes"] = str(notes)
    return out


def pin_examples(annotations: dict, rows: list[list]) -> dict:
    """``annotations`` with ``rows`` appended to its examples (deduped, order kept)."""
    out = dict(annotations)
    seen = list(out.get("examples", []))
    for row in rows:
        if list(row) not in seen:
            seen.append(list(row))
    if seen:
        out["examples"] = seen
    return out


# -- test spec ----------------------------------------------------------------


def spec_for(cdigest: str, annotations: Optional[dict], *, tolerance: float, party_on_strings: bool) -> dict:
    """What a reviewer approves. Notes are for people and do not change the tests."""
    tests = test_annotations(annotations)
    return {
        "spec_version": SPEC_VERSION,
        "code_digest": cdigest,
        "annotations": tests,
        "tolerance": float(tolerance or 0.0),
        "party_on_strings": bool(party_on_strings),
    }


def test_annotations(annotations: Optional[dict]) -> dict:
    """The part of ``annotations`` that shapes the tests: everything but the notes."""
    return {k: v for k, v in (annotations or {}).items() if k != "notes"}


def spec_digest(spec: dict) -> str:
    return _sha(spec)


def current_digest(row: Any, annotations: Optional[dict]) -> Optional[str]:
    """The test digest ``row`` would get now under ``annotations``; None if it has no recorded spec."""
    if not row.test_spec:
        return None
    spec = spec_for(
        row.code_digest,
        annotations,
        tolerance=row.test_spec.get("tolerance", 0.0),
        party_on_strings=row.test_spec.get("party_on_strings", False),
    )
    return spec_digest(spec)


# -- records ------------------------------------------------------------------


@dataclass
class AnnotationRecord:
    project: str
    code_digest: str
    annotations: dict
    author: str
    created_at: Optional[str] = None
    id: Optional[int] = None

    def identity(self) -> tuple:
        return (self.project, self.code_digest, _sha(self.annotations), self.author, self.created_at)


@dataclass
class Approval:
    """One review decision: who, on what (project + code + tests or payload), and why."""

    project: str
    code_digest: str
    scope: str
    decision: str
    reviewer: str
    udf_key: str = ""
    test_digest: Optional[str] = None
    payload_digest: Optional[str] = None
    spec: dict = field(default_factory=dict)
    reason: str = ""
    created_at: Optional[str] = None
    id: Optional[int] = None

    def identity(self) -> tuple:
        """Natural key: dedupes a record read back from local SQLite, the shared table or a file."""
        return (
            self.project,
            self.code_digest,
            self.scope,
            self.test_digest,
            self.payload_digest,
            self.decision,
            self.reviewer,
            self.created_at,
        )


def latest_decision(approvals: list[Approval]) -> Optional[Approval]:
    """Newest by ``created_at``; a reject beats an approve stamped the same instant."""
    return max(approvals, key=lambda a: (a.created_at or "", a.decision == REJECT), default=None)


def signal(a: Approval, test_digest: Optional[str], payload: str) -> str:
    """How another project's decision relates to this row: same or different tests / rewrite."""
    if a.scope == SCOPE_TESTS:
        return ("same" if a.test_digest == test_digest else "different") + " tests"
    return ("same" if a.payload_digest == payload else "different") + " rewrite"
