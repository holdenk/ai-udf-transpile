"""Catalog access and the plain-dict views of a row shared by the pages and the JSON API."""

import hashlib
import json
import math
import re
from contextlib import contextmanager
from pathlib import Path

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from ai_udf_transpile.approve import risk_flags, sampleable
from ai_udf_transpile.catalog import payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.review import latest_decision as newest
from ai_udf_transpile.review import signal, test_annotations
from ai_udf_transpile.targets import KIND_GPU_KERNEL, KIND_JAVA_UDF, KIND_RUST

SAMPLES_SHOWN = 3
# Statuses a rewrite reaches only after verification passed: no test spec there means a legacy row.
_VERIFIED = {"success", "awaiting_approval", "provisional"}
_DEF = re.compile(r"^[ \t]*(?:async[ \t]+)?def[ \t]+(\w+)[ \t]*\(", re.M)


@contextmanager
def open_catalog():
    path = settings.AI_UDF_CATALOG_PATH
    if not path or not Path(path).is_file():
        raise ImproperlyConfigured(f"AI_UDF_TRANSPILE_SQLITE must name an existing catalog, got {path!r}")
    catalog = SqliteCatalog(path)
    try:
        yield catalog
    finally:
        catalog.close()


def json_native(value):
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(json_native(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and json_native(v) for k, v in value.items())
    return value is None or isinstance(value, (str, int, bool))


def udf_name(source_text):
    """The Python function's name, for people; the key stays the identity. Empty if there is none."""
    found = _DEF.search(source_text or "")
    return found.group(1) if found else ""


def summary(row):
    params = ", ".join(f"{p}: {t}" for p, t in zip(row.param_names, row.input_types))
    return {
        "udf_key": row.udf_key,
        "name": udf_name(row.source_text),
        "signature": f"({params}) -> {row.return_type}",
        "status": row.status,
        "origin": row.origin,
        "backend": row.backend,
        "model": row.model,
        "test_digest": row.test_digest,
        "attempts": row.attempt_count,
        "verification_retries": row.verification_retries,
        "reviewed_by": row.reviewed_by,
        "reviewed_at": row.reviewed_at,
        "updated_at": row.updated_at,
    }


def _rewrite(row):
    if row.target_kind == KIND_JAVA_UDF:
        return KIND_JAVA_UDF, row.impl_source or "(binary only, no source stored)"
    if row.target_kind == KIND_RUST:
        return KIND_RUST, row.impl_source or "(no source stored)"
    if row.target_kind == KIND_GPU_KERNEL:
        # The Java UDF it falls back to, and the CUDA kernel (stored as the entry).
        java = row.impl_source or "(binary only, no source stored)"
        return KIND_GPU_KERNEL, f"{java}\n\n/* CUDA kernel */\n{row.impl_entry or '(no kernel stored)'}"
    return "catalyst", row.catalyst_sql or ""


def sample_cell(value):
    """(css class, text) for one sampled value. Strings stay raw, so a JSON payload reads as
    JSON; NULL and the empty string are marked so neither passes for text."""
    if value is None:
        return "null", "NULL"
    if isinstance(value, str):
        return ("str", value) if value else ("null", '""')
    return "value", json.dumps(value, ensure_ascii=False, default=str)


def samples_digest(samples):
    """What the reviewer was shown, so a pin applies to those rows and not whatever arrived since."""
    return hashlib.sha256(json.dumps(samples, sort_keys=True, default=str).encode()).hexdigest()


def _approval(a, row, pdigest):
    return {
        "project": a.project,
        "scope": a.scope,
        "decision": a.decision,
        "reviewer": a.reviewer,
        "reason": a.reason,
        "test_digest": a.test_digest,
        "payload_digest": a.payload_digest,
        "created_at": a.created_at,
        "match": signal(a, row.test_digest, pdigest),
    }


def latest_decision(catalog, row, project):
    """The newest decision on this code in ``project`` -- the one the gate reads -- or None."""
    found = catalog.approvals_for(row.code_digest, project) if row.code_digest else []
    latest = newest(found)  # a reject beats an approve stamped the same instant, as in the gate
    if latest is None:
        return None
    match = signal(latest, row.test_digest, payload_digest(row))
    return {
        "decision": latest.decision,
        "reviewer": latest.reviewer,
        "created_at": latest.created_at,
        "match": match,
        "current": match.startswith("same"),
    }


def _no_tests(row):
    """Why a row has no test spec, in words a reviewer can act on."""
    if row.status in _VERIFIED:
        return "none recorded (legacy row): decisions cover only this exact rewrite"
    if row.status == "failed":
        return "none: this rewrite did not pass verification"
    return "none yet: not verified"


def detail(catalog, row, project):
    cdigest = row.code_digest
    pdigest = payload_digest(row)
    spec = row.test_spec or {}
    annotations = spec.get("annotations") or {}
    samples = catalog.samples_for(row.udf_key, limit=SAMPLES_SHOWN)
    approvals = [_approval(a, row, pdigest) for a in catalog.approvals_for(cdigest)]
    current = catalog.annotations_for(project, cdigest)
    kind, rewrite = _rewrite(row)
    tested = test_annotations(current.annotations if current else {})
    return {
        **summary(row),
        "project": project,
        "param_names": row.param_names,
        "code_digest": cdigest,
        "payload_digest": pdigest,
        "source_text": row.source_text,
        "captures": row.captures,
        "error": row.error,
        "rewrite_kind": kind,
        "rewrite": rewrite,
        "flags": risk_flags(row),
        "tolerance": row.tolerance,
        "test_spec": {
            "annotations": annotations,
            "tolerance": spec.get("tolerance", 0),
            "party_on_strings": spec.get("party_on_strings", False),
            "pinned_examples": len(annotations.get("examples", [])),
        }
        if spec
        else None,
        "no_tests": None if spec else _no_tests(row),
        # A parked row, or a served one whose tests a reject would revoke.
        "decidable": row.status == "awaiting_approval" or (row.status == "success" and bool(row.test_digest)),
        "samples": samples,
        "sample_cells": [[sample_cell(v) for v in s] for s in samples],
        "samples_digest": samples_digest(samples),
        "no_samples": not samples and sampleable(row.input_types),
        "approvals": [a for a in approvals if a["project"] == project],
        "signals": [a for a in approvals if a["project"] != project],
        "annotations": current.annotations if current else {},
        "annotation_id": current.id if current else "",
        # The current annotations are the ones the shown tests ran (notes are for people).
        "annotations_tested": bool(spec) and tested == annotations,
        "notes": (current.annotations.get("notes") if current else "") or "",
        "annotation_history": [
            {"author": r.author, "created_at": r.created_at, "annotations": r.annotations}
            for r in catalog.annotation_history(project, cdigest)
        ],
    }
