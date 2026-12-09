"""Catalog access and the plain-dict views of a row shared by the pages and the JSON API."""

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from ai_udf_transpile.approve import risk_flags, sampleable
from ai_udf_transpile.catalog import payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.review import signal
from ai_udf_transpile.targets import KIND_JAVA_UDF, KIND_RUST

SAMPLES_SHOWN = 3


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


def summary(row):
    params = ", ".join(f"{p}: {t}" for p, t in zip(row.param_names, row.input_types))
    return {
        "udf_key": row.udf_key,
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
    return "catalyst", row.catalyst_sql or ""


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


def detail(catalog, row, project):
    cdigest = row.code_digest
    pdigest = payload_digest(row)
    spec = row.test_spec or {}
    annotations = spec.get("annotations") or {}
    samples = catalog.samples_for(row.udf_key, limit=SAMPLES_SHOWN)
    approvals = [_approval(a, row, pdigest) for a in catalog.approvals_for(cdigest)]
    current = catalog.annotations_for(project, cdigest)
    kind, rewrite = _rewrite(row)
    return {
        **summary(row),
        "project": project,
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
        "samples": samples,
        "samples_digest": samples_digest(samples),
        "no_samples": not samples and sampleable(row.input_types),
        "approvals": [a for a in approvals if a["project"] == project],
        "signals": [a for a in approvals if a["project"] != project],
        "annotations": current.annotations if current else {},
        "annotation_id": current.id if current else "",
        "annotation_history": [
            {"author": r.author, "created_at": r.created_at, "annotations": r.annotations}
            for r in catalog.annotation_history(project, cdigest)
        ],
    }
