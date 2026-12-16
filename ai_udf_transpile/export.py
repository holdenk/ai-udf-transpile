# SPDX-License-Identifier: Apache-2.0
"""One project's review info -- annotations, approvals, verified rewrites -- as a checked-in JSON file.

  python -m ai_udf_transpile.export --sqlite-path ... --project etl --output ai_udf_review.json
  python -m ai_udf_transpile.export --sqlite-path ... --import ai_udf_review.json

``spark.sql.experimental.aiUdfTranspile.reviewFiles`` (comma-separated paths) is imported at ``enable()``.
Output is deterministic for a given catalog (approvals carry their ``created_at``), so exporting
twice gives identical bytes and clean diffs.

Trust: importing approvals means whoever can merge the file approves for that project (the GitOps
model, same as register_impl). Seeded rewrites are still verified before they are served. An
imported approval keeps its own time, one dated in the future is skipped, and a decision already
imported is not added again, so a file never outvotes a newer local decision.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Optional, TextIO, Union

from ai_udf_transpile import conf, review
from ai_udf_transpile.catalog import CacheRow
from ai_udf_transpile.review import DEFAULT_PROJECT, REWRITE_FIELDS, Approval
from ai_udf_transpile.targets import (
    KIND_CATALYST,
    KIND_GPU_KERNEL,
    KIND_JAVA_UDF,
    KIND_RUST,
    TranspileResult,
)

logger = logging.getLogger(__name__)

FORMAT = "ai-udf-transpile-review"
VERSION = 1

_APPROVAL_FIELDS = (
    "scope",
    "decision",
    "reviewer",
    "reason",
    "test_digest",
    "payload_digest",
    "spec",
    "udf_key",
)


def _rewrite(rows: list[CacheRow]) -> Optional[dict]:
    """Latest verified success among ``rows``; source only, the binary is recompiled on import."""
    verified = [
        row
        for row in rows
        if row.status == "success"
        and row.hypothesis_passed
        and (row.catalyst_sql or row.as_result().impl_source)
    ]
    if not verified:
        return None
    best = max(verified, key=lambda row: (row.updated_at or "", row.udf_key))
    r = best.as_result()
    out = {f: getattr(r, f) for f in REWRITE_FIELDS}
    return {k: v for k, v in out.items() if v is not None}


def build_review_file(catalog: Any, project: str, *, all_rewrites: bool = False) -> dict:
    """Entries for every code_digest with an annotation or approval in ``project``.

    Discovery is through cache rows (any status): the review store cannot list digests, so
    review records whose cache row is gone are not exported. ``all_rewrites`` adds every
    verified rewrite in the catalog, whatever project it belongs to.
    """
    by_digest: dict[str, list[CacheRow]] = {}
    for row in catalog.list_rows(limit=sys.maxsize):
        by_digest.setdefault(row.code_digest, []).append(row)
    entries = []
    for digest, rows in sorted(by_digest.items()):
        annotation = catalog.annotations_for(project, digest)
        approvals = catalog.approvals_for(digest, project)
        rewrite = _rewrite(rows)
        if not (annotation or approvals or (all_rewrites and rewrite)):
            continue
        first = rows[0]
        entry: dict[str, Any] = {
            "code_digest": digest,
            "source_text": first.source_text,
            "param_names": first.param_names,
            "input_types": first.input_types,
            "return_type": first.return_type,
            "closure_fingerprint": first.closure_fingerprint,
            "approvals": [
                {f: getattr(a, f) for f in (*_APPROVAL_FIELDS, "created_at")} for a in reversed(approvals)
            ],
        }
        if annotation:
            entry["annotations"] = annotation.annotations
            entry["annotated_by"] = annotation.author
        if rewrite:
            entry["rewrite"] = rewrite
        entries.append(entry)
    return {"format": FORMAT, "version": VERSION, "project": project, "entries": entries}


def dumps_review_file(data: dict) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _check(data: Any) -> str:
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("version") != VERSION:
        raise ValueError(f"not a {FORMAT} version {VERSION} file")
    project = data.get("project")
    if not isinstance(project, str) or not project or not isinstance(data.get("entries"), list):
        raise ValueError(f"{FORMAT} file needs a project and a list of entries")
    return project


def _import_annotations(catalog: Any, project: str, entry: dict) -> int:
    digest = entry["code_digest"]
    annotations = review.validate_annotations(
        entry["annotations"], entry["param_names"], entry["input_types"]
    )
    # Content seen before, even if since superseded, is not re-imported: a UI edit stays.
    if any(r.annotations == annotations for r in catalog.annotation_history(project, digest)):
        return 0
    catalog.set_annotations(project, digest, annotations, entry.get("annotated_by") or "review-file")
    return 1


_SEED_KINDS = (KIND_CATALYST, KIND_JAVA_UDF, KIND_RUST, KIND_GPU_KERNEL)


def _check_approval(raw: Any) -> None:
    """ValueError unless ``raw`` is a decision record this version can store and read back."""
    if not isinstance(raw, dict):
        raise ValueError("approvals: expected objects")
    for name, allowed in (
        ("scope", (review.SCOPE_TESTS, review.SCOPE_CODE)),
        ("decision", (review.APPROVE, review.REJECT)),
    ):
        if not isinstance(raw.get(name), str) or raw[name] not in allowed:
            raise ValueError(f"approval {name} {raw.get(name)!r} not one of {list(allowed)}")
    if not isinstance(raw.get("reviewer"), str) or not raw["reviewer"]:
        raise ValueError("approval needs a reviewer")
    for name in ("reason", "udf_key", "test_digest", "payload_digest"):
        if raw.get(name) is not None and not isinstance(raw[name], str):
            raise ValueError(f"approval {name}: expected a string")
    if raw.get("spec") is not None and not isinstance(raw["spec"], dict):
        raise ValueError("approval spec: expected an object")


def _approvals(project: str, entry: dict) -> list[Approval]:
    """The entry's decisions, checked first so a bad one skips the entry before anything is stored.
    One with no time or a future one is left out (logged)."""
    digest = entry["code_digest"]
    raws = entry.get("approvals", [])
    if not isinstance(raws, list):
        raise ValueError("approvals: expected a list")
    out = []
    for raw in raws:
        _check_approval(raw)
        stamp = raw.get("created_at")
        if not review.datable(stamp):
            logger.warning("skipping approval for %s dated %r (missing or in the future)", digest, stamp)
            continue
        out.append(
            Approval(
                project=project,
                code_digest=digest,
                created_at=stamp,
                **{f: raw[f] for f in _APPROVAL_FIELDS},
            )
        )
    return out


def _import_approvals(catalog: Any, project: str, digest: str, approvals: list[Approval]) -> int:
    known = {a.identity() for a in catalog.approvals_for(digest, project)}
    added = 0
    for approval in approvals:
        if approval.identity() not in known:
            catalog.record_approval(approval)
            known.add(approval.identity())
            added += 1
    return added


def _seed(entry: dict) -> Optional[TranspileResult]:
    """The entry's rewrite, checked: a kind this version knows, string fields, and its source."""
    raw = entry.get("rewrite")
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("rewrite: expected an object")
    if not isinstance(raw.get("kind"), str) or raw["kind"] not in _SEED_KINDS:
        raise ValueError(f"rewrite kind {raw.get('kind')!r} not one of {list(_SEED_KINDS)}")
    for name in REWRITE_FIELDS:
        if raw.get(name) is not None and not isinstance(raw[name], str):
            raise ValueError(f"rewrite {name}: expected a string")
    seed = TranspileResult(**{f: raw[f] for f in REWRITE_FIELDS if f in raw})
    if not (seed.sql if seed.kind == KIND_CATALYST else seed.impl_source):
        raise ValueError(f"rewrite: no source for a {seed.kind} rewrite")
    return seed


def import_review_file(catalog: Any, data_or_path: Union[dict, str, "os.PathLike[str]"]) -> dict[str, int]:
    """Idempotent. Bad entries or annotations are skipped and logged; a wrong format raises ValueError."""
    if isinstance(data_or_path, dict):
        data = data_or_path
    else:
        with open(data_or_path) as f:
            data = json.load(f)
    project = _check(data)
    counts = {"annotations": 0, "approvals": 0, "seeds": 0, "skipped": 0}
    for entry in data["entries"]:
        entry_id = str(entry.get("code_digest", "?"))[:12] if isinstance(entry, dict) else "?"
        try:
            digest = entry["code_digest"]
            expected = review.code_digest(
                entry["source_text"],
                entry["param_names"],
                entry["input_types"],
                entry["return_type"],
                entry["closure_fingerprint"],
            )
            if expected != digest:
                raise ValueError("code_digest does not match the entry's signature")
            approvals = _approvals(project, entry)
            seed = _seed(entry)
            if "annotations" in entry:
                counts["annotations"] += _import_annotations(catalog, project, entry)
            counts["approvals"] += _import_approvals(catalog, project, digest, approvals)
            if seed is not None:
                catalog.put_seed(project, digest, seed)
                counts["seeds"] += 1
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("review file: skipping entry %s: %s: %s", entry_id, type(exc).__name__, exc)
            counts["skipped"] += 1
    return counts


def import_configured(catalog: Any, spark: Any = None) -> None:
    """Import every file in ``reviewFiles``. Never raises: enable() must not break on a bad file."""
    paths = [p.strip() for p in conf.get_value(conf.REVIEW_FILES, spark).split(",") if p.strip()]
    if not paths:
        return
    if not hasattr(catalog, "record_approval"):
        logger.warning("reviewFiles ignored: this catalog has no review store")
        return
    for path in paths:
        try:
            counts = import_review_file(catalog, path)
        except Exception as exc:
            logger.warning("review file %s not imported: %s", path, exc)
        else:
            logger.info("review file %s imported: %s", path, counts)


def main(argv: Optional[list[str]] = None, *, out: TextIO = sys.stdout) -> int:
    parser = argparse.ArgumentParser(description="Export or import a project's review file")
    parser.add_argument("--sqlite-path", default=os.environ.get("AI_UDF_TRANSPILE_SQLITE"))
    parser.add_argument(
        "--project",
        default=os.environ.get("AI_UDF_TRANSPILE_PROJECT") or DEFAULT_PROJECT,
        help="project to export (default: $AI_UDF_TRANSPILE_PROJECT, else 'default')",
    )
    parser.add_argument("--output", default=None, help="file to write (default: stdout)")
    parser.add_argument(
        "--all-rewrites", action="store_true", help="also export every verified rewrite in the catalog"
    )
    parser.add_argument("--import", nargs="+", dest="import_files", metavar="FILE", help="import these files")
    args = parser.parse_args(argv)
    if not args.sqlite_path:
        parser.error("--sqlite-path (or $AI_UDF_TRANSPILE_SQLITE) is required")
    if args.import_files and (args.output or args.all_rewrites):
        parser.error("--import does not take --output or --all-rewrites")

    from ai_udf_transpile.catalog.sqlite import SqliteCatalog

    catalog = SqliteCatalog(args.sqlite_path)
    try:
        if args.import_files:
            for path in args.import_files:
                try:
                    counts = import_review_file(catalog, path)
                except (OSError, ValueError) as exc:
                    print(f"error: {path}: {exc}", file=out)
                    return 1
                print(path + ": " + ", ".join(f"{n} {k}" for k, n in counts.items()), file=out)
            return 0
        data = build_review_file(catalog, args.project, all_rewrites=args.all_rewrites)
        text = dumps_review_file(data)
        if args.output:
            with open(args.output, "w") as f:
                f.write(text)
            print(
                f"wrote {len(data['entries'])} entries for project {args.project} to {args.output}", file=out
            )
        else:
            out.write(text)
        return 0
    finally:
        catalog.close()


if __name__ == "__main__":
    raise SystemExit(main())
