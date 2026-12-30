# SPDX-License-Identifier: Apache-2.0
"""Catalog protocol, cache row, and factory."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Mapping, Optional, Protocol, TypeVar, cast

from ai_udf_transpile import conf, review
from ai_udf_transpile.review import DEFAULT_PROJECT, AnnotationRecord, Approval
from ai_udf_transpile.targets import (
    KIND_CATALYST,
    KIND_GPU_KERNEL,
    KIND_JAVA_UDF,
    KIND_RUST,
    TranspileJob,
    TranspileResult,
)

logger = logging.getLogger(__name__)

# lookup() results
HIT = "hit"
WAIT = "wait"
MISS = "miss"

# A row is 'provisional' while reconstruction is still being checked. Lookup
# serves it only on the thread that asked to see it, so a bad rewrite cannot
# take down a query running on another thread during that check.
_provisional = threading.local()


def provisional_visible() -> bool:
    return bool(getattr(_provisional, "on", False))


@contextmanager
def expose_provisional() -> Iterator[None]:
    previous = provisional_visible()
    _provisional.on = True
    try:
        yield
    finally:
        _provisional.on = previous


def publish_verified(catalog: Any, udf_key: str) -> None:
    """Append a fully checked success to the write-back table, if this catalog has one."""
    note = getattr(catalog, "note_verified", None)
    if callable(note):
        note(udf_key)


def require_digest(expected_digest: str) -> None:
    """A review must name the payload the reviewer saw: ``payload_digest(row)``."""
    if not expected_digest:
        raise ValueError("approve/reject need expected_digest=payload_digest(row) of the row you reviewed")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# Microseconds: write-back readers pick a key's newest row by updated_at,
# and two rows stamped in the same second tied. Older rows have no
# fraction; as strings they still sort before any later stamp, because the
# first 19 characters differ unless the second is the same, and then the
# shorter string sorts first.
_ISO_FORMATS = ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S")


iso_now = review.now


def iso_format(value: datetime) -> str:
    return value.strftime(_ISO_FORMATS[0])


def parse_iso(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    for fmt in _ISO_FORMATS:
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), default=str)


def loads_list(text: Optional[str]) -> list:
    if not text:
        return []
    data = json.loads(text)
    return list(data) if isinstance(data, list) else []


def loads_dict(text: Optional[str]) -> dict:
    if not text:
        return {}
    data = json.loads(text)
    return dict(data) if isinstance(data, dict) else {}


@dataclass
class CacheRow:
    udf_key: str
    source_text: str = ""
    param_names: list[str] = field(default_factory=list)
    input_types: list[str] = field(default_factory=list)
    input_categories: list[str] = field(default_factory=list)
    return_type: str = ""
    spark_version: str = ""
    closure_fingerprint: str = ""
    captures: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    target_kind: Optional[str] = None
    catalyst_sql: Optional[str] = None
    impl_source: Optional[str] = None
    impl_class: Optional[str] = None
    impl_entry: Optional[str] = None
    impl_binary: Optional[bytes] = None
    origin: Optional[str] = None
    backend: Optional[str] = None
    model: Optional[str] = None
    error: Optional[str] = None
    hypothesis_passed: Optional[bool] = None
    # Absolute numeric tolerance the rewrite was checked at. None means the
    # row predates the column and was checked exactly (tolerance 0).
    tolerance: Optional[float] = None
    attempt_count: int = 0
    # Attempts where the AI produced a rewrite and verification rejected it (declines and
    # backend errors do not count). Local only: the shared write-back table carries successes.
    verification_retries: int = 0
    failed_at: Optional[str] = None
    claimed_at: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    # Local SQLite staging flag: set once this success row has been appended
    # to the configured write-back table. Not a shared-table column.
    written_back_at: Optional[str] = None
    # Stamped by a code-scope approve/reject (display, and the gate for rows
    # without a test_digest). Cleared whenever a new payload is written and
    # when a success is re-queued or parked, so on a row that is not a success
    # it means a rejection.
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    # review.row_code_digest of the UDF (filled on read); test_digest/test_spec are the
    # tests (review.spec_for) the current payload was verified against.
    code_digest: str = ""
    test_digest: Optional[str] = None
    test_spec: dict[str, Any] = field(default_factory=dict)
    # Local SQLite staging flag: the success passed every check and may be
    # appended to the write-back table. Not a shared-table column.
    publish_ready: bool = False
    # Local SQLite only: payload_digest of every payload a reviewer here
    # rejected. Kept across retries, unlike reviewed_*, so the shared table
    # cannot serve a rejected payload back. Not a shared-table column.
    rejected_digests: list[str] = field(default_factory=list)
    # Set by claim(), cleared when the attempt ends or is reclaimed. Worker
    # writes carry it, so an attempt that was reclaimed cannot touch the row
    # a newer attempt owns. Not a shared-table column.
    claim_token: Optional[str] = None

    def reconstructable(self) -> bool:
        if self.status != "success":
            return False
        if self.target_kind == KIND_CATALYST and self.catalyst_sql:
            return True
        if self.target_kind in (KIND_JAVA_UDF, KIND_GPU_KERNEL) and (
            self.impl_class or self.impl_source or self.impl_binary
        ):
            return True
        if self.target_kind == KIND_RUST and self.impl_source:
            return True
        return False

    def as_result(self) -> TranspileResult:
        """The stored payload as a result (``impl_source`` is Rust or Java by kind)."""
        kind = self.target_kind or KIND_CATALYST
        rust = kind == KIND_RUST
        return TranspileResult(
            kind=kind,
            sql=self.catalyst_sql,
            java_source=None if rust else self.impl_source,
            rust_source=self.impl_source if rust else None,
            class_name=self.impl_class,
            binary=self.impl_binary,
            entry=self.impl_entry,
            model=self.model,
        )

    def as_job(self) -> TranspileJob:
        return TranspileJob(
            udf_key=self.udf_key,
            source_text=self.source_text,
            param_names=list(self.param_names),
            input_types=list(self.input_types),
            input_categories=list(self.input_categories),
            return_type=self.return_type,
            captures=dict(self.captures),
            spark_version=self.spark_version,
            closure_fingerprint=self.closure_fingerprint,
        )

    def upsert_kwargs(self) -> dict[str, Any]:
        """``upsert_success`` arguments that copy this row as it is, its staging flags aside."""
        return dict(
            udf_key=self.udf_key,
            source_text=self.source_text,
            param_names=self.param_names,
            input_types=self.input_types,
            input_categories=self.input_categories,
            return_type=self.return_type,
            spark_version=self.spark_version,
            closure_fingerprint=self.closure_fingerprint,
            captures=self.captures,
            result=self.as_result(),
            origin=self.origin,
            hypothesis_passed=self.hypothesis_passed,
            tolerance=self.tolerance,
            reviewed_by=self.reviewed_by,
            reviewed_at=self.reviewed_at,
            test_digest=self.test_digest,
            test_spec=self.test_spec,
        )


_Record = TypeVar("_Record", CacheRow, Approval, AnnotationRecord)


def _record(cls: type[_Record], d: Mapping[str, Any], **decoded: Any) -> _Record:
    """A table record as ``cls``. A NULL or missing column takes the field's default."""
    stored = {f.name: d[f.name] for f in fields(cls) if d.get(f.name) is not None}
    return cls(**{**stored, **decoded})


def row_from_mapping(d: Mapping[str, Any]) -> CacheRow:
    row = _record(
        CacheRow,
        d,
        param_names=loads_list(d.get("param_names")),
        input_types=loads_list(d.get("input_types")),
        input_categories=loads_list(d.get("input_categories")),
        captures=loads_dict(d.get("captures_json")),
        test_spec=loads_dict(d.get("test_spec_json")),
        rejected_digests=loads_list(d.get("rejected_digests")),
        publish_ready=bool(d.get("publish_ready")),
    )
    if row.hypothesis_passed is not None:
        row.hypothesis_passed = bool(row.hypothesis_passed)
    if row.impl_binary is not None:
        row.impl_binary = bytes(row.impl_binary)  # Spark returns a bytearray
    return row


def approval_from_mapping(d: Mapping[str, Any]) -> Approval:
    return _record(Approval, d, spec=loads_dict(d.get("spec_json")))


def annotation_from_mapping(d: Mapping[str, Any]) -> AnnotationRecord:
    return _record(
        AnnotationRecord,
        d,
        annotations=loads_dict(d.get("annotations_json")),
        author=d.get("author") or "",
    )


class Catalog(Protocol):
    def get(self, udf_key: str) -> Optional[CacheRow]: ...

    def get_local(self, udf_key: str) -> Optional[CacheRow]:
        """This catalog's own row: never a shared-table row (``get`` may fall through)."""
        ...

    def lookup(self, udf_key: str, *, spark: Any = None) -> tuple[str, Optional[CacheRow]]: ...

    def insert_pending(
        self,
        *,
        udf_key: str,
        source_text: str,
        param_names: list[str],
        input_types: list[str],
        input_categories: list[str],
        return_type: str,
        spark_version: str,
        closure_fingerprint: str,
        captures: dict[str, Any],
    ) -> None: ...

    def claim(self, udf_key: str, backend: str) -> Optional[str]: ...

    def mark_success(
        self,
        udf_key: str,
        result: TranspileResult,
        origin: str,
        *,
        hypothesis_passed: bool = True,
        visible: bool = True,
        tolerance: Optional[float] = None,
        test_digest: Optional[str] = None,
        test_spec: Optional[dict] = None,
        claim_token: Optional[str] = None,
    ) -> None: ...

    def promote_success(self, udf_key: str, *, claim_token: Optional[str] = None) -> bool: ...

    def requeue(self, udf_key: str, *, claim_token: Optional[str] = None) -> None: ...

    def mark_failed(
        self,
        udf_key: str,
        error: str,
        *,
        origin: Optional[str] = None,
        model: Optional[str] = None,
        result: Optional[TranspileResult] = None,
        verification_failed: bool = False,
        claim_token: Optional[str] = None,
    ) -> None: ...

    def upsert_success(
        self,
        *,
        udf_key: str,
        source_text: str,
        param_names: list[str],
        input_types: list[str],
        input_categories: list[str],
        return_type: str,
        spark_version: str,
        closure_fingerprint: str,
        captures: dict[str, Any],
        result: TranspileResult,
        origin: str,
        hypothesis_passed: Optional[bool],
        visible: bool = True,
        tolerance: Optional[float] = None,
        reviewed_by: Optional[str] = None,
        reviewed_at: Optional[str] = None,
        test_digest: Optional[str] = None,
        test_spec: Optional[dict] = None,
        publish_ready: bool = False,
        written_back_at: Optional[str] = None,
    ) -> None: ...

    def mark_awaiting_approval(self, udf_key: str, *, claim_token: Optional[str] = None) -> None: ...

    def awaiting_approval(self) -> list[CacheRow]: ...

    def approve(
        self,
        udf_key: str,
        reviewer: str,
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
        reason: str = "",
    ) -> bool: ...

    def reject(
        self,
        udf_key: str,
        reviewer: str,
        reason: str = "",
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
    ) -> bool: ...

    def reclaim_stale(self, timeout_seconds: int, max_retries: int) -> int: ...

    def oldest_pending(self) -> Optional[CacheRow]: ...

    def count(self) -> int: ...

    def record_samples(self, udf_key: str, samples: list[list]) -> None: ...

    def samples_for(self, udf_key: str, limit: int = 32) -> list[list]: ...

    def list_rows(self, status: Optional[str] = None, limit: int = 500) -> list[CacheRow]: ...

    def status_counts(self) -> dict[str, int]: ...

    def annotations_for(self, project: str, code_digest: str) -> Optional[AnnotationRecord]: ...

    def approvals_for(self, code_digest: str, project: Optional[str] = None) -> list[Approval]: ...

    def seed_for(self, project: str, code_digest: str) -> Optional[TranspileResult]: ...

    def fail_seed(self, project: str, code_digest: str, seed: Optional[TranspileResult] = None) -> None: ...

    def set_string_format(self, udf_key: str, index: int, format_name: str) -> None: ...

    def clear_string_format(self, udf_key: str, index: int) -> bool: ...

    def string_formats_for(self, udf_key: str) -> dict[int, str]: ...


# Stored tolerance for a rewrite registered with verify=False: larger than
# any sane session tolerance, so tolerance_serves() refuses to serve it until
# a worker has actually verified the rewrite (then the real, smaller
# tolerance replaces it). None would read as "checked exactly", which an
# unchecked rewrite must never claim.
UNCHECKED_TOLERANCE = 1e308


def configured_tolerance(spark: Any = None) -> float:
    """Session absolute tolerance. Negative or non-numeric values count as 0."""
    try:
        value = conf.get_float(conf.TOLERANCE, spark)
    except (TypeError, ValueError):
        return 0.0
    if value < 0 or value != value:
        return 0.0
    return value


def tolerance_serves(tested: Optional[float], spark: Any = None) -> bool:
    """Whether a rewrite checked at ``tested`` is tight enough for this session.

    Smaller is stricter. A cached rewrite is served only when it was tested at
    a tolerance less than or equal to the configured one; a looser check is
    not reused. Missing ``tested`` is 0, the exact checks from before the column.
    """
    allowed = configured_tolerance(spark)
    if tested is None:
        tested = 0.0
    return tested <= allowed


# Status for a rewrite that passed every automated check but waits on a
# person (requireApproval). Never served, never published, never reclaimed.
AWAITING_APPROVAL = "awaiting_approval"


def payload_digest(row: "CacheRow") -> str:
    """SHA-256 of what a reviewer signs off on: the UDF and the rewrite that would be served.

    Approve/reject take it as ``expected_digest`` so a payload swapped in after
    the reviewer looked is refused instead of approved by key alone.
    """
    binary = hashlib.sha256(row.impl_binary).hexdigest() if row.impl_binary else None
    fields = [
        row.udf_key,
        row.source_text,
        row.input_types,
        row.return_type,
        row.captures,
        row.tolerance,
        row.target_kind,
        row.catalyst_sql,
        row.impl_source,
        row.impl_class,
        row.impl_entry,
        binary,
    ]
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()


def rejection_error(reviewer: str, reason: str = "") -> str:
    text = f"rejected by reviewer {reviewer}"
    return f"{text}: {reason}" if reason else text


def cooldown_active(row: CacheRow, spark: Any = None) -> bool:
    seconds = conf.get_int(conf.FAIL_COOLDOWN, spark)
    failed_at = parse_iso(row.failed_at)
    if failed_at is None:
        return False
    return utc_now() < failed_at + timedelta(seconds=seconds)


def retries_exhausted(row: CacheRow, spark: Any = None) -> bool:
    max_retries = conf.get_int(conf.MAX_RETRIES, spark)
    return row.attempt_count >= max_retries


def infra_failure(row: CacheRow) -> bool:
    """A ``BackendError`` row (CLI crash/timeout/empty output) is transient."""
    return (row.error or "").startswith("BackendError:")


def failure_retry_blocked(row: CacheRow, spark: Any = None) -> bool:
    """Whether a failed row must wait before its next backend attempt.

    Transient infrastructure errors retry immediately during the initial
    MAX_RETRIES burst, then again after each cooldown. Declines and bad
    rewrites stop retrying once that burst is exhausted.
    """
    if infra_failure(row):
        return retries_exhausted(row, spark) and cooldown_active(row, spark)
    return cooldown_active(row, spark) or retries_exhausted(row, spark)


def open_catalog(spark: Any = None, *, sqlite_path: Optional[str] = None) -> Catalog:
    kind = conf.get_value(conf.CATALOG, spark).strip().lower()
    if kind == "sqlite":
        from ai_udf_transpile.catalog.sqlite import SqliteCatalog

        path = sqlite_path or conf.get_value(conf.SQLITE_PATH, spark)
        if not path:
            raise ValueError("sqlite catalog requires spark.sql.experimental.aiUdfTranspile.sqlitePath")
        sqlite = SqliteCatalog(path)
        catalog: Catalog = sqlite
        table = conf.get_value(conf.WRITEBACK_TABLE, spark).strip()
        if table:
            if spark is None:
                logger.warning(
                    "writeback table %s configured but no SparkSession; write-back disabled", table
                )
            else:
                from ai_udf_transpile.catalog.writeback import WritebackCatalog

                fmt = conf.get_value(conf.WRITEBACK_FORMAT, spark)
                threshold = conf.get_int(conf.WRITEBACK_THRESHOLD, spark)
                # A cast: mypy does not match a class that delegates with __getattr__ to a Protocol.
                catalog = cast(
                    Catalog, WritebackCatalog(sqlite, spark, table, fmt.strip().lower(), threshold)
                )
        return catalog
    if kind == "delta":
        from ai_udf_transpile.catalog.delta import DeltaCatalog

        if spark is None:
            raise ValueError("delta catalog requires a SparkSession")
        table = conf.get_value(conf.TABLE, spark)
        return DeltaCatalog(spark, table)
    raise ValueError(f"unknown catalog {kind!r}; use sqlite or delta")
