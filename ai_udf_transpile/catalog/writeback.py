# SPDX-License-Identifier: Apache-2.0
"""SQLite staging + shared parquet/iceberg write-back hybrid catalog.

Local SQLite stays the hot path (claims, cooldowns, samples). Verified
success rows accumulate as *staged* rows and are appended to a shared
parquet (or iceberg) table once ``writebackThreshold`` of them have
collected; lookups fall through to that table, so other processes and
machines see verified rewrites without waiting on their own backends.

Parquet has no row-level UPDATE, so write-back is append-only and reads
dedupe by latest ``updated_at``. Failed rows stay local: the shared table
carries verified successes only. Every table interaction is fail-open --
a misconfigured or unreachable table never breaks UDF definition.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
from typing import Any, Optional

from ai_udf_transpile.catalog import HIT, WAIT, CacheRow, dumps, loads_dict, payload_digest, tolerance_serves
from ai_udf_transpile.catalog.delta import _ident, _row_from_spark, _sql_str
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.review import DEFAULT_PROJECT, AnnotationRecord, Approval
from ai_udf_transpile.targets import TranspileResult

logger = logging.getLogger(__name__)

_FORMATS = {"parquet", "iceberg"}

# Same columns as the delta catalog's table so rows map 1:1 across catalogs.
_COLUMNS = [
    "udf_key",
    "source_text",
    "param_names",
    "input_types",
    "input_categories",
    "return_type",
    "spark_version",
    "closure_fingerprint",
    "captures_json",
    "status",
    "target_kind",
    "catalyst_sql",
    "impl_source",
    "impl_class",
    "impl_entry",
    "impl_binary",
    "origin",
    "backend",
    "model",
    "error",
    "hypothesis_passed",
    "tolerance",
    "attempt_count",
    "failed_at",
    "claimed_at",
    "created_at",
    "updated_at",
    "reviewed_by",
    "reviewed_at",
    "code_digest",
    "test_digest",
    "test_spec_json",
]

# Sibling tables carrying the review records (all STRING columns).
_APPROVAL_COLUMNS = [
    "project",
    "code_digest",
    "udf_key",
    "scope",
    "decision",
    "reviewer",
    "reason",
    "test_digest",
    "payload_digest",
    "spec_json",
    "created_at",
]
_ANNOTATION_COLUMNS = ["project", "code_digest", "annotations_json", "author", "created_at"]

_DDL = """
    udf_key STRING, source_text STRING, param_names STRING, input_types STRING,
    input_categories STRING, return_type STRING, spark_version STRING,
    closure_fingerprint STRING, captures_json STRING, status STRING,
    target_kind STRING, catalyst_sql STRING, impl_source STRING, impl_class STRING,
    impl_entry STRING, impl_binary BINARY, origin STRING, backend STRING,
    model STRING, error STRING, hypothesis_passed BOOLEAN, tolerance DOUBLE,
    attempt_count INT,
    failed_at STRING, claimed_at STRING, created_at STRING, updated_at STRING,
    reviewed_by STRING, reviewed_at STRING, code_digest STRING, test_digest STRING,
    test_spec_json STRING
"""


def _ddl(columns: list[str]) -> str:
    return ", ".join(f"{c} STRING" for c in columns)


def _approval_tuple(a: Approval) -> tuple:
    return (
        a.project,
        a.code_digest,
        a.udf_key,
        a.scope,
        a.decision,
        a.reviewer,
        a.reason,
        a.test_digest,
        a.payload_digest,
        dumps(a.spec),
        a.created_at,
    )


def _approval_from_spark(rec: Any) -> Approval:
    d = rec.asDict()
    return Approval(
        project=d["project"],
        code_digest=d["code_digest"],
        scope=d["scope"],
        decision=d["decision"],
        reviewer=d["reviewer"],
        udf_key=d.get("udf_key") or "",
        test_digest=d.get("test_digest"),
        payload_digest=d.get("payload_digest"),
        spec=loads_dict(d.get("spec_json")),
        reason=d.get("reason") or "",
        created_at=d.get("created_at"),
    )


def _annotation_from_spark(rec: Any) -> AnnotationRecord:
    d = rec.asDict()
    return AnnotationRecord(
        project=d["project"],
        code_digest=d["code_digest"],
        annotations=loads_dict(d.get("annotations_json")),
        author=d.get("author") or "",
        created_at=d.get("created_at"),
    )


def _table_tuple(row: CacheRow) -> tuple:
    return (
        row.udf_key,
        row.source_text,
        dumps(row.param_names),
        dumps(row.input_types),
        dumps(row.input_categories),
        row.return_type,
        row.spark_version,
        row.closure_fingerprint,
        dumps(row.captures),
        row.status,
        row.target_kind,
        row.catalyst_sql,
        row.impl_source,
        row.impl_class,
        row.impl_entry,
        row.impl_binary,
        row.origin,
        row.backend,
        row.model,
        row.error,
        row.hypothesis_passed,
        row.tolerance,
        int(row.attempt_count or 0),
        row.failed_at,
        row.claimed_at,
        row.created_at,
        row.updated_at,
        row.reviewed_by,
        row.reviewed_at,
        row.code_digest or None,
        row.test_digest,
        dumps(row.test_spec) if row.test_spec else None,
    )


def _untrusted_origin(remote: CacheRow) -> CacheRow:
    """A shared-table row with an approval-exempt origin, renamed so it is not exempt here.

    Anyone who can append to the shared table can write origin='human'; only a
    row registered or translated in this catalog earns the exemption. The
    prefix keeps the provenance for the review script and the backfilled copy.
    """
    from ai_udf_transpile.approval import EXEMPT_ORIGINS

    if remote.origin in EXEMPT_ORIGINS:
        return dataclasses.replace(remote, origin=f"writeback:{remote.origin}")
    return remote


def _payload(row: CacheRow) -> tuple:
    return (row.target_kind, row.catalyst_sql, row.impl_source, row.impl_class)


def _rejected_here(local: Optional[CacheRow], remote: CacheRow) -> bool:
    """The local row holds a reviewer's rejection of the same payload the remote row serves.

    A rejected row keeps its candidate and its reviewed_* stamp (status failed,
    or pending again after the cooldown) until a retry writes a new candidate;
    rejected_digests remembers the payload past that. An approved row is a
    local success and never reaches the remote fallthrough.
    """
    if local is None or local.status == "success":
        return False
    if local.reviewed_at and _payload(local) == _payload(remote):
        return True
    return payload_digest(remote) in local.rejected_digests


class WritebackCatalog:
    """Wraps a SqliteCatalog: staged successes flush to a shared table; reads fall through."""

    _reviews_available = False

    def __init__(self, staging: SqliteCatalog, spark: Any, table: str, fmt: str, threshold: int):
        if fmt not in _FORMATS:
            raise ValueError(f"writeback format must be one of {sorted(_FORMATS)}, not {fmt!r}")
        self._staging = staging
        self._spark = spark
        self._table = _ident(table)
        self._format = fmt
        self._threshold = max(1, int(threshold))
        self._flush_lock = threading.Lock()
        self._available = False
        try:
            self._spark.sql(f"CREATE TABLE IF NOT EXISTS {self._table} ({_DDL}) USING {self._format}")
            for column, ddl_type in (
                ("tolerance", "DOUBLE"),
                ("reviewed_by", "STRING"),
                ("reviewed_at", "STRING"),
                ("code_digest", "STRING"),
                ("test_digest", "STRING"),
                ("test_spec_json", "STRING"),
            ):
                try:
                    self._spark.sql(f"ALTER TABLE {self._table} ADD COLUMN {column} {ddl_type}")
                except Exception:
                    logger.debug("writeback %s column already present", column, exc_info=True)
            self._available = True
        except Exception:
            # e.g. USING iceberg without the iceberg runtime/catalog configured.
            logger.warning(
                "writeback table %s (format %s) could not be created; running local-only",
                self._table,
                self._format,
                exc_info=True,
            )
        if self._available:
            self._approvals_table = _ident(table + "_approvals")
            self._annotations_table = _ident(table + "_annotations")
            try:
                for name, columns in (
                    (self._approvals_table, _APPROVAL_COLUMNS),
                    (self._annotations_table, _ANNOTATION_COLUMNS),
                ):
                    self._spark.sql(
                        f"CREATE TABLE IF NOT EXISTS {name} ({_ddl(columns)}) USING {self._format}"
                    )
                self._reviews_available = True
            except Exception:
                logger.warning(
                    "writeback review tables could not be created; reviews stay local", exc_info=True
                )
            self._sync_reviews()

    # -- write-back ------------------------------------------------------

    def _maybe_flush(self) -> None:
        if not self._available:
            return
        try:
            if len(self._staging.staged_successes()) < self._threshold:
                return
            with self._flush_lock:
                staged = self._staging.staged_successes()
                if len(staged) < self._threshold:
                    return
                self._flush(staged)
        except Exception:
            # Write-back is best-effort: the local row is already a success.
            logger.warning("writeback to %s failed; rows stay staged", self._table, exc_info=True)

    def flush(self) -> int:
        """Append every staged verified row now, threshold or not; returns how many.

        For one-off runs (prefill): the threshold batches a long-lived
        session's appends, but a run that exits must not strand rows locally.
        Fail-open like the threshold flush: errors leave the rows staged.
        """
        if not self._available:
            return 0
        self._sync_reviews()
        try:
            with self._flush_lock:
                staged = self._staging.staged_successes()
                if staged:
                    self._flush(staged)
                return len(staged)
        except Exception:
            logger.warning("writeback to %s failed; rows stay staged", self._table, exc_info=True)
            return 0

    def _flush(self, staged: list[CacheRow]) -> None:
        from pyspark.sql.types import (
            BinaryType,
            BooleanType,
            IntegerType,
            StringType,
            StructField,
            StructType,
        )

        def col_type(name: str) -> Any:
            if name == "impl_binary":
                return BinaryType()
            if name == "hypothesis_passed":
                return BooleanType()
            if name == "tolerance":
                from pyspark.sql.types import DoubleType

                return DoubleType()
            if name == "attempt_count":
                return IntegerType()
            return StringType()

        schema = StructType([StructField(name, col_type(name), True) for name in _COLUMNS])
        df = self._spark.createDataFrame([_table_tuple(row) for row in staged], schema)
        df.write.mode("append").saveAsTable(self._table)
        self._staging.mark_written_back([row.udf_key for row in staged])
        logger.info("wrote back %d verified UDF(s) to %s", len(staged), self._table)

    def _append(self, table: str, columns: list[str], rows: list[tuple]) -> None:
        from pyspark.sql.types import StringType, StructField, StructType

        schema = StructType([StructField(c, StringType(), True) for c in columns])
        self._spark.createDataFrame(rows, schema).write.mode("append").saveAsTable(table)

    def _flush_reviews(self) -> None:
        """Append unpublished approvals and annotations. Rare, so no threshold; fail-open."""
        if not self._reviews_available:
            return
        try:
            with self._flush_lock:
                approvals = self._staging.staged_approvals()
                if approvals:
                    self._append(
                        self._approvals_table, _APPROVAL_COLUMNS, [_approval_tuple(a) for a in approvals]
                    )
                    self._staging.mark_review_written_back(approvals=approvals)
                annotations = self._staging.staged_annotations()
                if annotations:
                    rows = [
                        (r.project, r.code_digest, dumps(r.annotations), r.author, r.created_at)
                        for r in annotations
                    ]
                    self._append(self._annotations_table, _ANNOTATION_COLUMNS, rows)
                    self._staging.mark_review_written_back(annotations=annotations)
        except Exception:
            logger.warning(
                "writeback of review records to %s failed; they stay staged", self._table, exc_info=True
            )

    def _remote(self, table: str, code_digest: Optional[str]) -> list[Any]:
        where = f" WHERE code_digest = {_sql_str(code_digest)}" if code_digest else ""
        return self._spark.sql(f"SELECT * FROM {table}{where}").collect()

    def _pull_approvals(self, code_digest: Optional[str] = None) -> None:
        """Copy shared decisions into staging (marked written back), so local lookups see them. Raises."""
        if self._reviews_available:
            found = [_approval_from_spark(r) for r in self._remote(self._approvals_table, code_digest)]
            self._staging.merge_remote(found, [])

    def _pull_annotations(self, code_digest: Optional[str] = None) -> None:
        if self._reviews_available:
            found = [_annotation_from_spark(r) for r in self._remote(self._annotations_table, code_digest)]
            self._staging.merge_remote([], found)

    def _sync_reviews(self) -> None:
        """Pull what others published, then publish ours. Fail-open."""
        try:
            self._pull_approvals()
            self._pull_annotations()
        except Exception:
            logger.warning("pull of review records from %s failed", self._table, exc_info=True)
        self._flush_reviews()

    def _remote_success(self, udf_key: str) -> Optional[CacheRow]:
        if not self._available:
            return None
        try:
            rows = self._spark.sql(
                f"SELECT * FROM {self._table} "
                f"WHERE udf_key = {_sql_str(udf_key)} AND status = 'success' "
                # Payload columns break same-updated_at ties (rows from
                # before sub-second stamps), so every reader picks the same one.
                "ORDER BY updated_at DESC, created_at DESC, target_kind DESC, catalyst_sql DESC, "
                "impl_source DESC, impl_class DESC, impl_entry DESC LIMIT 1"
            ).collect()
        except Exception:
            logger.debug("writeback lookup against %s failed", self._table, exc_info=True)
            return None
        return _row_from_spark(rows[0]) if rows else None

    def remote_success(self, udf_key: str) -> Optional[CacheRow]:
        """The shared-table row lookup would act on for ``udf_key``; no local side effects."""
        remote = self._remote_success(udf_key)
        return None if remote is None else _untrusted_origin(remote)

    def _backfill(self, remote: CacheRow, *, reviewed: bool = True) -> None:
        """Warm the local cache with a remote success; marked written-back so it never echoes.

        ``reviewed=False`` leaves the remote's review stamp behind: a parked copy is not a local decision.
        """
        result = remote.as_result()
        self._staging.upsert_success(
            udf_key=remote.udf_key,
            source_text=remote.source_text,
            param_names=list(remote.param_names),
            input_types=list(remote.input_types),
            input_categories=list(remote.input_categories),
            return_type=remote.return_type,
            spark_version=remote.spark_version,
            closure_fingerprint=remote.closure_fingerprint,
            captures=dict(remote.captures),
            result=result,
            origin=remote.origin or "writeback",
            hypothesis_passed=remote.hypothesis_passed,
            tolerance=remote.tolerance,
            reviewed_by=remote.reviewed_by if reviewed else None,
            reviewed_at=remote.reviewed_at if reviewed else None,
            test_digest=remote.test_digest,
            test_spec=remote.test_spec,
        )
        self._staging.mark_written_back([remote.udf_key])

    # -- hybrid reads ------------------------------------------------------

    def get(self, udf_key: str) -> Optional[CacheRow]:
        row = self._staging.get(udf_key)
        return row if row is not None else self._remote_success(udf_key)

    def get_local(self, udf_key: str) -> Optional[CacheRow]:
        return self._staging.get(udf_key)

    def lookup(self, udf_key: str, *, spark: Any = None) -> tuple[str, Optional[CacheRow]]:
        kind, row = self._staging.lookup(udf_key, spark=spark)
        if kind == HIT:
            return kind, row
        remote = self._remote_success(udf_key)
        if remote is not None:
            remote = _untrusted_origin(remote)
        if remote is not None and remote.reconstructable() and tolerance_serves(remote.tolerance, spark):
            from ai_udf_transpile.approval import PARK, STALE, gate

            if _rejected_here(row, remote):
                # A reviewer here rejected this exact rewrite; another
                # reader's approval of it does not override that.
                return kind, row

            verdict = gate(remote, spark, self)
            if verdict == STALE:
                # Verified against annotations this project does not have: not ours to serve
                # or park. A local miss goes to this project's own worker.
                return kind, row
            if verdict == PARK:
                # Published before this reader required approval, by a writer that does not,
                # or approved in another project. Not served; park a local copy so a
                # reviewer here can decide.
                if row is None:
                    try:
                        self._backfill(remote, reviewed=False)
                        self._staging.mark_awaiting_approval(udf_key)
                    except Exception:
                        logger.debug("writeback backfill failed for %s", udf_key[:12], exc_info=True)
                        return kind, row
                    return WAIT, self._staging.get(udf_key)
                return kind, row
            if row is None:
                # Pure miss locally: warm the cache. A pending/running local
                # row is left alone -- the in-flight worker's success upserts
                # over it harmlessly.
                try:
                    self._backfill(remote)
                except Exception:
                    logger.debug("writeback backfill failed for %s", udf_key[:12], exc_info=True)
            return HIT, remote
        return kind, row

    # -- writes: delegate, then maybe flush --------------------------------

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
    ) -> None:
        # Staging only. note_verified flushes after reconstruction has passed,
        # so a rewrite that fails the smoke test never reaches the shared table.
        self._staging.mark_success(
            udf_key,
            result,
            origin,
            hypothesis_passed=hypothesis_passed,
            visible=visible,
            tolerance=tolerance,
            test_digest=test_digest,
            test_spec=test_spec,
            claim_token=claim_token,
        )

    def upsert_success(self, **kwargs: Any) -> None:
        self._staging.upsert_success(**kwargs)

    def promote_success(self, udf_key: str, *, claim_token: Optional[str] = None) -> bool:
        return self._staging.promote_success(udf_key, claim_token=claim_token)

    def requeue(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        self._staging.requeue(udf_key, claim_token=claim_token)

    def mark_awaiting_approval(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        self._staging.mark_awaiting_approval(udf_key, claim_token=claim_token)

    def awaiting_approval(self) -> list[CacheRow]:
        return self._staging.awaiting_approval()

    def approve(
        self,
        udf_key: str,
        reviewer: str,
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
        reason: str = "",
    ) -> bool:
        # The approved row is publish-ready; append it to the shared table
        # (threshold permitting) so other readers see the sign-off too.
        return self._published(
            self._staging.approve(
                udf_key, reviewer, expected_digest=expected_digest, project=project, reason=reason
            )
        )

    def reject(
        self,
        udf_key: str,
        reviewer: str,
        reason: str = "",
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
    ) -> bool:
        return self._published(
            self._staging.reject(udf_key, reviewer, reason, expected_digest=expected_digest, project=project)
        )

    # -- review records: staged locally, published to the sibling tables ------

    def _published(self, ok: bool) -> bool:
        if ok:
            self._maybe_flush()
            self._flush_reviews()
        return ok

    def review_tests(self, udf_key: str, reviewer: str, decision: str, **kwargs: Any) -> bool:
        row = self._staging.get(udf_key)
        if row is not None:
            self._pull_annotations(row.code_digest)  # the staleness check needs the shared annotations
        return self._published(self._staging.review_tests(udf_key, reviewer, decision, **kwargs))

    def record_approval(self, approval: Approval) -> Approval:
        recorded = self._staging.record_approval(approval)
        self._flush_reviews()
        return recorded

    def set_annotations(
        self,
        project: str,
        code_digest: str,
        annotations: dict,
        author: str,
        *,
        expected_id: Optional[str] = None,
    ) -> AnnotationRecord:
        if expected_id is not None:
            # The id was read after a pull (annotations_for); compare against the same view.
            self._pull_annotations(code_digest)
        record = self._staging.set_annotations(
            project, code_digest, annotations, author, expected_id=expected_id
        )
        self._flush_reviews()
        return record

    def annotations_for(self, project: str, code_digest: str) -> Optional[AnnotationRecord]:
        """Shared and local records merged; a failed read of tables that exist raises."""
        self._pull_annotations(code_digest)
        return self._staging.annotations_for(project, code_digest)

    def annotation_history(self, project: str, code_digest: str) -> list[AnnotationRecord]:
        return self._staging.annotation_history(project, code_digest)

    def approvals_for(self, code_digest: str, project: Optional[str] = None) -> list[Approval]:
        """Shared and local decisions, newest first. Unreadable shared tables: local only."""
        try:
            self._pull_approvals(code_digest)
        except Exception:
            logger.warning("shared approvals for %s unreadable; using local", code_digest[:12], exc_info=True)
        return self._staging.approvals_for(code_digest, project)

    def put_seed(self, project: str, code_digest: str, result: TranspileResult) -> None:
        self._staging.put_seed(project, code_digest, result)

    def fail_seed(self, project: str, code_digest: str, seed: Optional[TranspileResult] = None) -> None:
        self._staging.fail_seed(project, code_digest, seed)

    def seed_for(self, project: str, code_digest: str) -> Optional[TranspileResult]:
        return self._staging.seed_for(project, code_digest)

    def note_verified(self, udf_key: str) -> None:
        self._staging.mark_publish_ready(udf_key)
        self._maybe_flush()

    # -- local-only concepts: straight delegation --------------------------

    def insert_pending(self, **kwargs: Any) -> None:
        self._staging.insert_pending(**kwargs)

    def claim(self, udf_key: str, backend: str) -> Optional[str]:
        return self._staging.claim(udf_key, backend)

    def mark_failed(self, udf_key: str, error: str, **kwargs: Any) -> None:
        # Failures stay local: the shared table carries verified successes only.
        self._staging.mark_failed(udf_key, error, **kwargs)

    def reclaim_stale(self, timeout_seconds: int, max_retries: int) -> int:
        return self._staging.reclaim_stale(timeout_seconds, max_retries)

    def oldest_pending(self) -> Optional[CacheRow]:
        return self._staging.oldest_pending()

    def count(self) -> int:
        return self._staging.count()

    def list_rows(self, status: Optional[str] = None, limit: int = 500) -> list[CacheRow]:
        """Local staging only; shared-table rows are not listed."""
        return self._staging.list_rows(status, limit)

    def status_counts(self) -> dict[str, int]:
        """Local staging only."""
        return self._staging.status_counts()

    def record_samples(self, udf_key: str, samples: list[list]) -> None:
        self._staging.record_samples(udf_key, samples)

    def samples_for(self, udf_key: str, limit: int = 32) -> list[list]:
        return self._staging.samples_for(udf_key, limit)

    def set_string_format(self, udf_key: str, index: int, format_name: str) -> None:
        self._staging.set_string_format(udf_key, index, format_name)

    def clear_string_format(self, udf_key: str, index: int) -> bool:
        return self._staging.clear_string_format(udf_key, index)

    def string_formats_for(self, udf_key: str) -> dict[int, str]:
        return self._staging.string_formats_for(udf_key)

    @property
    def path(self) -> str:
        return self._staging.path

    def close(self) -> None:
        self._staging.close()
