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

from ai_udf_transpile.catalog import (
    HIT,
    WAIT,
    CacheRow,
    annotation_from_mapping,
    approval_from_mapping,
    dumps,
    iso_now,
    payload_digest,
    tolerance_serves,
)
from ai_udf_transpile.catalog.delta import CACHE_DDL, _ident, _row_from_spark, _sql_str
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.review import AnnotationRecord, Approval

logger = logging.getLogger(__name__)

_FORMATS = {"parquet", "iceberg"}

_DDL = CACHE_DDL + ", code_digest STRING, test_digest STRING, test_spec_json STRING"

# Sibling tables carrying the review records.
_APPROVALS_DDL = """
    project STRING, code_digest STRING, udf_key STRING, scope STRING, decision STRING,
    reviewer STRING, reason STRING, test_digest STRING, payload_digest STRING,
    spec_json STRING, created_at STRING
"""
_ANNOTATIONS_DDL = """
    project STRING, code_digest STRING, annotations_json STRING, author STRING, created_at STRING
"""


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
    rejected_digests remembers the payload past that.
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
                for name, ddl in (
                    (self._approvals_table, _APPROVALS_DDL),
                    (self._annotations_table, _ANNOTATIONS_DDL),
                ):
                    self._spark.sql(f"CREATE TABLE IF NOT EXISTS {name} ({ddl}) USING {self._format}")
                self._reviews_available = True
            except Exception:
                logger.warning(
                    "writeback review tables could not be created; reviews stay local", exc_info=True
                )
            self._sync_reviews()

    # -- write-back ------------------------------------------------------

    def _maybe_flush(self) -> None:
        self._flush_staged(self._threshold)

    def flush(self) -> int:
        """Append every staged verified row now, threshold or not; returns how many.

        For one-off runs (prefill): the threshold batches a long-lived
        session's appends, but a run that exits must not strand rows locally.
        """
        self._sync_reviews()
        return self._flush_staged(1)

    def _flush_staged(self, at_least: int) -> int:
        """Append the staged rows if there are ``at_least`` that many. Fail-open: errors leave them staged."""
        if not self._available:
            return 0
        try:
            with self._flush_lock:
                staged = self._staging.staged_successes()
                if len(staged) < at_least:
                    return 0
                self._flush(staged)
                return len(staged)
        except Exception:
            logger.warning("writeback to %s failed; rows stay staged", self._table, exc_info=True)
            return 0

    def _flush(self, staged: list[CacheRow]) -> None:
        self._append(self._table, _DDL, [_table_tuple(row) for row in staged])
        self._staging.mark_written_back(staged)
        logger.info("wrote back %d verified UDF(s) to %s", len(staged), self._table)

    def _append(self, table: str, ddl: str, rows: list[tuple]) -> None:
        self._spark.createDataFrame(rows, ddl).write.mode("append").saveAsTable(table)

    def _flush_reviews(self) -> None:
        """Append unpublished approvals and annotations. Rare, so no threshold; fail-open."""
        if not self._reviews_available:
            return
        try:
            with self._flush_lock:
                approvals = self._staging.staged_approvals()
                if approvals:
                    self._append(
                        self._approvals_table,
                        _APPROVALS_DDL,
                        [_approval_tuple(a) for a in approvals],
                    )
                    self._staging.mark_review_written_back(approvals=approvals)
                annotations = self._staging.staged_annotations()
                if annotations:
                    rows = [
                        (r.project, r.code_digest, dumps(r.annotations), r.author, r.created_at)
                        for r in annotations
                    ]
                    self._append(self._annotations_table, _ANNOTATIONS_DDL, rows)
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
            found = [
                approval_from_mapping(r.asDict()) for r in self._remote(self._approvals_table, code_digest)
            ]
            self._staging.merge_remote(found, [])

    def _pull_annotations(self, code_digest: Optional[str] = None) -> None:
        if self._reviews_available:
            found = [
                annotation_from_mapping(r.asDict())
                for r in self._remote(self._annotations_table, code_digest)
            ]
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

    def _backfill(self, remote: CacheRow) -> None:
        """Warm the local cache with a remote success; marked written-back so it never echoes."""
        self._staging.upsert_success(**remote.upsert_kwargs(), written_back_at=iso_now())

    def __getattr__(self, name: str) -> Any:
        """Everything not defined here is the local staging catalog's: claims, failures, samples, listings.

        A success too stays local until note_verified, so a rewrite that fails
        the smoke test never reaches the shared table.
        """
        return getattr(self._staging, name)

    # -- hybrid reads ------------------------------------------------------

    def get(self, udf_key: str) -> Optional[CacheRow]:
        row = self._staging.get(udf_key)
        return row if row is not None else self._remote_success(udf_key)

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
                        self._backfill(remote)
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

    # -- writes: staged locally, then maybe flushed ------------------------

    def note_verified(self, udf_key: str) -> None:
        self._staging.mark_publish_ready(udf_key)
        self._maybe_flush()

    def approve(self, udf_key: str, reviewer: str, **kwargs: Any) -> bool:
        # The approved row is publish-ready; append it to the shared table
        # (threshold permitting) so other readers see the sign-off too.
        return self._published(self._staging.approve(udf_key, reviewer, **kwargs))

    def reject(self, udf_key: str, reviewer: str, reason: str = "", **kwargs: Any) -> bool:
        return self._published(self._staging.reject(udf_key, reviewer, reason, **kwargs))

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

    def approvals_for(self, code_digest: str, project: Optional[str] = None) -> list[Approval]:
        """Shared and local decisions, newest first. Unreadable shared tables: local only."""
        try:
            self._pull_approvals(code_digest)
        except Exception:
            logger.warning("shared approvals for %s unreadable; using local", code_digest[:12], exc_info=True)
        return self._staging.approvals_for(code_digest, project)
