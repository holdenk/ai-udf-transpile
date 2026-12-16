# SPDX-License-Identifier: Apache-2.0
"""SQLite catalog with real row-level CAS (UPDATE ... WHERE status='pending')."""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from ai_udf_transpile import review
from ai_udf_transpile.catalog import (
    AWAITING_APPROVAL,
    HIT,
    MISS,
    WAIT,
    CacheRow,
    dumps,
    failure_retry_blocked,
    iso_format,
    iso_now,
    loads_dict,
    loads_list,
    payload_digest,
    provisional_visible,
    rejection_error,
    require_digest,
    tolerance_serves,
    utc_now,
)
from ai_udf_transpile.review import (
    APPROVE,
    DEFAULT_PROJECT,
    REJECT,
    REWRITE_FIELDS,
    SCOPE_CODE,
    SCOPE_TESTS,
    AnnotationRecord,
    Approval,
    row_code_digest,
)
from ai_udf_transpile.review import code_digest as _code_digest
from ai_udf_transpile.targets import TranspileResult

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
    udf_key TEXT PRIMARY KEY,
    source_text TEXT,
    param_names TEXT,
    input_types TEXT,
    input_categories TEXT,
    return_type TEXT NOT NULL,
    spark_version TEXT,
    closure_fingerprint TEXT,
    captures_json TEXT,
    status TEXT NOT NULL,
    target_kind TEXT,
    catalyst_sql TEXT,
    impl_source TEXT,
    impl_class TEXT,
    impl_entry TEXT,
    impl_binary BLOB,
    origin TEXT,
    backend TEXT,
    model TEXT,
    error TEXT,
    hypothesis_passed INTEGER,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    verification_retries INTEGER NOT NULL DEFAULT 0,
    failed_at TEXT,
    claimed_at TEXT,
    created_at TEXT,
    updated_at TEXT,
    rejected_digests TEXT,
    claim_token TEXT
)
"""

_SAMPLES_SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    udf_key TEXT NOT NULL,
    args_json TEXT NOT NULL,
    created_at TEXT
)
"""

_STRING_FORMATS_SCHEMA = """
CREATE TABLE IF NOT EXISTS string_formats (
    udf_key TEXT NOT NULL,
    param_index INTEGER NOT NULL,
    format TEXT NOT NULL,
    updated_at TEXT,
    PRIMARY KEY (udf_key, param_index)
)
"""


_APPROVALS_SCHEMA = """
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL,
    code_digest TEXT NOT NULL,
    udf_key TEXT,
    scope TEXT NOT NULL,
    decision TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    reason TEXT,
    test_digest TEXT,
    payload_digest TEXT,
    spec_json TEXT,
    created_at TEXT,
    written_back_at TEXT
)
"""

_ANNOTATIONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY,
    project TEXT NOT NULL,
    code_digest TEXT NOT NULL,
    annotations_json TEXT NOT NULL,
    author TEXT,
    created_at TEXT,
    written_back_at TEXT
)
"""

_SEEDS_SCHEMA = """
CREATE TABLE IF NOT EXISTS seeds (
    project TEXT NOT NULL,
    code_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT,
    failed_at TEXT,
    PRIMARY KEY (project, code_digest)
)
"""

_REVIEW_DDL = (
    _APPROVALS_SCHEMA,
    _ANNOTATIONS_SCHEMA,
    _SEEDS_SCHEMA,
    "CREATE INDEX IF NOT EXISTS approvals_by_code ON approvals (code_digest, project)",
    "CREATE INDEX IF NOT EXISTS annotations_by_code ON annotations (project, code_digest)",
)


def _approval_from_sql(raw: sqlite3.Row) -> Approval:
    return Approval(
        project=raw["project"],
        code_digest=raw["code_digest"],
        scope=raw["scope"],
        decision=raw["decision"],
        reviewer=raw["reviewer"],
        udf_key=raw["udf_key"] or "",
        test_digest=raw["test_digest"],
        payload_digest=raw["payload_digest"],
        spec=loads_dict(raw["spec_json"]),
        reason=raw["reason"] or "",
        created_at=raw["created_at"],
        id=raw["id"],
    )


def _annotation_from_sql(raw: sqlite3.Row) -> AnnotationRecord:
    return AnnotationRecord(
        project=raw["project"],
        code_digest=raw["code_digest"],
        annotations=loads_dict(raw["annotations_json"]),
        author=raw["author"] or "",
        created_at=raw["created_at"],
        id=raw["id"],
    )


def _row_from_sql(raw: sqlite3.Row) -> CacheRow:
    hyp = raw["hypothesis_passed"]
    keys = set(raw.keys())
    row = CacheRow(
        udf_key=raw["udf_key"],
        source_text=raw["source_text"] or "",
        param_names=loads_list(raw["param_names"]),
        input_types=loads_list(raw["input_types"]),
        input_categories=loads_list(raw["input_categories"]),
        return_type=raw["return_type"] or "",
        spark_version=raw["spark_version"] or "",
        closure_fingerprint=raw["closure_fingerprint"] or "",
        captures=loads_dict(raw["captures_json"]),
        status=raw["status"],
        target_kind=raw["target_kind"],
        catalyst_sql=raw["catalyst_sql"],
        impl_source=raw["impl_source"],
        impl_class=raw["impl_class"],
        impl_entry=raw["impl_entry"],
        impl_binary=raw["impl_binary"],
        origin=raw["origin"],
        backend=raw["backend"],
        model=raw["model"] if "model" in keys else None,
        error=raw["error"],
        hypothesis_passed=None if hyp is None else bool(hyp),
        tolerance=(None if "tolerance" not in keys or raw["tolerance"] is None else float(raw["tolerance"])),
        attempt_count=int(raw["attempt_count"] or 0),
        verification_retries=int(raw["verification_retries"] or 0),
        failed_at=raw["failed_at"],
        claimed_at=raw["claimed_at"],
        created_at=raw["created_at"],
        updated_at=raw["updated_at"],
        written_back_at=raw["written_back_at"] if "written_back_at" in keys else None,
        publish_ready=bool(raw["publish_ready"]) if "publish_ready" in keys else False,
        reviewed_by=raw["reviewed_by"] if "reviewed_by" in keys else None,
        reviewed_at=raw["reviewed_at"] if "reviewed_at" in keys else None,
        code_digest=(raw["code_digest"] if "code_digest" in keys else None) or "",
        test_digest=raw["test_digest"] if "test_digest" in keys else None,
        test_spec=loads_dict(raw["test_spec_json"]) if "test_spec_json" in keys else {},
        rejected_digests=loads_list(raw["rejected_digests"]) if "rejected_digests" in keys else [],
        claim_token=raw["claim_token"] if "claim_token" in keys else None,
    )
    row.code_digest = row.code_digest or row_code_digest(row)
    return row


def _seed_payload(result: TranspileResult) -> str:
    return dumps({f: getattr(result, f) for f in REWRITE_FIELDS})


def _owned(claim_token: Optional[str]) -> tuple[str, tuple]:
    """WHERE suffix for a worker write: only while its claim still holds the row."""
    if claim_token is None:
        return "", ()
    return " AND claim_token = ?", (claim_token,)


class SqliteCatalog:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute(_SCHEMA)
        self._conn.execute(_SAMPLES_SCHEMA)
        for ddl in _REVIEW_DDL:
            self._conn.execute(ddl)
        self._conn.execute(_STRING_FORMATS_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after the first schema version."""
        with self._lock:
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(cache)")}
            if "model" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN model TEXT")
            if "written_back_at" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN written_back_at TEXT")
            if "publish_ready" not in cols:
                # 0 until reconstruction has passed. Write-back flushes only 1s,
                # so a success that is still being smoke-tested is not published.
                # Rows that were already success before this column existed were
                # the old flush queue; keep them publishable.
                self._conn.execute("ALTER TABLE cache ADD COLUMN publish_ready INTEGER NOT NULL DEFAULT 0")
                self._conn.execute("UPDATE cache SET publish_ready = 1 WHERE status = 'success'")
            if "tolerance" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN tolerance REAL")
            if "reviewed_by" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN reviewed_by TEXT")
            if "reviewed_at" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN reviewed_at TEXT")
            if "verification_retries" not in cols:
                self._conn.execute(
                    "ALTER TABLE cache ADD COLUMN verification_retries INTEGER NOT NULL DEFAULT 0"
                )
            for column in ("code_digest", "test_digest", "test_spec_json"):
                if column not in cols:
                    self._conn.execute(f"ALTER TABLE cache ADD COLUMN {column} TEXT")
            self._conn.execute("CREATE INDEX IF NOT EXISTS cache_code_digest ON cache (code_digest)")
            # Skeleton tables (no source to hash) have nothing to backfill.
            todo = (
                self._conn.execute("SELECT * FROM cache WHERE code_digest IS NULL").fetchall()
                if "source_text" in cols
                else []
            )
            self._conn.executemany(
                "UPDATE cache SET code_digest = ? WHERE udf_key = ?",
                [(r.code_digest, r.udf_key) for r in map(_row_from_sql, todo)],
            )
            if "rejected_digests" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN rejected_digests TEXT")
            if "claim_token" not in cols:
                self._conn.execute("ALTER TABLE cache ADD COLUMN claim_token TEXT")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _fetch(self, udf_key: str) -> Optional[CacheRow]:
        cur = self._conn.execute("SELECT * FROM cache WHERE udf_key = ?", (udf_key,))
        raw = cur.fetchone()
        return _row_from_sql(raw) if raw else None

    def get(self, udf_key: str) -> Optional[CacheRow]:
        with self._lock:
            return self._fetch(udf_key)

    def get_local(self, udf_key: str) -> Optional[CacheRow]:
        return self.get(udf_key)

    def lookup(self, udf_key: str, *, spark: Any = None) -> tuple[str, Optional[CacheRow]]:
        from ai_udf_transpile.approval import PARK, SERVE, STALE, gate

        with self._lock:
            row = self._fetch(udf_key)
            if row is None:
                return MISS, None
            if row.status == "provisional":
                if provisional_visible():
                    return HIT, row
                return WAIT, row
            if row.reconstructable():
                # Looser than this session allows, or tested against other annotations: recheck.
                verdict = gate(row, spark, self) if tolerance_serves(row.tolerance, spark) else STALE
                if verdict == SERVE:
                    return HIT, row
                if verdict == PARK:
                    # requireApproval covers this row (turned on after it was verified,
                    # or this project never approved it): park it.
                    self._park_for_approval(udf_key, from_status="success")
                    return WAIT, self._fetch(udf_key)
                now = iso_now()
                self._conn.execute(
                    "UPDATE cache SET status = 'pending', error = NULL, publish_ready = 0, "
                    "written_back_at = NULL, updated_at = ? "
                    "WHERE udf_key = ? AND status = 'success'",
                    (now, udf_key),
                )
                return WAIT, self._fetch(udf_key)
            if row.status == AWAITING_APPROVAL:
                released = self._release_parked(row, spark)
                if released is not None:
                    return HIT, released
                if not tolerance_serves(row.tolerance, spark) or gate(row, spark, self) == STALE:
                    # Parked under tests this project does not give (another project's
                    # annotations, a looser tolerance): verify again, as a served row would.
                    self._conn.execute(
                        "UPDATE cache SET status = 'pending', error = NULL, publish_ready = 0, "
                        "written_back_at = NULL, updated_at = ? "
                        "WHERE udf_key = ? AND status = ?",
                        (iso_now(), udf_key, AWAITING_APPROVAL),
                    )
                    return WAIT, self._fetch(udf_key)
            if row.status in {"pending", "running"}:
                return WAIT, row
            if row.status == "failed":
                if failure_retry_blocked(row, spark):
                    return WAIT, row
                now = iso_now()
                self._conn.execute(
                    "UPDATE cache SET status = 'pending', error = NULL, updated_at = ? "
                    "WHERE udf_key = ? AND status = 'failed'",
                    (now, udf_key),
                )
                return WAIT, self._fetch(udf_key)
            return WAIT, row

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
    ) -> None:
        if not return_type or not input_types or len(input_types) != len(param_names):
            raise ValueError("insert_pending requires known input_types and return_type")
        now = iso_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO cache (
                    udf_key, source_text, param_names, input_types, input_categories,
                    return_type, spark_version, closure_fingerprint, captures_json,
                    status, attempt_count, created_at, updated_at, code_digest
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?, ?)
                """,
                (
                    udf_key,
                    source_text,
                    dumps(param_names),
                    dumps(input_types),
                    dumps(input_categories),
                    return_type,
                    spark_version,
                    closure_fingerprint,
                    dumps(captures),
                    now,
                    now,
                    _code_digest(source_text, param_names, input_types, return_type, closure_fingerprint),
                ),
            )

    def claim(self, udf_key: str, backend: str) -> Optional[str]:
        """CAS a pending row to running; the attempt's claim token, or None if not claimed."""
        now = iso_now()
        token = uuid.uuid4().hex
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    UPDATE cache
                    SET status = 'running',
                        claimed_at = ?,
                        backend = ?,
                        attempt_count = attempt_count + 1,
                        claim_token = ?,
                        updated_at = ?
                    WHERE udf_key = ? AND status = 'pending'
                    """,
                    (now, backend, token, now, udf_key),
                )
                self._conn.execute("COMMIT")
                return token if cur.rowcount == 1 else None
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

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
        now = iso_now()
        # Hidden until promote_success: lookup on other threads keeps the Python UDF.
        status = "success" if visible else "provisional"
        owned, owned_args = _owned(claim_token)
        # A provisional row restarts its claim clock (as in Delta): kept from
        # claim(), a slow verify left the smoke test no time before reclaim.
        with self._lock:
            self._conn.execute(
                """
                UPDATE cache SET
                    status = ?,
                    target_kind = ?,
                    catalyst_sql = ?,
                    impl_source = ?,
                    impl_class = ?,
                    impl_entry = ?,
                    impl_binary = ?,
                    origin = ?,
                    model = ?,
                    hypothesis_passed = ?,
                    tolerance = ?,
                    test_digest = ?,
                    test_spec_json = ?,
                    error = NULL,
                    failed_at = NULL,
                    publish_ready = 0,
                    written_back_at = NULL,
                    reviewed_by = NULL,
                    reviewed_at = NULL,
                    claimed_at = CASE WHEN ? THEN NULL ELSE ? END,
                    claim_token = CASE WHEN ? THEN NULL ELSE claim_token END,
                    updated_at = ?
                WHERE udf_key = ?"""
                + owned,
                (
                    status,
                    result.kind,
                    result.sql,
                    result.impl_source,
                    result.class_name,
                    result.entry,
                    result.binary,
                    origin,
                    result.model,
                    1 if hypothesis_passed else 0,
                    tolerance,
                    test_digest,
                    dumps(test_spec) if test_spec else None,
                    1 if visible else 0,
                    now,
                    1 if visible else 0,
                    now,
                    udf_key,
                    *owned_args,
                ),
            )

    def promote_success(self, udf_key: str, *, claim_token: Optional[str] = None) -> bool:
        """Make a provisional row visible. No-op (False) unless status is provisional
        and, with a token, the claim still holds the row."""
        now = iso_now()
        owned, owned_args = _owned(claim_token)
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE cache SET status = 'success', claimed_at = NULL, claim_token = NULL, updated_at = ?
                WHERE udf_key = ? AND status = 'provisional'"""
                + owned,
                (now, udf_key, *owned_args),
            )
            return cur.rowcount == 1

    def requeue(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        """Back to pending: a worker's result was verified against tests that changed under it.
        With a token, only while that worker's claim still holds the row."""
        owned, owned_args = _owned(claim_token)
        with self._lock:
            self._conn.execute(
                "UPDATE cache SET status = 'pending', claimed_at = NULL, claim_token = NULL, "
                "publish_ready = 0, updated_at = ? "
                "WHERE udf_key = ? AND status IN ('running', 'provisional')" + owned,
                (iso_now(), udf_key, *owned_args),
            )

    def mark_publish_ready(self, udf_key: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE cache SET publish_ready = 1
                WHERE udf_key = ? AND status = 'success'
                """,
                (udf_key,),
            )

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
    ) -> None:
        """Failed rows keep the rejected candidate: a decline produced nothing,
        but a rewrite that failed Hypothesis is half the story.

        ``verification_failed`` counts it in ``verification_retries``."""
        now = iso_now()
        owned, owned_args = _owned(claim_token)
        with self._lock:
            self._conn.execute(
                """
                UPDATE cache SET
                    status = 'failed',
                    error = ?,
                    failed_at = ?,
                    claimed_at = NULL,
                    claim_token = NULL,
                    hypothesis_passed = 0,
                    publish_ready = 0,
                    verification_retries = verification_retries + ?,
                    origin = COALESCE(?, origin),
                    model = COALESCE(?, model),
                    target_kind = COALESCE(?, target_kind),
                    catalyst_sql = COALESCE(?, catalyst_sql),
                    impl_source = COALESCE(?, impl_source),
                    impl_class = COALESCE(?, impl_class),
                    updated_at = ?
                WHERE udf_key = ?"""
                + owned,
                (
                    error,
                    now,
                    int(verification_failed),
                    origin,
                    model,
                    result.kind if result else None,
                    result.sql if result else None,
                    result.impl_source if result else None,
                    result.class_name if result else None,
                    now,
                    udf_key,
                    *owned_args,
                ),
            )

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
    ) -> None:
        """``publish_ready`` / ``written_back_at`` are for putting a row back as it
        was; a new payload is neither checked for publishing nor published."""
        if not return_type or not input_types:
            raise ValueError("upsert_success requires known types")
        now = iso_now()
        hyp = None if hypothesis_passed is None else (1 if hypothesis_passed else 0)
        status = "success" if visible else "provisional"
        claimed = None if visible else now
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cache (
                    udf_key, source_text, param_names, input_types, input_categories,
                    return_type, spark_version, closure_fingerprint, captures_json,
                    status, target_kind, catalyst_sql, impl_source, impl_class,
                    impl_entry, impl_binary, origin, model, hypothesis_passed, tolerance,
                    reviewed_by, reviewed_at, code_digest, test_digest, test_spec_json,
                    attempt_count, claimed_at, created_at, updated_at,
                    publish_ready, written_back_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    0, ?, ?, ?, ?, ?
                )
                ON CONFLICT(udf_key) DO UPDATE SET
                    source_text = excluded.source_text,
                    param_names = excluded.param_names,
                    input_types = excluded.input_types,
                    input_categories = excluded.input_categories,
                    return_type = excluded.return_type,
                    spark_version = excluded.spark_version,
                    closure_fingerprint = excluded.closure_fingerprint,
                    captures_json = excluded.captures_json,
                    status = excluded.status,
                    target_kind = excluded.target_kind,
                    catalyst_sql = excluded.catalyst_sql,
                    impl_source = excluded.impl_source,
                    impl_class = excluded.impl_class,
                    impl_entry = excluded.impl_entry,
                    impl_binary = excluded.impl_binary,
                    origin = excluded.origin,
                    model = excluded.model,
                    hypothesis_passed = excluded.hypothesis_passed,
                    tolerance = excluded.tolerance,
                    reviewed_by = excluded.reviewed_by,
                    reviewed_at = excluded.reviewed_at,
                    code_digest = excluded.code_digest,
                    test_digest = excluded.test_digest,
                    test_spec_json = excluded.test_spec_json,
                    error = NULL,
                    failed_at = NULL,
                    publish_ready = excluded.publish_ready,
                    written_back_at = excluded.written_back_at,
                    claimed_at = excluded.claimed_at,
                    claim_token = NULL,
                    updated_at = excluded.updated_at
                """,
                (
                    udf_key,
                    source_text,
                    dumps(param_names),
                    dumps(input_types),
                    dumps(input_categories),
                    return_type,
                    spark_version,
                    closure_fingerprint,
                    dumps(captures),
                    status,
                    result.kind,
                    result.sql,
                    result.impl_source,
                    result.class_name,
                    result.entry,
                    result.binary,
                    origin,
                    result.model,
                    hyp,
                    tolerance,
                    reviewed_by,
                    reviewed_at,
                    _code_digest(source_text, param_names, input_types, return_type, closure_fingerprint),
                    test_digest,
                    dumps(test_spec) if test_spec else None,
                    claimed,
                    now,
                    now,
                    1 if publish_ready else 0,
                    written_back_at,
                ),
            )

    # -- manual approval ---------------------------------------------------

    def _park_for_approval(
        self, udf_key: str, *, from_status: str, claim_token: Optional[str] = None
    ) -> None:
        now = iso_now()
        owned, owned_args = _owned(claim_token)
        self._conn.execute(
            "UPDATE cache SET status = ?, claimed_at = NULL, claim_token = NULL, publish_ready = 0, "
            "updated_at = ? WHERE udf_key = ? AND status = ?" + owned,
            (AWAITING_APPROVAL, now, udf_key, from_status, *owned_args),
        )

    def _release_parked(self, row: CacheRow, spark: Any) -> Optional[CacheRow]:
        """Serve a parked row once this project's decisions approve its current tests.

        Decisions arrive by review-file import, ``merge_remote`` or another process, not only
        through ``review_tests``. "Approval not required" is not an approval: that never releases.
        The check is repeated under the write lock; returns the released row.
        """
        from ai_udf_transpile.approval import SERVE, gate, row_approval_reasons

        def approved(r: Optional[CacheRow]) -> bool:
            return (
                r is not None
                and r.status == AWAITING_APPROVAL
                and bool(r.test_digest)
                and tolerance_serves(r.tolerance, spark)
                and bool(row_approval_reasons(r, spark))
                and gate(r, spark, self) == SERVE
            )

        if not approved(row):
            return None
        with self._immediate():
            if not approved(self._fetch(row.udf_key)):
                return None
            if not self._apply(row.udf_key, APPROVE, "", "", stamp=False):
                return None
            logger.info("served parked row %s: this project approved its tests", row.udf_key[:12])
            return self._fetch(row.udf_key)

    def mark_awaiting_approval(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        """Park a verified rewrite for review. Accepts provisional (worker) or success rows."""
        with self._lock:
            self._park_for_approval(udf_key, from_status="provisional", claim_token=claim_token)
            self._park_for_approval(udf_key, from_status="success", claim_token=claim_token)

    def awaiting_approval(self) -> list[CacheRow]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM cache WHERE status = ? ORDER BY updated_at ASC, udf_key ASC",
                (AWAITING_APPROVAL,),
            )
            return [_row_from_sql(raw) for raw in cur.fetchall()]

    @contextmanager
    def _immediate(self) -> Iterator[None]:
        """One write transaction; IMMEDIATE takes the lock now so no other process slips in mid-check."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def _apply(self, udf_key: str, decision: str, reviewer: str, reason: str, *, stamp: bool) -> bool:
        """Serve (approve) or fail (reject) the row if it is parked.

        ``stamp`` (code scope) records the reviewer on the row; the gate reads decisions, not the stamp.
        """
        now = iso_now()
        who = (reviewer, now) if stamp else (None, None)
        if decision == APPROVE:
            sql = """
                UPDATE cache SET status = 'success', reviewed_by = ?, reviewed_at = ?,
                    publish_ready = 1, written_back_at = NULL, error = NULL, updated_at = ?
                WHERE udf_key = ? AND status = ?
                """
            args: tuple = (*who, now, udf_key, AWAITING_APPROVAL)
        else:
            sql = """
                UPDATE cache SET status = 'failed', error = ?, failed_at = ?, reviewed_by = ?,
                    reviewed_at = ?, publish_ready = 0, updated_at = ?
                WHERE udf_key = ? AND status = ?
                """
            args = (rejection_error(reviewer, reason), now, *who, now, udf_key, AWAITING_APPROVAL)
        row = self._fetch(udf_key) if decision == REJECT else None
        ok = self._conn.execute(sql, args).rowcount == 1
        if ok and row is not None and stamp:
            # Code scope only: "these tests are insufficient" says nothing against the payload.
            # Outlives retries: a retry's candidate replaces the payload and the review
            # stamp, but this payload stays rejected (the shared table cannot re-serve it).
            digests = list(dict.fromkeys([*row.rejected_digests, payload_digest(row)]))
            self._conn.execute(
                "UPDATE cache SET rejected_digests = ? WHERE udf_key = ?", (dumps(digests), udf_key)
            )
        return ok

    def _record_decision(
        self, row: CacheRow, project: str, scope: str, decision: str, reviewer: str, reason: str
    ) -> Approval:
        return self.record_approval(
            Approval(
                project=project,
                code_digest=row.code_digest,
                scope=scope,
                decision=decision,
                reviewer=reviewer,
                udf_key=row.udf_key,
                test_digest=row.test_digest,
                payload_digest=payload_digest(row),
                spec=row.test_spec,
                reason=reason,
            )
        )

    def _review(
        self,
        udf_key: str,
        decision: str,
        reviewer: str,
        reason: str,
        expected_digest: str,
        project: str,
    ) -> bool:
        """Code-scope review, only if the row still has the payload the reviewer saw."""
        require_digest(expected_digest)
        with self._immediate():
            row = self._fetch(udf_key)
            ok = (row is not None and payload_digest(row) == expected_digest) and self._apply(
                udf_key, decision, reviewer, reason, stamp=True
            )
            if ok and row is not None:
                self._record_decision(row, project, SCOPE_CODE, decision, reviewer, reason)
            return ok

    def approve(
        self,
        udf_key: str,
        reviewer: str,
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
        reason: str = "",
    ) -> bool:
        """Serve a parked rewrite. Clears written_back_at so the approved row is re-published."""
        return self._review(udf_key, APPROVE, reviewer, reason, expected_digest, project)

    def reject(
        self,
        udf_key: str,
        reviewer: str,
        reason: str = "",
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
    ) -> bool:
        """Fail a parked rewrite (candidate kept). The normal cooldown/maxRetries apply."""
        return self._review(udf_key, REJECT, reviewer, reason, expected_digest, project)

    def review_tests(
        self,
        udf_key: str,
        reviewer: str,
        decision: str,
        *,
        project: str,
        expected_test_digest: str,
        expected_digest: Optional[str] = None,
        reason: str = "",
    ) -> bool:
        """Record a decision on the row's tests in ``project``; False if the row is not what was reviewed.

        Refused when the row has no tests, they are not the ones shown, they are stale under the
        project's annotations, or the payload pin (when given) differs. Recorded whatever the row's
        status; only a parked row is served (approve) or failed (reject).
        """
        with self._immediate():
            row = self._fetch(udf_key)
            if row is None or not row.test_digest or row.test_digest != expected_test_digest:
                return False
            recorded = self.annotations_for(project, row.code_digest)
            if row.test_digest != review.current_digest(row, recorded.annotations if recorded else {}):
                return False
            if expected_digest is not None and payload_digest(row) != expected_digest:
                return False
            self._record_decision(row, project, SCOPE_TESTS, decision, reviewer, reason)
            if row.status == AWAITING_APPROVAL:
                self._apply(udf_key, decision, reviewer, reason, stamp=False)
            return True

    def record_approval(self, approval: Approval, *, written_back: bool = False) -> Approval:
        """Append a decision; fills ``id`` and (if unset) ``created_at`` on ``approval`` and returns it."""
        approval.created_at = approval.created_at or review.now()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO approvals (project, code_digest, udf_key, scope, decision, reviewer, reason,
                    test_digest, payload_digest, spec_json, created_at, written_back_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval.project,
                    approval.code_digest,
                    approval.udf_key,
                    approval.scope,
                    approval.decision,
                    approval.reviewer,
                    approval.reason,
                    approval.test_digest,
                    approval.payload_digest,
                    dumps(approval.spec),
                    approval.created_at,
                    iso_now() if written_back else None,
                ),
            )
        approval.id = cur.lastrowid
        return approval

    def approvals_for(self, code_digest: str, project: Optional[str] = None) -> list[Approval]:
        """Newest first."""
        sql = "SELECT * FROM approvals WHERE code_digest = ?"
        args: tuple = (code_digest,)
        if project is not None:
            sql, args = sql + " AND project = ?", (code_digest, project)
        with self._lock:
            return [
                _approval_from_sql(r)
                for r in self._conn.execute(sql + " ORDER BY created_at DESC, id DESC", args)
            ]

    # -- annotations -------------------------------------------------------

    def _add_annotations(
        self,
        project: str,
        code_digest: str,
        annotations: dict,
        author: str,
        created_at: str,
        synced: bool,
        expected_id: Optional[str] = None,
    ) -> AnnotationRecord:
        """Append a record. If that changes this project's tests, rows verified against the old ones
        (parked, or mid-verification) restart; a notes edit or an older record leaves them be.

        ``expected_id``: the id of the newest record the caller saw ("" for none); otherwise
        AnnotationConflict, checked in the same transaction as the write."""
        with self._immediate():
            before = self.annotations_for(project, code_digest)
            if expected_id is not None and (str(before.id) if before else "") != expected_id:
                raise review.AnnotationConflict(f"annotations for {code_digest[:12]} changed since read")
            cur = self._conn.execute(
                "INSERT INTO annotations (project, code_digest, annotations_json, author, created_at, "
                "written_back_at) VALUES (?, ?, ?, ?, ?, ?)",
                (project, code_digest, dumps(annotations), author, created_at, iso_now() if synced else None),
            )
            after = self.annotations_for(project, code_digest)
            if review.test_annotations(before.annotations if before else {}) != review.test_annotations(
                after.annotations if after else {}
            ):
                self._conn.execute(
                    "UPDATE cache SET status = 'pending', attempt_count = 0, verification_retries = 0, "
                    "claimed_at = NULL, claim_token = NULL, error = NULL, "
                    "publish_ready = 0, test_digest = NULL, test_spec_json = NULL, updated_at = ? "
                    "WHERE code_digest = ? AND status IN (?, 'provisional')",
                    (iso_now(), code_digest, AWAITING_APPROVAL),
                )
        return AnnotationRecord(project, code_digest, annotations, author, created_at, cur.lastrowid)

    def set_annotations(
        self,
        project: str,
        code_digest: str,
        annotations: dict,
        author: str,
        *,
        expected_id: Optional[str] = None,
    ) -> AnnotationRecord:
        """Append annotations (the caller validates). If the tests change, parked rewrites go back
        to pending with a fresh budget. ``expected_id``: see ``_add_annotations``."""
        return self._add_annotations(
            project, code_digest, annotations, author, review.now(), False, expected_id
        )

    def annotation_history(self, project: str, code_digest: str) -> list[AnnotationRecord]:
        """Newest first."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM annotations WHERE project = ? AND code_digest = ? "
                "ORDER BY created_at DESC, id DESC",
                (project, code_digest),
            )
            return [_annotation_from_sql(r) for r in cur]

    def annotations_for(self, project: str, code_digest: str) -> Optional[AnnotationRecord]:
        history = self.annotation_history(project, code_digest)
        return history[0] if history else None

    def merge_remote(self, approvals: list[Approval], annotations: list[AnnotationRecord]) -> None:
        """Add records another process published (marked written back); ones already here are skipped."""
        total = len(approvals) + len(annotations)
        approvals = [a for a in approvals if review.datable(a.created_at)]
        annotations = [r for r in annotations if review.datable(r.created_at)]
        if skipped := total - len(approvals) - len(annotations):
            logger.warning("skipping %d shared review records with no time or a future one", skipped)
        with self._lock:
            digests = {a.code_digest for a in approvals}
            known = {x.identity() for d in digests for x in self.approvals_for(d)}
            for a in approvals:
                if a.identity() not in known:
                    self.record_approval(a, written_back=True)
            keys = {(r.project, r.code_digest) for r in annotations}
            seen = {x.identity() for k in keys for x in self.annotation_history(*k)}
            for r in annotations:
                if r.identity() not in seen:
                    self._add_annotations(
                        r.project, r.code_digest, r.annotations, r.author, r.created_at or "", True
                    )

    # -- seeds -------------------------------------------------------------

    def put_seed(self, project: str, code_digest: str, result: TranspileResult) -> None:
        """A rewrite imported from a review file. The same payload again changes nothing, failure included."""
        payload = _seed_payload(result)
        with self._lock:
            self._conn.execute(
                "INSERT INTO seeds (project, code_digest, payload_json, created_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT (project, code_digest) DO UPDATE SET payload_json = excluded.payload_json, "
                "created_at = excluded.created_at, failed_at = NULL "
                "WHERE payload_json != excluded.payload_json",
                (project, code_digest, payload, iso_now()),
            )

    def seed_for(self, project: str, code_digest: str) -> Optional[TranspileResult]:
        with self._lock:
            raw = self._conn.execute(
                "SELECT payload_json FROM seeds WHERE project = ? AND code_digest = ? AND failed_at IS NULL",
                (project, code_digest),
            ).fetchone()
        return TranspileResult(**loads_dict(raw[0])) if raw else None

    def fail_seed(self, project: str, code_digest: str, seed: Optional[TranspileResult] = None) -> None:
        """The seed did not verify here: never serve it again unless the file changes it.

        With ``seed`` (as ``seed_for`` returned it), only while that is still the stored payload:
        a replacement imported meanwhile has not been tried yet."""
        only, only_args = ("", ()) if seed is None else (" AND payload_json = ?", (_seed_payload(seed),))
        with self._lock:
            self._conn.execute(
                "UPDATE seeds SET failed_at = ? WHERE project = ? AND code_digest = ?" + only,
                (iso_now(), project, code_digest, *only_args),
            )

    # -- write-back staging ------------------------------------------------

    def staged_approvals(self) -> list[Approval]:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM approvals WHERE written_back_at IS NULL ORDER BY id")
            return [_approval_from_sql(r) for r in cur]

    def staged_annotations(self) -> list[AnnotationRecord]:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM annotations WHERE written_back_at IS NULL ORDER BY id")
            return [_annotation_from_sql(r) for r in cur]

    def mark_review_written_back(
        self, approvals: Sequence[Approval] = (), annotations: Sequence[AnnotationRecord] = ()
    ) -> None:
        now = iso_now()
        with self._lock:
            for table, records in (("approvals", approvals), ("annotations", annotations)):
                self._conn.executemany(
                    f"UPDATE {table} SET written_back_at = ? WHERE id = ?", [(now, r.id) for r in records]
                )

    def reclaim_stale(self, timeout_seconds: int, max_retries: int) -> int:
        from datetime import timedelta

        cutoff = iso_format(utc_now() - timedelta(seconds=timeout_seconds))
        now = iso_now()
        with self._lock:
            pending = self._conn.execute(
                """
                UPDATE cache
                SET status = 'pending', claimed_at = NULL, claim_token = NULL, updated_at = ?
                WHERE status IN ('running', 'provisional')
                  AND (claimed_at IS NULL OR claimed_at < ?)
                  AND attempt_count < ?
                """,
                (now, cutoff, max_retries),
            )
            failed = self._conn.execute(
                """
                UPDATE cache
                SET status = 'failed', failed_at = ?, claimed_at = NULL, claim_token = NULL, updated_at = ?,
                    error = COALESCE(error, 'stale running claim exhausted retries')
                WHERE status IN ('running', 'provisional')
                  AND (claimed_at IS NULL OR claimed_at < ?)
                  AND attempt_count >= ?
                """,
                (now, now, cutoff, max_retries),
            )
            return int(pending.rowcount + failed.rowcount)

    def oldest_pending(self) -> Optional[CacheRow]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM cache WHERE status = 'pending' ORDER BY created_at ASC LIMIT 1"
            )
            raw = cur.fetchone()
            return _row_from_sql(raw) if raw else None

    def count(self) -> int:
        with self._lock:
            cur = self._conn.execute("SELECT COUNT(*) FROM cache")
            return int(cur.fetchone()[0])

    def list_rows(self, status: Optional[str] = None, limit: int = 500) -> list[CacheRow]:
        where, args = ("WHERE status = ? ", (status,)) if status else ("", ())
        with self._lock:
            cur = self._conn.execute(
                f"SELECT * FROM cache {where}ORDER BY updated_at DESC, udf_key ASC LIMIT ?",
                (*args, int(limit)),
            )
            return [_row_from_sql(raw) for raw in cur.fetchall()]

    def status_counts(self) -> dict[str, int]:
        with self._lock:
            cur = self._conn.execute("SELECT status, COUNT(*) FROM cache GROUP BY status")
            return {status: int(n) for status, n in cur.fetchall()}

    def staged_successes(self) -> list[CacheRow]:
        """Verified rows not yet appended to the write-back table (if any)."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM cache WHERE status = 'success' AND written_back_at IS NULL "
                "AND publish_ready = 1"
            )
            return [_row_from_sql(raw) for raw in cur.fetchall()]

    def mark_written_back(self, udf_keys: list[str]) -> None:
        if not udf_keys:
            return
        now = iso_now()
        with self._lock:
            self._conn.executemany(
                "UPDATE cache SET written_back_at = ? WHERE udf_key = ?",
                [(now, key) for key in udf_keys],
            )

    def set_string_format(self, udf_key: str, index: int, format_name: str) -> None:
        """Record that string parameter ``index`` of a UDF holds ``format_name`` documents.

        Raises KeyError for an unknown key and ValueError for an unsupported
        format or a parameter that is not a string.
        """
        from ai_udf_transpile.structured import STRING_FORMATS

        if format_name not in STRING_FORMATS:
            raise ValueError(f"unknown string format {format_name!r}; use one of {', '.join(STRING_FORMATS)}")
        with self._lock:
            row = self._fetch(udf_key)
            if row is None:
                raise KeyError(f"no catalog row for {udf_key!r}")
            if not 0 <= index < len(row.input_types) or row.input_types[index].strip().lower() != "string":
                raise ValueError(f"parameter {index} of {udf_key} is not a string parameter")
            self._conn.execute(
                "INSERT INTO string_formats (udf_key, param_index, format, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(udf_key, param_index) DO UPDATE SET format = excluded.format, "
                "updated_at = excluded.updated_at",
                (udf_key, index, format_name, iso_now()),
            )

    def clear_string_format(self, udf_key: str, index: int) -> bool:
        """Remove the annotation for a string parameter; True when one existed."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM string_formats WHERE udf_key = ? AND param_index = ?", (udf_key, index)
            )
            return cur.rowcount == 1

    def string_formats_for(self, udf_key: str) -> dict[int, str]:
        """Annotated format per string parameter index of a UDF."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT param_index, format FROM string_formats WHERE udf_key = ?", (udf_key,)
            )
            return {int(index): name for index, name in cur.fetchall()}

    def record_samples(self, udf_key: str, samples: list[list]) -> None:
        from ai_udf_transpile.sampling import record_samples

        record_samples(self.path, udf_key, samples)

    def samples_for(self, udf_key: str, limit: int = 32) -> list[list]:
        from ai_udf_transpile.sampling import decode_args, flush_samples

        flush_samples()
        with self._lock:
            cur = self._conn.execute(
                "SELECT args_json FROM samples WHERE udf_key = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (udf_key, int(limit)),
            )
            out = []
            for (text,) in cur.fetchall():
                decoded = decode_args(text)
                if decoded is not None:
                    out.append(decoded)
            return out
