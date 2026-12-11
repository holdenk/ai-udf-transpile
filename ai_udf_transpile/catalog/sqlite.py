# SPDX-License-Identifier: Apache-2.0
"""SQLite catalog with real row-level CAS (UPDATE ... WHERE status='pending')."""

from __future__ import annotations

import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

from ai_udf_transpile.catalog import (
    AWAITING_APPROVAL,
    HIT,
    MISS,
    WAIT,
    CacheRow,
    dumps,
    failure_retry_blocked,
    iso_now,
    loads_dict,
    loads_list,
    payload_digest,
    provisional_visible,
    rejection_error,
    require_digest,
    tolerance_serves,
)
from ai_udf_transpile.targets import TranspileResult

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


def _row_from_sql(raw: sqlite3.Row) -> CacheRow:
    hyp = raw["hypothesis_passed"]
    keys = set(raw.keys())
    return CacheRow(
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
        failed_at=raw["failed_at"],
        claimed_at=raw["claimed_at"],
        created_at=raw["created_at"],
        updated_at=raw["updated_at"],
        written_back_at=raw["written_back_at"] if "written_back_at" in keys else None,
        publish_ready=bool(raw["publish_ready"]) if "publish_ready" in keys else False,
        reviewed_by=raw["reviewed_by"] if "reviewed_by" in keys else None,
        reviewed_at=raw["reviewed_at"] if "reviewed_at" in keys else None,
        rejected_digests=loads_list(raw["rejected_digests"]) if "rejected_digests" in keys else [],
        claim_token=raw["claim_token"] if "claim_token" in keys else None,
    )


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
        with self._lock:
            row = self._fetch(udf_key)
            if row is None:
                return MISS, None
            if row.status == "provisional":
                if provisional_visible():
                    return HIT, row
                return WAIT, row
            if row.reconstructable():
                if tolerance_serves(row.tolerance, spark):
                    from ai_udf_transpile.approval import blocks_serving

                    if blocks_serving(row, spark):
                        # requireApproval covers this row (turned on after it
                        # was verified, or backfilled unreviewed): park it.
                        self._park_for_approval(udf_key, from_status="success")
                        return WAIT, self._fetch(udf_key)
                    return HIT, row
                # Checked more loosely than this session allows. Recheck it.
                now = iso_now()
                self._conn.execute(
                    "UPDATE cache SET status = 'pending', error = NULL, publish_ready = 0, "
                    "written_back_at = NULL, updated_at = ? "
                    "WHERE udf_key = ? AND status = 'success'",
                    (now, udf_key),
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
                    status, attempt_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, ?)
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
        claim_token: Optional[str] = None,
    ) -> None:
        """Failed rows keep the rejected candidate: a decline produced nothing,
        but a rewrite that failed Hypothesis is half the story."""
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
                    reviewed_by, reviewed_at, attempt_count, claimed_at, created_at, updated_at,
                    publish_ready, written_back_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?)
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

    def _review(
        self,
        udf_key: str,
        sql: str,
        args: tuple,
        expected_digest: str,
        *,
        remember_rejection: bool = False,
    ) -> bool:
        """Run a review UPDATE, only if the row still has the payload the reviewer saw."""
        require_digest(expected_digest)
        with self._lock:
            # IMMEDIATE takes the write lock now, so no other process can swap the
            # payload between the digest check and the UPDATE.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._fetch(udf_key)
                ok = (
                    row is not None
                    and payload_digest(row) == expected_digest
                    and self._conn.execute(sql, args).rowcount == 1
                )
                if ok and remember_rejection and row is not None:
                    # Outlives retries: a retry's new candidate replaces the row's
                    # payload and reviewed_* stamp, but this payload stays rejected.
                    digests = [*row.rejected_digests, payload_digest(row)]
                    self._conn.execute(
                        "UPDATE cache SET rejected_digests = ? WHERE udf_key = ?",
                        (dumps(list(dict.fromkeys(digests))), udf_key),
                    )
                self._conn.execute("COMMIT")
                return ok
            except Exception:
                try:
                    self._conn.execute("ROLLBACK")
                except Exception:
                    pass
                raise

    def approve(self, udf_key: str, reviewer: str, *, expected_digest: str) -> bool:
        """Serve a parked rewrite. Clears written_back_at so the approved row is re-published."""
        now = iso_now()
        sql = """
            UPDATE cache SET status = 'success', reviewed_by = ?, reviewed_at = ?,
                publish_ready = 1, written_back_at = NULL, error = NULL, updated_at = ?
            WHERE udf_key = ? AND status = ?
            """
        return self._review(udf_key, sql, (reviewer, now, now, udf_key, AWAITING_APPROVAL), expected_digest)

    def reject(self, udf_key: str, reviewer: str, reason: str = "", *, expected_digest: str) -> bool:
        """Fail a parked rewrite (candidate kept). The normal cooldown/maxRetries apply."""
        now = iso_now()
        sql = """
            UPDATE cache SET status = 'failed', error = ?, failed_at = ?, reviewed_by = ?,
                reviewed_at = ?, publish_ready = 0, updated_at = ?
            WHERE udf_key = ? AND status = ?
            """
        args = (rejection_error(reviewer, reason), now, reviewer, now, now, udf_key, AWAITING_APPROVAL)
        return self._review(udf_key, sql, args, expected_digest, remember_rejection=True)

    def reclaim_stale(self, timeout_seconds: int, max_retries: int) -> int:
        from datetime import datetime, timedelta, timezone

        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=timeout_seconds)).strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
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

    def list_rows(self) -> list[CacheRow]:
        """Every row in the catalog, oldest first."""
        with self._lock:
            cur = self._conn.execute("SELECT * FROM cache ORDER BY created_at ASC, udf_key ASC")
            return [_row_from_sql(raw) for raw in cur.fetchall()]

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
