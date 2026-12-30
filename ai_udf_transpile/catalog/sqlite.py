# SPDX-License-Identifier: Apache-2.0
"""SQLite catalog with real row-level CAS (UPDATE ... WHERE status='pending')."""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from ai_udf_transpile import review
from ai_udf_transpile.catalog import (
    AWAITING_APPROVAL,
    HIT,
    MISS,
    WAIT,
    CacheRow,
    annotation_from_mapping,
    approval_from_mapping,
    dumps,
    failure_retry_blocked,
    iso_format,
    iso_now,
    loads_dict,
    payload_digest,
    provisional_visible,
    rejection_error,
    require_digest,
    row_from_mapping,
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

# Every column of the cache table: the schema of a new file, and what _migrate adds to an old one.
_COLUMNS = {
    "udf_key": "TEXT PRIMARY KEY",
    "source_text": "TEXT",
    "param_names": "TEXT",
    "input_types": "TEXT",
    "input_categories": "TEXT",
    "return_type": "TEXT NOT NULL",
    "spark_version": "TEXT",
    "closure_fingerprint": "TEXT",
    "captures_json": "TEXT",
    "status": "TEXT NOT NULL",
    "target_kind": "TEXT",
    "catalyst_sql": "TEXT",
    "impl_source": "TEXT",
    "impl_class": "TEXT",
    "impl_entry": "TEXT",
    "impl_binary": "BLOB",
    "origin": "TEXT",
    "backend": "TEXT",
    "model": "TEXT",
    "error": "TEXT",
    "hypothesis_passed": "INTEGER",
    "tolerance": "REAL",
    "attempt_count": "INTEGER NOT NULL DEFAULT 0",
    "verification_retries": "INTEGER NOT NULL DEFAULT 0",
    "failed_at": "TEXT",
    "claimed_at": "TEXT",
    "created_at": "TEXT",
    "updated_at": "TEXT",
    "written_back_at": "TEXT",
    # 0 until reconstruction has passed: write-back flushes only 1s, so a
    # success that is still being smoke-tested is not published.
    "publish_ready": "INTEGER NOT NULL DEFAULT 0",
    "reviewed_by": "TEXT",
    "reviewed_at": "TEXT",
    "code_digest": "TEXT",
    "test_digest": "TEXT",
    "test_spec_json": "TEXT",
    "rejected_digests": "TEXT",
    "claim_token": "TEXT",
}
_SCHEMA = f"CREATE TABLE IF NOT EXISTS cache ({', '.join(f'{c} {t}' for c, t in _COLUMNS.items())})"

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


_PARKED = {
    "status": AWAITING_APPROVAL,
    "claimed_at": None,
    "claim_token": None,
    "publish_ready": 0,
    "reviewed_by": None,
    "reviewed_at": None,
}


def _row_from_sql(raw: sqlite3.Row) -> CacheRow:
    row = row_from_mapping(dict(raw))
    row.code_digest = row.code_digest or row_code_digest(row)
    return row


def _payload_values(result: TranspileResult) -> dict[str, Any]:
    """The columns of a rewrite, all of them, so no column of the one it replaces survives."""
    return {
        "target_kind": result.kind,
        "catalyst_sql": result.sql,
        "impl_source": result.impl_source,
        "impl_class": result.class_name,
        "impl_entry": result.entry,
        "impl_binary": result.binary,
    }


def _seed_payload(result: TranspileResult) -> str:
    return dumps({f: getattr(result, f) for f in REWRITE_FIELDS})


class SqliteCatalog:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, timeout=10, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with suppress(sqlite3.OperationalError):
            # Locked without waiting for the timeout: another process opening
            # this new file is making the same switch, which the file keeps.
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute(_SCHEMA)
        self._conn.execute(_SAMPLES_SCHEMA)
        for ddl in _REVIEW_DDL:
            self._conn.execute(ddl)
        self._conn.execute(_STRING_FORMATS_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add the columns this file lacks. One transaction: another process may be opening it too."""
        with self._immediate():
            cols = {row[1] for row in self._conn.execute("PRAGMA table_info(cache)")}
            for column, ddl in _COLUMNS.items():
                if column not in cols:
                    self._conn.execute(f"ALTER TABLE cache ADD COLUMN {column} {ddl}")
            if "publish_ready" not in cols:
                # Rows that were success before this column were the flush queue: keep them publishable.
                self._conn.execute("UPDATE cache SET publish_ready = 1 WHERE status = 'success'")
            self._conn.execute("CREATE INDEX IF NOT EXISTS cache_code_digest ON cache (code_digest)")
            todo = self._conn.execute("SELECT * FROM cache WHERE code_digest IS NULL").fetchall()
            self._conn.executemany(
                "UPDATE cache SET code_digest = ? WHERE udf_key = ?",
                [(r.code_digest, r.udf_key) for r in map(_row_from_sql, todo)],
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _update(
        self,
        udf_key: str,
        values: dict[str, Any],
        *,
        status: Sequence[str] = (),
        claim_token: Optional[str] = None,
        increment: str = "",
    ) -> bool:
        """Set ``values`` on one row; whether it matched. Only while the row has one of ``status``
        and, for a worker write (``claim_token``), while that claim still holds it."""
        values = {**values, "updated_at": iso_now()}
        sets = [f"{column} = ?" for column in values]
        if increment:
            sets.append(f"{increment} = {increment} + 1")
        sql = f"UPDATE cache SET {', '.join(sets)} WHERE udf_key = ?"
        args = [*values.values(), udf_key]
        if status:
            sql += f" AND status IN ({', '.join('?' * len(status))})"
            args.extend(status)
        if claim_token is not None:
            sql += " AND claim_token = ?"
            args.append(claim_token)
        with self._lock:
            return self._conn.execute(sql, args).rowcount == 1

    def _to_pending(self, udf_key: str, status: str) -> tuple[str, Optional[CacheRow]]:
        values = {"status": "pending", "error": None, "publish_ready": 0, "written_back_at": None}
        if status != "failed":  # only there is the review stamp a rejection, which outlives the cooldown
            values.update(reviewed_by=None, reviewed_at=None)
        self._update(udf_key, values, status=(status,))
        return WAIT, self._fetch(udf_key)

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
                    self._update(udf_key, _PARKED, status=("success",))
                    return WAIT, self._fetch(udf_key)
                return self._to_pending(udf_key, "success")
            if row.status == AWAITING_APPROVAL:
                released = self._release_parked(row, spark)
                if released is not None:
                    return HIT, released
                if not tolerance_serves(row.tolerance, spark) or gate(row, spark, self) == STALE:
                    # Parked under tests this project does not give (another project's
                    # annotations, a looser tolerance): verify again, as a served row would.
                    return self._to_pending(udf_key, AWAITING_APPROVAL)
            if row.status == "failed" and not failure_retry_blocked(row, spark):
                return self._to_pending(udf_key, "failed")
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
        token = uuid.uuid4().hex
        values = {"status": "running", "claimed_at": iso_now(), "backend": backend, "claim_token": token}
        claimed = self._update(udf_key, values, status=("pending",), increment="attempt_count")
        return token if claimed else None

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
        values = {
            # Hidden until promote_success: lookup on other threads keeps the Python UDF.
            "status": "success" if visible else "provisional",
            **_payload_values(result),
            "origin": origin,
            "model": result.model,
            "hypothesis_passed": hypothesis_passed,
            "tolerance": tolerance,
            "test_digest": test_digest,
            "test_spec_json": dumps(test_spec) if test_spec else None,
            "error": None,
            "failed_at": None,
            "publish_ready": 0,
            "written_back_at": None,
            "reviewed_by": None,
            "reviewed_at": None,
            # A provisional row restarts its claim clock (as in Delta): kept from
            # claim(), a slow verify left the smoke test no time before reclaim.
            "claimed_at": None if visible else iso_now(),
        }
        if visible:
            values["claim_token"] = None
        self._update(udf_key, values, claim_token=claim_token)

    def promote_success(self, udf_key: str, *, claim_token: Optional[str] = None) -> bool:
        """Make a provisional row visible. No-op (False) unless status is provisional
        and, with a token, the claim still holds the row."""
        values = {"status": "success", "claimed_at": None, "claim_token": None}
        return self._update(udf_key, values, status=("provisional",), claim_token=claim_token)

    def requeue(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        """Back to pending: a worker's result was verified against tests that changed under it.
        With a token, only while that worker's claim still holds the row."""
        values = {"status": "pending", "claimed_at": None, "claim_token": None, "publish_ready": 0}
        self._update(udf_key, values, status=("running", "provisional"), claim_token=claim_token)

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
        values: dict[str, Any] = {
            "status": "failed",
            "error": error,
            "failed_at": iso_now(),
            "claimed_at": None,
            "claim_token": None,
            "hypothesis_passed": 0,
            "publish_ready": 0,
        }
        if origin is not None:
            values["origin"] = origin
        if model is not None:
            values["model"] = model
        if result is not None:
            values.update(_payload_values(result), reviewed_by=None, reviewed_at=None)
        self._update(
            udf_key,
            values,
            claim_token=claim_token,
            increment="verification_retries" if verification_failed else "",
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
        values = {
            "udf_key": udf_key,
            "source_text": source_text,
            "param_names": dumps(param_names),
            "input_types": dumps(input_types),
            "input_categories": dumps(input_categories),
            "return_type": return_type,
            "spark_version": spark_version,
            "closure_fingerprint": closure_fingerprint,
            "captures_json": dumps(captures),
            "status": "success" if visible else "provisional",
            **_payload_values(result),
            "origin": origin,
            "model": result.model,
            "hypothesis_passed": hypothesis_passed,
            "tolerance": tolerance,
            "reviewed_by": reviewed_by,
            "reviewed_at": reviewed_at,
            "code_digest": _code_digest(
                source_text, param_names, input_types, return_type, closure_fingerprint
            ),
            "test_digest": test_digest,
            "test_spec_json": dumps(test_spec) if test_spec else None,
            "error": None,
            "failed_at": None,
            "publish_ready": publish_ready,
            "written_back_at": written_back_at,
            "claimed_at": None if visible else now,
            "claim_token": None,
            "updated_at": now,
        }
        with self._lock:
            self._conn.execute(
                f"INSERT INTO cache ({', '.join(values)}, created_at) "
                f"VALUES ({', '.join('?' * len(values))}, ?) "
                f"ON CONFLICT(udf_key) DO UPDATE SET {', '.join(f'{c} = excluded.{c}' for c in values)}",
                (*values.values(), now),
            )

    # -- manual approval ---------------------------------------------------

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
        self._update(udf_key, _PARKED, status=("provisional", "success"), claim_token=claim_token)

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
        row = self._fetch(udf_key)
        now = iso_now()
        values: dict[str, Any] = {
            "reviewed_by": reviewer if stamp else None,
            "reviewed_at": now if stamp else None,
        }
        if decision == APPROVE:
            values.update(status="success", publish_ready=1, written_back_at=None, error=None)
        else:
            error = rejection_error(reviewer, reason)
            values.update(status="failed", publish_ready=0, error=error, failed_at=now)
        if row is not None and stamp:
            # Code scope only: "these tests are insufficient" says nothing against the payload.
            # Outlives retries: a retry's candidate replaces the payload and the review
            # stamp, but this payload stays rejected (the shared table cannot re-serve it)
            # until a reviewer approves it.
            digest = payload_digest(row)
            digests = [d for d in row.rejected_digests if d != digest]
            values["rejected_digests"] = dumps(digests + [digest] * (decision == REJECT))
        return self._update(udf_key, values, status=(AWAITING_APPROVAL,))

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
                if decision == REJECT:
                    # Else the worker would park this same rewrite again instead of asking the backend.
                    seed = self.seed_for(project, row.code_digest)
                    if seed and (seed.sql, seed.impl_source) == (row.catalyst_sql, row.impl_source):
                        self.fail_seed(project, row.code_digest, seed)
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
        approval.created_at = approval.created_at or iso_now()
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
                approval_from_mapping(dict(r))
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
        return self._add_annotations(project, code_digest, annotations, author, iso_now(), False, expected_id)

    def annotation_history(self, project: str, code_digest: str) -> list[AnnotationRecord]:
        """Newest first."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM annotations WHERE project = ? AND code_digest = ? "
                "ORDER BY created_at DESC, id DESC",
                (project, code_digest),
            )
            return [annotation_from_mapping(dict(r)) for r in cur]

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
            return [approval_from_mapping(dict(r)) for r in cur]

    def staged_annotations(self) -> list[AnnotationRecord]:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM annotations WHERE written_back_at IS NULL ORDER BY id")
            return [annotation_from_mapping(dict(r)) for r in cur]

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

    def mark_written_back(self, rows: list[CacheRow]) -> None:
        """Only while a row is still as given: a payload written since has yet to be published."""
        now = iso_now()
        with self._lock:
            self._conn.executemany(
                "UPDATE cache SET written_back_at = ? WHERE udf_key = ? AND updated_at = ?",
                [(now, row.udf_key, row.updated_at) for row in rows],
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
