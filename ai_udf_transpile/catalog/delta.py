# SPDX-License-Identifier: Apache-2.0
"""Optional Delta Lake catalog. Requires Delta on the Spark classpath."""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any, Optional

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
from ai_udf_transpile.review import DEFAULT_PROJECT, AnnotationRecord, Approval, row_code_digest
from ai_udf_transpile.targets import TranspileResult

_TABLE_NAME = re.compile(r"^[A-Za-z_][\w.]*$")


def require_delta(spark: Any) -> None:
    try:
        spark._jvm.Class.forName("io.delta.tables.DeltaTable")
    except Exception as exc:
        raise RuntimeError(
            "catalog=delta requires Delta Lake on the classpath; "
            "use sqlite or add Delta (org.apache.spark:delta-spark)"
        ) from exc


def _ident(table: str) -> str:
    if not _TABLE_NAME.match(table):
        raise ValueError(f"unsafe delta table name: {table!r}")
    return table


def _sql_str(value: Optional[str]) -> str:
    if value is None:
        return "NULL"
    # Escape backslashes too: Spark's default parser unescapes \n, \t, \\, \'
    # inside string literals, so an unescaped backslash silently rewrites the
    # stored SQL to something other than what was verified.
    escaped = str(value).replace("\\", "\\\\").replace("'", "''")
    return "'" + escaped + "'"


def _owned(claim_token: Optional[str]) -> str:
    """WHERE suffix for a worker write: only while its claim still holds the row."""
    return "" if claim_token is None else f" AND claim_token = {_sql_str(claim_token)}"


def _sql_float(value: Optional[float]) -> str:
    if value is None:
        return "NULL"
    number = float(value)
    if number != number:
        return "NULL"
    return repr(number)


def _sql_blob_hex(data: Optional[bytes]) -> str:
    if data is None:
        return "NULL"
    return "X'" + data.hex() + "'"


def _row_from_spark(rec: Any) -> CacheRow:
    as_dict = rec.asDict() if hasattr(rec, "asDict") else dict(rec)
    hyp = as_dict.get("hypothesis_passed")
    binary = as_dict.get("impl_binary")
    if binary is not None and not isinstance(binary, bytes):
        binary = bytes(binary)
    row = CacheRow(
        udf_key=as_dict["udf_key"],
        source_text=as_dict.get("source_text") or "",
        param_names=loads_list(as_dict.get("param_names")),
        input_types=loads_list(as_dict.get("input_types")),
        input_categories=loads_list(as_dict.get("input_categories")),
        return_type=as_dict.get("return_type") or "",
        spark_version=as_dict.get("spark_version") or "",
        closure_fingerprint=as_dict.get("closure_fingerprint") or "",
        captures=loads_dict(as_dict.get("captures_json")),
        status=as_dict.get("status") or "pending",
        target_kind=as_dict.get("target_kind"),
        catalyst_sql=as_dict.get("catalyst_sql"),
        impl_source=as_dict.get("impl_source"),
        impl_class=as_dict.get("impl_class"),
        impl_entry=as_dict.get("impl_entry"),
        impl_binary=binary,
        origin=as_dict.get("origin"),
        backend=as_dict.get("backend"),
        model=as_dict.get("model"),
        error=as_dict.get("error"),
        hypothesis_passed=None if hyp is None else bool(hyp),
        tolerance=None if as_dict.get("tolerance") is None else float(as_dict["tolerance"]),
        attempt_count=int(as_dict.get("attempt_count") or 0),
        failed_at=as_dict.get("failed_at"),
        claimed_at=as_dict.get("claimed_at"),
        created_at=as_dict.get("created_at"),
        updated_at=as_dict.get("updated_at"),
        reviewed_by=as_dict.get("reviewed_by"),
        reviewed_at=as_dict.get("reviewed_at"),
        code_digest=as_dict.get("code_digest") or "",
        test_digest=as_dict.get("test_digest"),
        test_spec=loads_dict(as_dict.get("test_spec_json")),
        claim_token=as_dict.get("claim_token"),
    )
    row.code_digest = row_code_digest(row)  # a shared row cannot ride another UDF's approvals
    return row


class DeltaCatalog:
    def __init__(self, spark: Any, table: str):
        require_delta(spark)
        self.spark = spark
        self.table = _ident(table)
        self._ensure()

    def _ensure(self) -> None:
        self.spark.sql(
            f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                udf_key STRING,
                source_text STRING,
                param_names STRING,
                input_types STRING,
                input_categories STRING,
                return_type STRING,
                spark_version STRING,
                closure_fingerprint STRING,
                captures_json STRING,
                status STRING,
                target_kind STRING,
                catalyst_sql STRING,
                impl_source STRING,
                impl_class STRING,
                impl_entry STRING,
                impl_binary BINARY,
                origin STRING,
                backend STRING,
                model STRING,
                error STRING,
                hypothesis_passed BOOLEAN,
                tolerance DOUBLE,
                attempt_count INT,
                failed_at STRING,
                claimed_at STRING,
                created_at STRING,
                updated_at STRING,
                reviewed_by STRING,
                reviewed_at STRING,
                claim_token STRING
            ) USING delta
            """
        )
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after the first schema version."""
        try:
            cols = {f.col_name for f in self.spark.sql(f"DESCRIBE {self.table}").collect()}
        except Exception:
            return
        if "model" not in cols:
            self.spark.sql(f"ALTER TABLE {self.table} ADD COLUMNS (model STRING)")
        if "tolerance" not in cols:
            self.spark.sql(f"ALTER TABLE {self.table} ADD COLUMNS (tolerance DOUBLE)")
        for column in ("reviewed_by", "reviewed_at", "claim_token"):
            if column not in cols:
                self.spark.sql(f"ALTER TABLE {self.table} ADD COLUMNS ({column} STRING)")

    def _select(self, udf_key: str) -> Optional[CacheRow]:
        # insert_pending is select-then-insert and Delta has no PK, so
        # concurrent drivers can leave twin rows for one udf_key; take the
        # newest deterministically instead of whichever the planner picks.
        rows = self.spark.sql(
            f"SELECT * FROM {self.table} WHERE udf_key = {_sql_str(udf_key)} "
            "ORDER BY updated_at DESC, created_at DESC LIMIT 1"
        ).collect()
        if not rows:
            return None
        return _row_from_spark(rows[0])

    def get(self, udf_key: str) -> Optional[CacheRow]:
        return self._select(udf_key)

    def get_local(self, udf_key: str) -> Optional[CacheRow]:
        return self._select(udf_key)

    def lookup(self, udf_key: str, *, spark: Any = None) -> tuple[str, Optional[CacheRow]]:
        row = self._select(udf_key)
        if row is None:
            return MISS, None
        if row.status == "provisional":
            if provisional_visible():
                return HIT, row
            return WAIT, row
        if row.reconstructable():
            session = spark if spark is not None else self.spark
            if tolerance_serves(row.tolerance, session):
                from ai_udf_transpile.approval import SERVE, gate

                if gate(row, session, self) != SERVE:
                    self._park_for_approval(udf_key, ("success",))
                    return WAIT, self._select(udf_key)
                return HIT, row
            now = iso_now()
            self.spark.sql(
                f"""
                UPDATE {self.table}
                SET status = 'pending', error = NULL, updated_at = {_sql_str(now)}
                WHERE udf_key = {_sql_str(udf_key)} AND status = 'success'
                """
            )
            return WAIT, self._select(udf_key)
        if row.status in {"pending", "running"}:
            return WAIT, row
        if row.status == "failed":
            session = spark if spark is not None else self.spark
            if failure_retry_blocked(row, session):
                return WAIT, row
            now = iso_now()
            self.spark.sql(
                f"""
                UPDATE {self.table}
                SET status = 'pending', error = NULL, updated_at = {_sql_str(now)}
                WHERE udf_key = {_sql_str(udf_key)} AND status = 'failed'
                """
            )
            return WAIT, self._select(udf_key)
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
        if self._select(udf_key) is not None:
            return
        now = iso_now()
        self.spark.sql(
            f"""
            INSERT INTO {self.table} (
                udf_key, source_text, param_names, input_types, input_categories,
                return_type, spark_version, closure_fingerprint, captures_json,
                status, attempt_count, created_at, updated_at
            ) VALUES (
                {_sql_str(udf_key)}, {_sql_str(source_text)}, {_sql_str(dumps(param_names))},
                {_sql_str(dumps(input_types))}, {_sql_str(dumps(input_categories))},
                {_sql_str(return_type)}, {_sql_str(spark_version)},
                {_sql_str(closure_fingerprint)}, {_sql_str(dumps(captures))},
                'pending', 0, {_sql_str(now)}, {_sql_str(now)}
            )
            """
        )

    def claim(self, udf_key: str, backend: str) -> Optional[str]:
        now = iso_now()
        token = uuid.uuid4().hex
        before = self._select(udf_key)
        if before is None or before.status != "pending":
            return None
        self.spark.sql(
            f"""
            MERGE INTO {self.table} t
            USING (SELECT {_sql_str(udf_key)} AS udf_key) s
            ON t.udf_key = s.udf_key AND t.status = 'pending'
            WHEN MATCHED THEN UPDATE SET
                status = 'running',
                claimed_at = {_sql_str(now)},
                backend = {_sql_str(backend)},
                attempt_count = t.attempt_count + 1,
                claim_token = {_sql_str(token)},
                updated_at = {_sql_str(now)}
            """
        )
        after = self._select(udf_key)
        # The MERGE's ON status='pending' is the CAS; attempt-count arithmetic
        # alone would read another worker's just-made claim (no-op MERGE,
        # after=1, before=0) as ours. The token is ours alone.
        ours = after is not None and after.status == "running" and after.claim_token == token
        return token if ours else None

    def mark_success(
        self,
        udf_key: str,
        result: TranspileResult,
        origin: str,
        *,
        hypothesis_passed: bool = True,
        visible: bool = True,
        tolerance: Optional[float] = None,
        test_digest: Optional[str] = None,  # no Delta columns for tests: accepted, ignored
        test_spec: Optional[dict] = None,
        claim_token: Optional[str] = None,
    ) -> None:
        now = iso_now()
        status = "success" if visible else "provisional"
        claimed = "NULL" if visible else _sql_str(now)
        token = "NULL" if visible else "claim_token"
        self.spark.sql(
            f"""
            UPDATE {self.table} SET
                status = {_sql_str(status)},
                target_kind = {_sql_str(result.kind)},
                catalyst_sql = {_sql_str(result.sql)},
                impl_source = {_sql_str(result.impl_source)},
                impl_class = {_sql_str(result.class_name)},
                impl_entry = {_sql_str(result.entry)},
                impl_binary = {_sql_blob_hex(result.binary)},
                origin = {_sql_str(origin)},
                model = {_sql_str(result.model)},
                hypothesis_passed = {str(bool(hypothesis_passed)).upper()},
                tolerance = {_sql_float(tolerance)},
                error = NULL,
                failed_at = NULL,
                reviewed_by = NULL,
                reviewed_at = NULL,
                claimed_at = {claimed},
                claim_token = {token},
                updated_at = {_sql_str(now)}
            WHERE udf_key = {_sql_str(udf_key)}{_owned(claim_token)}
            """
        )

    def promote_success(self, udf_key: str, *, claim_token: Optional[str] = None) -> bool:
        if claim_token is not None:
            # Spark's UPDATE reports no row count here, so check the claim first;
            # the UPDATE below is still fenced by the token.
            before = self._select(udf_key)
            if before is None or before.status != "provisional" or before.claim_token != claim_token:
                return False
        now = iso_now()
        self.spark.sql(
            f"""
            UPDATE {self.table}
            SET status = 'success', claimed_at = NULL, claim_token = NULL, updated_at = {_sql_str(now)}
            WHERE udf_key = {_sql_str(udf_key)} AND status = 'provisional'{_owned(claim_token)}
            """
        )
        after = self._select(udf_key)
        return after is not None and after.status == "success"

    def requeue(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        self.spark.sql(
            f"""
            UPDATE {self.table}
            SET status = 'pending', claimed_at = NULL, claim_token = NULL, updated_at = {_sql_str(iso_now())}
            WHERE udf_key = {_sql_str(udf_key)} AND status IN ('running', 'provisional'){_owned(claim_token)}
            """
        )

    def mark_failed(
        self,
        udf_key: str,
        error: str,
        *,
        origin: Optional[str] = None,
        model: Optional[str] = None,
        result: Optional[TranspileResult] = None,
        verification_failed: bool = False,  # no Delta column for it: accepted, ignored
        claim_token: Optional[str] = None,
    ) -> None:
        now = iso_now()
        self.spark.sql(
            f"""
            UPDATE {self.table} SET
                status = 'failed',
                error = {_sql_str(error)},
                failed_at = {_sql_str(now)},
                claimed_at = NULL,
                claim_token = NULL,
                hypothesis_passed = FALSE,
                origin = COALESCE({_sql_str(origin)}, origin),
                model = COALESCE({_sql_str(model)}, model),
                target_kind = COALESCE({_sql_str(result.kind if result else None)}, target_kind),
                catalyst_sql = COALESCE({_sql_str(result.sql if result else None)}, catalyst_sql),
                impl_source = COALESCE({_sql_str(result.impl_source if result else None)}, impl_source),
                impl_class = COALESCE({_sql_str(result.class_name if result else None)}, impl_class),
                updated_at = {_sql_str(now)}
            WHERE udf_key = {_sql_str(udf_key)}{_owned(claim_token)}
            """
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
        # publish_ready / written_back_at are SQLite staging flags; a Delta
        # catalog has no write-back staging to restore.
        if not return_type or not input_types:
            raise ValueError("upsert_success requires known types")
        now = iso_now()
        hyp = "NULL" if hypothesis_passed is None else str(bool(hypothesis_passed)).upper()
        status = "success" if visible else "provisional"
        claimed = "NULL" if visible else _sql_str(now)
        self.spark.sql(
            f"""
            MERGE INTO {self.table} t
            USING (SELECT {_sql_str(udf_key)} AS udf_key) s
            ON t.udf_key = s.udf_key
            WHEN MATCHED THEN UPDATE SET
                source_text = {_sql_str(source_text)},
                param_names = {_sql_str(dumps(param_names))},
                input_types = {_sql_str(dumps(input_types))},
                input_categories = {_sql_str(dumps(input_categories))},
                return_type = {_sql_str(return_type)},
                spark_version = {_sql_str(spark_version)},
                closure_fingerprint = {_sql_str(closure_fingerprint)},
                captures_json = {_sql_str(dumps(captures))},
                status = {_sql_str(status)},
                target_kind = {_sql_str(result.kind)},
                catalyst_sql = {_sql_str(result.sql)},
                impl_source = {_sql_str(result.impl_source)},
                impl_class = {_sql_str(result.class_name)},
                impl_entry = {_sql_str(result.entry)},
                impl_binary = {_sql_blob_hex(result.binary)},
                origin = {_sql_str(origin)},
                model = {_sql_str(result.model)},
                hypothesis_passed = {hyp},
                tolerance = {_sql_float(tolerance)},
                reviewed_by = {_sql_str(reviewed_by)},
                reviewed_at = {_sql_str(reviewed_at)},
                error = NULL,
                failed_at = NULL,
                claimed_at = {claimed},
                claim_token = NULL,
                updated_at = {_sql_str(now)}
            WHEN NOT MATCHED THEN INSERT (
                udf_key, source_text, param_names, input_types, input_categories,
                return_type, spark_version, closure_fingerprint, captures_json,
                status, target_kind, catalyst_sql, impl_source, impl_class,
                impl_entry, impl_binary, origin, model, hypothesis_passed, tolerance,
                reviewed_by, reviewed_at, attempt_count, claimed_at, created_at, updated_at
            ) VALUES (
                {_sql_str(udf_key)}, {_sql_str(source_text)}, {_sql_str(dumps(param_names))},
                {_sql_str(dumps(input_types))}, {_sql_str(dumps(input_categories))},
                {_sql_str(return_type)}, {_sql_str(spark_version)},
                {_sql_str(closure_fingerprint)}, {_sql_str(dumps(captures))},
                {_sql_str(status)}, {_sql_str(result.kind)}, {_sql_str(result.sql)},
                {_sql_str(result.impl_source)}, {_sql_str(result.class_name)},
                {_sql_str(result.entry)}, {_sql_blob_hex(result.binary)},
                {_sql_str(origin)}, {_sql_str(result.model)}, {hyp}, {_sql_float(tolerance)},
                {_sql_str(reviewed_by)}, {_sql_str(reviewed_at)}, 0, {claimed},
                {_sql_str(now)}, {_sql_str(now)}
            )
            """
        )

    # -- manual approval ---------------------------------------------------

    def _park_for_approval(
        self, udf_key: str, from_statuses: tuple[str, ...], claim_token: Optional[str] = None
    ) -> None:
        now = iso_now()
        statuses = ", ".join(_sql_str(s) for s in from_statuses)
        self.spark.sql(
            f"""
            UPDATE {self.table}
            SET status = {_sql_str(AWAITING_APPROVAL)}, claimed_at = NULL, claim_token = NULL,
                updated_at = {_sql_str(now)}
            WHERE udf_key = {_sql_str(udf_key)} AND status IN ({statuses}){_owned(claim_token)}
            """
        )

    def mark_awaiting_approval(self, udf_key: str, *, claim_token: Optional[str] = None) -> None:
        self._park_for_approval(udf_key, ("provisional", "success"), claim_token)

    def awaiting_approval(self) -> list[CacheRow]:
        rows = self.spark.sql(
            f"SELECT * FROM {self.table} WHERE status = {_sql_str(AWAITING_APPROVAL)} "
            "ORDER BY updated_at ASC, udf_key ASC"
        ).collect()
        return [_row_from_spark(r) for r in rows]

    def _review(self, udf_key: str, sets: str, reviewer: str, expected_digest: str) -> bool:
        require_digest(expected_digest)
        before = self._select(udf_key)
        if before is None or before.status != AWAITING_APPROVAL:
            return False
        if payload_digest(before) != expected_digest:
            return False
        now = iso_now()
        # Pin the row we digested: updated_at is only second-resolution, so pin the payload too.
        binary = (
            "NULL" if before.impl_binary is None else _sql_str(hashlib.sha256(before.impl_binary).hexdigest())
        )
        pin = " AND ".join(
            f"{col} <=> {_sql_str(val)}"
            for col, val in (
                ("updated_at", before.updated_at),
                ("catalyst_sql", before.catalyst_sql),
                ("impl_source", before.impl_source),
                ("impl_class", before.impl_class),
                ("impl_entry", before.impl_entry),
                ("target_kind", before.target_kind),
                ("source_text", before.source_text),
                ("input_types", dumps(before.input_types)),
                ("return_type", before.return_type),
                ("captures_json", dumps(before.captures)),
            )
        )
        # Every field payload_digest covers: upsert_success can rewrite them under the same udf_key.
        tolerance = "NULL" if before.tolerance is None else f"CAST('{before.tolerance!r}' AS DOUBLE)"
        pin += f" AND tolerance <=> {tolerance}"
        self.spark.sql(
            f"""
            UPDATE {self.table}
            SET {sets}, reviewed_by = {_sql_str(reviewer)}, reviewed_at = {_sql_str(now)},
                updated_at = {_sql_str(now)}
            WHERE udf_key = {_sql_str(udf_key)} AND status = {_sql_str(AWAITING_APPROVAL)}
                AND {pin} AND sha2(impl_binary, 256) <=> {binary}
            """
        )
        after = self._select(udf_key)
        return after is not None and after.reviewed_by == reviewer and after.reviewed_at == now

    def approve(
        self,
        udf_key: str,
        reviewer: str,
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
        reason: str = "",
    ) -> bool:
        return self._review(udf_key, "status = 'success', error = NULL", reviewer, expected_digest)

    def reject(
        self,
        udf_key: str,
        reviewer: str,
        reason: str = "",
        *,
        expected_digest: str,
        project: str = DEFAULT_PROJECT,
    ) -> bool:
        now = iso_now()
        sets = (
            f"status = 'failed', error = {_sql_str(rejection_error(reviewer, reason))}, "
            f"failed_at = {_sql_str(now)}"
        )
        return self._review(udf_key, sets, reviewer, expected_digest)

    def reclaim_stale(self, timeout_seconds: int, max_retries: int) -> int:
        from datetime import timedelta

        cutoff = iso_format(utc_now() - timedelta(seconds=timeout_seconds))
        now = iso_now()
        before = self.spark.sql(
            f"SELECT COUNT(*) AS n FROM {self.table} WHERE status IN ('running', 'provisional')"
        ).collect()[0][0]
        self.spark.sql(
            f"""
            UPDATE {self.table}
            SET status = 'pending', claimed_at = NULL, claim_token = NULL, updated_at = {_sql_str(now)}
            WHERE status IN ('running', 'provisional')
              AND (claimed_at IS NULL OR claimed_at < {_sql_str(cutoff)})
              AND attempt_count < {int(max_retries)}
            """
        )
        self.spark.sql(
            f"""
            UPDATE {self.table}
            SET status = 'failed', failed_at = {_sql_str(now)}, claimed_at = NULL, claim_token = NULL,
                updated_at = {_sql_str(now)},
                error = COALESCE(error, 'stale running claim exhausted retries')
            WHERE status IN ('running', 'provisional')
              AND (claimed_at IS NULL OR claimed_at < {_sql_str(cutoff)})
              AND attempt_count >= {int(max_retries)}
            """
        )
        after = self.spark.sql(
            f"SELECT COUNT(*) AS n FROM {self.table} WHERE status IN ('running', 'provisional')"
        ).collect()[0][0]
        return int(before) - int(after)

    def oldest_pending(self) -> Optional[CacheRow]:
        rows = self.spark.sql(
            f"SELECT * FROM {self.table} WHERE status = 'pending' ORDER BY created_at ASC LIMIT 1"
        ).collect()
        if not rows:
            return None
        return _row_from_spark(rows[0])

    def count(self) -> int:
        return int(self.spark.sql(f"SELECT COUNT(*) AS n FROM {self.table}").collect()[0][0])

    def list_rows(self, status: Optional[str] = None, limit: int = 500) -> list[CacheRow]:
        where = f"WHERE status = {_sql_str(status)} " if status else ""
        rows = self.spark.sql(
            f"SELECT * FROM {self.table} {where}ORDER BY updated_at DESC, udf_key ASC LIMIT {int(limit)}"
        ).collect()
        return [_row_from_spark(r) for r in rows]

    def status_counts(self) -> dict[str, int]:
        rows = self.spark.sql(f"SELECT status, COUNT(*) AS n FROM {self.table} GROUP BY status").collect()
        return {r[0]: int(r[1]) for r in rows}

    # Annotations, approvals and seeds are SQLite and write-back only.
    def annotations_for(self, project: str, code_digest: str) -> Optional[AnnotationRecord]:
        return None

    def seed_for(self, project: str, code_digest: str) -> Optional[TranspileResult]:
        return None

    def approvals_for(self, code_digest: str, project: Optional[str] = None) -> list[Approval]:
        return []

    def fail_seed(self, project: str, code_digest: str, seed: Optional[TranspileResult] = None) -> None:
        return

    def record_samples(self, udf_key: str, samples: list[list]) -> None:
        # Executor-side capture writes to the sqlite file directly; for Delta
        # there is no executor-reachable path, so sampling is a no-op and
        # verification falls back to the built-in string examples.
        return

    def samples_for(self, udf_key: str, limit: int = 32) -> list[list]:
        return []

    def set_string_format(self, udf_key: str, index: int, format_name: str) -> None:
        raise NotImplementedError(
            "string format annotations are not supported by the Delta catalog; use SQLite"
        )

    def clear_string_format(self, udf_key: str, index: int) -> bool:
        raise NotImplementedError(
            "string format annotations are not supported by the Delta catalog; use SQLite"
        )

    def string_formats_for(self, udf_key: str) -> dict[int, str]:
        return {}
