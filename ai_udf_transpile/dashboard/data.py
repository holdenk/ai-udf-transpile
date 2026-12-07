# SPDX-License-Identifier: Apache-2.0
"""Plain-data views of catalog rows for the dashboard (no Streamlit import)."""

from __future__ import annotations

from typing import Any

from ai_udf_transpile.catalog import CacheRow


def summary(row: CacheRow) -> dict[str, Any]:
    params = ", ".join(f"{p}: {t}" for p, t in zip(row.param_names, row.input_types))
    return {
        "udf_key": row.udf_key[:12],
        "status": row.status,
        "signature": f"({params}) -> {row.return_type}",
        "kind": row.target_kind or "",
        "origin": row.origin or "",
        "model": row.model or "",
        "attempts": row.attempt_count,
        "reviewed_by": row.reviewed_by or "",
        "updated_at": row.updated_at or "",
    }


def rewrite_text(row: CacheRow) -> str:
    """The payload a reviewer is signing off on, whatever its kind."""
    if row.target_kind in ("java_udf", "rust"):
        return row.impl_source or "(binary only, no source stored)"
    return row.catalyst_sql or ""
