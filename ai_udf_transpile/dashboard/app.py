# SPDX-License-Identifier: Apache-2.0
"""The Streamlit script behind ``python -m ai_udf_transpile.dashboard``."""

from __future__ import annotations

import os
from typing import Optional

import streamlit as st

from ai_udf_transpile.catalog import AWAITING_APPROVAL, CacheRow, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.dashboard import SQLITE_ENV, data
from ai_udf_transpile.dashboard.auth import resolve_reviewer


@st.cache_resource
def _catalog(path: str) -> SqliteCatalog:
    return SqliteCatalog(path)


def _show_row(row: CacheRow) -> None:
    st.code(row.source_text, language="python")
    st.code(data.rewrite_text(row), language="java" if row.target_kind == "java_udf" else "sql")
    if row.error:
        st.caption(f"error: {row.error}")


def _review_row(catalog: SqliteCatalog, row: CacheRow, reviewer: Optional[str]) -> None:
    key = row.udf_key
    digest = payload_digest(row)
    with st.expander(f"{key[:12]}  digest {digest[:12]}", expanded=True):
        _show_row(row)
        if reviewer is None:
            return
        reason = st.text_input("Reject reason", key=f"reason-{key}")
        approve, reject = st.columns(2)
        # Streamlit reruns the script on every click. The digest is in the button keys, so a click
        # on a payload that has since changed matches no button and is dropped; and the digest
        # rides to the catalog, which refuses a row that moved between this render and the write.
        verb = "approve" if approve.button("Approve", key=f"approve-{key}-{digest}") else None
        verb = "reject" if reject.button("Reject", key=f"reject-{key}-{digest}") else verb
        if verb:
            if verb == "approve":
                ok = catalog.approve(key, reviewer, expected_digest=digest)
            else:
                ok = catalog.reject(key, reviewer, reason, expected_digest=digest)
            st.session_state["flash"] = (
                f"{verb}d {key[:12]}" if ok else f"{key[:12]} changed or is no longer parked; not {verb}d"
            )
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="ai-udf-transpile catalog", layout="wide")
    path = os.environ.get(SQLITE_ENV, "")
    if not path:
        st.error(f"{SQLITE_ENV} is not set; start with python -m ai_udf_transpile.dashboard")
        return
    catalog = _catalog(path)
    headers = st.context.headers
    # A proxy that appends instead of overwriting leaves the client's forged value first; refuse repeats.
    single = {k: v for k, v in headers.items() if len(headers.get_all(k) or []) == 1}
    reviewer = resolve_reviewer(single, st.user)
    st.title("ai-udf-transpile catalog")
    if flash := st.session_state.pop("flash", None):
        st.toast(flash)
    st.caption(path)
    if reviewer is None:
        st.info(
            "Read-only: no authenticated reviewer. Set AI_UDF_TRANSPILE_TRUST_HEADER, "
            "or st.login plus AI_UDF_TRANSPILE_REVIEWERS."
        )

    counts = catalog.status_counts()
    st.bar_chart(counts)

    catalog_tab, approvals_tab = st.tabs(["Catalog", f"Approvals ({counts.get(AWAITING_APPROVAL, 0)})"])
    with catalog_tab:
        statuses = ["(all)", *sorted(counts)]
        chosen = st.selectbox("Status", statuses)
        rows = catalog.list_rows(None if chosen == "(all)" else chosen)
        st.dataframe([data.summary(r) for r in rows])
        for row in rows[:50]:
            with st.expander(f"{row.udf_key[:12]}  {row.status}"):
                _show_row(row)

    with approvals_tab:
        parked = catalog.awaiting_approval()
        if not parked:
            st.write("nothing awaiting approval")
        for row in parked:
            _review_row(catalog, row, reviewer)


main()
