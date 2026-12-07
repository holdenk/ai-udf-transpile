# SPDX-License-Identifier: Apache-2.0
"""Dashboard: who may write, what the tables show, and the app itself under AppTest."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
from payload_helpers import parked_row, swap_payload

from ai_udf_transpile.catalog import AWAITING_APPROVAL, CacheRow
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.dashboard import SQLITE_ENV, data
from ai_udf_transpile.dashboard.auth import REVIEWERS_ENV, TRUST_HEADER_ENV, resolve_reviewer

# -- auth ------------------------------------------------------------------


def test_read_only_without_identity():
    assert resolve_reviewer({}, None, {}) is None
    assert resolve_reviewer({"X-User": "alice"}, None, {}) is None, "header ignored unless opted in"
    assert resolve_reviewer({}, None, {TRUST_HEADER_ENV: "X-User"}) is None
    assert resolve_reviewer({"X-User": "  "}, None, {TRUST_HEADER_ENV: "X-User"}) is None


def test_trusted_header_is_case_insensitive():
    env = {TRUST_HEADER_ENV: "X-Forwarded-User"}
    assert resolve_reviewer({"x-forwarded-user": "alice"}, None, env) == "alice"


def test_logged_in_user_needs_the_allowlist():
    out = types.SimpleNamespace(is_logged_in=False, email="a@x.io")
    on = types.SimpleNamespace(is_logged_in=True, email="a@x.io", email_verified=True, name="A")
    assert resolve_reviewer({}, out, {REVIEWERS_ENV: "a@x.io"}) is None
    assert resolve_reviewer({}, on, {}) is None, "any account at the IdP can log in"
    assert resolve_reviewer({}, on, {REVIEWERS_ENV: "b@x.io"}) is None
    assert resolve_reviewer({}, on, {REVIEWERS_ENV: "B@x.io, A@X.io"}) == "a@x.io"
    allow = {REVIEWERS_ENV: "a@x.io"}
    for claim in (False, "false", None):
        unverified = types.SimpleNamespace(is_logged_in=True, email="a@x.io", email_verified=claim)
        assert resolve_reviewer({}, unverified, allow) is None
    no_claim = types.SimpleNamespace(is_logged_in=True, email="a@x.io")
    assert resolve_reviewer({}, no_claim, allow) is None, "a missing claim is unverified"
    as_string = types.SimpleNamespace(is_logged_in=True, email="a@x.io", email_verified="true")
    assert resolve_reviewer({}, as_string, allow) == "a@x.io"
    name_only = types.SimpleNamespace(is_logged_in=True, email="", email_verified=True, name="alice")
    assert resolve_reviewer({}, name_only, {REVIEWERS_ENV: "alice"}) is None, "display names are free text"


def test_allowlist_also_limits_the_trusted_header():
    env = {TRUST_HEADER_ENV: "X-User", REVIEWERS_ENV: "alice"}
    assert resolve_reviewer({"X-User": "alice"}, None, env) == "alice"
    assert resolve_reviewer({"X-User": "mallory"}, None, env) is None


# -- data ------------------------------------------------------------------


def test_summary_and_rewrite_text():
    row = CacheRow(
        udf_key="abcdef0123456789",
        param_names=["x"],
        input_types=["bigint"],
        return_type="bigint",
        target_kind="catalyst",
        catalyst_sql="_udf_param_0 + 1",
    )
    assert data.summary(row)["signature"] == "(x: bigint) -> bigint"
    assert data.summary(row)["udf_key"] == "abcdef012345"
    assert data.rewrite_text(row) == "_udf_param_0 + 1"
    row.target_kind, row.impl_source = "rust", "fn f() {}"
    assert data.rewrite_text(row) == "fn f() {}"


def test_catalog_listing(tmp_path):
    cat = parked_row(tmp_path / "c.sqlite")
    assert cat.status_counts() == {AWAITING_APPROVAL: 1}
    assert [r.udf_key for r in cat.list_rows(AWAITING_APPROVAL)] == ["k"]
    assert cat.list_rows("success") == []
    assert len(cat.list_rows()) == 1


# -- the app ---------------------------------------------------------------

apptest = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).parents[1] / "ai_udf_transpile" / "dashboard" / "app.py")


def _headers(monkeypatch, *pairs):
    import streamlit as st
    from streamlit.runtime.context import StreamlitHeaders

    monkeypatch.setenv(TRUST_HEADER_ENV, "X-User")
    value = StreamlitHeaders(pairs)
    monkeypatch.setattr(type(st.context), "headers", property(lambda self: value), raising=False)


@pytest.fixture
def as_alice(monkeypatch):
    """Dashboard requests arrive through a trusted proxy header naming alice."""
    _headers(monkeypatch, ("X-User", "alice"))


def _run(path, monkeypatch):
    monkeypatch.setenv(SQLITE_ENV, str(path))
    return apptest.AppTest.from_file(APP, default_timeout=30).run()


def test_app_is_read_only_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv(TRUST_HEADER_ENV, raising=False)
    parked_row(tmp_path / "c.sqlite").close()
    at = _run(tmp_path / "c.sqlite", monkeypatch)
    assert not at.exception
    assert any("Read-only" in i.value for i in at.info)
    assert [b.label for b in at.button] == []


def test_app_approves_as_trusted_user(tmp_path, monkeypatch, as_alice):
    parked_row(tmp_path / "c.sqlite").close()
    at = _run(tmp_path / "c.sqlite", monkeypatch)
    assert not at.exception
    [approve] = [b for b in at.button if b.label == "Approve"]
    approve.click().run()
    assert not at.exception
    row = SqliteCatalog(tmp_path / "c.sqlite").get("k")
    assert (row.status, row.reviewed_by) == ("success", "alice")


def test_app_refuses_swapped_payload(tmp_path, monkeypatch, as_alice):
    path = tmp_path / "c.sqlite"
    parked_row(path).close()
    at = _run(path, monkeypatch)
    [stale] = [b for b in at.button if b.label == "Approve"]
    swap_payload(path)
    stale.click().run()
    assert SqliteCatalog(path).get("k").status == AWAITING_APPROVAL
    assert [b.label for b in at.button] == ["Approve", "Reject"], "re-rendered with the new payload"


def test_streamlit_init_enables_once_across_reruns(monkeypatch):
    import ai_udf_transpile

    calls = []
    monkeypatch.setattr(ai_udf_transpile, "enable", lambda spark, **kw: calls.append(kw) or "catalog")

    def script():
        from ai_udf_transpile.integrations import streamlit as aut_st

        aut_st.init(object(), backend="fake")

    at = apptest.AppTest.from_function(script, default_timeout=30).run()
    at.run()
    assert not at.exception
    assert len(calls) == 1 and calls[0]["backend"] == "fake"


def test_app_refuses_a_repeated_trust_header(tmp_path, monkeypatch):
    parked_row(tmp_path / "c.sqlite").close()
    _headers(monkeypatch, ("X-User", "mallory"), ("X-User", "alice"))
    at = _run(tmp_path / "c.sqlite", monkeypatch)
    assert any("Read-only" in i.value for i in at.info)
    assert [b.label for b in at.button] == []
