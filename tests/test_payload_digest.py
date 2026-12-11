# SPDX-License-Identifier: Apache-2.0
"""Approve/reject by key alone could sign off a payload swapped in after review."""

from __future__ import annotations

import io

import pytest
from payload_helpers import parked_row, swap_payload

from ai_udf_transpile import approve
from ai_udf_transpile.catalog import AWAITING_APPROVAL, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.catalog.writeback import WritebackCatalog


def test_digest_tracks_payload_not_bookkeeping(tmp_path):
    cat = parked_row(tmp_path / "c.sqlite")
    before = payload_digest(cat.get("k"))
    cat._conn.execute("UPDATE cache SET updated_at = 'later', attempt_count = 9 WHERE udf_key = 'k'")
    assert payload_digest(cat.get("k")) == before
    swap_payload(tmp_path / "c.sqlite")
    assert payload_digest(cat.get("k")) != before


def test_digest_covers_tolerance(tmp_path):
    cat = parked_row(tmp_path / "c.sqlite")
    before = payload_digest(cat.get("k"))
    cat._conn.execute("UPDATE cache SET tolerance = 0.5 WHERE udf_key = 'k'")
    assert payload_digest(cat.get("k")) != before


def test_approve_with_matching_digest(tmp_path):
    cat = parked_row(tmp_path / "c.sqlite")
    assert cat.approve("k", "alice", expected_digest=payload_digest(cat.get("k")))
    assert cat.get("k").status == "success"


def test_swapped_payload_is_not_approved(tmp_path):
    path = tmp_path / "c.sqlite"
    cat = parked_row(path)
    digest = payload_digest(cat.get("k"))
    swap_payload(path)
    assert not cat.approve("k", "alice", expected_digest=digest)
    row = cat.get("k")
    assert row.status == AWAITING_APPROVAL and row.reviewed_by is None
    assert not cat.reject("k", "alice", "no", expected_digest=digest)
    assert cat.get("k").status == AWAITING_APPROVAL


@pytest.mark.parametrize("digest", [None, ""])
def test_library_review_without_a_digest_is_refused(tmp_path, digest):
    # Key-only approval signed off whatever payload sat on the row by then.
    path = tmp_path / "c.sqlite"
    cat = parked_row(path)
    swap_payload(path)
    wb = WritebackCatalog.__new__(WritebackCatalog)
    wb._staging, wb._maybe_flush = cat, lambda: None
    for catalog in (cat, wb):
        with pytest.raises((ValueError, TypeError)):
            catalog.approve("k", "alice", **({} if digest is None else {"expected_digest": digest}))
        with pytest.raises((ValueError, TypeError)):
            catalog.reject("k", "alice", "no", **({} if digest is None else {"expected_digest": digest}))
    row = cat.get("k")
    assert row.status == AWAITING_APPROVAL and row.reviewed_by is None


def test_delta_review_without_a_digest_never_reaches_the_table():
    from ai_udf_transpile.catalog import CacheRow
    from ai_udf_transpile.catalog.delta import DeltaCatalog

    sql: list[str] = []
    cat = DeltaCatalog.__new__(DeltaCatalog)
    cat.table = "t"
    cat.spark = type("S", (), {"sql": lambda self, q: sql.append(q)})()
    cat._select = lambda key: CacheRow(udf_key=key, status=AWAITING_APPROVAL)  # type: ignore[method-assign]
    with pytest.raises(ValueError):
        cat.approve("k", "alice", expected_digest="")
    with pytest.raises(TypeError):
        cat.reject("k", "alice", "no")  # type: ignore[call-arg]
    assert sql == []


def test_digest_check_on_a_row_no_longerparked_row(tmp_path):
    cat = parked_row(tmp_path / "c.sqlite")
    digest = payload_digest(cat.get("k"))
    assert cat.approve("k", "alice", expected_digest=digest)
    assert not cat.approve("k", "bob", expected_digest=digest)
    assert not cat.reject("missing", "bob", expected_digest=digest)
    assert cat.get("k").reviewed_by == "alice"


def test_review_loop_refuses_a_row_swapped_after_it_was_shown(tmp_path):
    path = tmp_path / "c.sqlite"
    cat = parked_row(path)

    def answer(prompt):
        swap_payload(path)  # lands between the reviewer reading the row and saying yes
        return "y"

    out = io.StringIO()
    counts = approve.review(cat, reviewer="alice", input_fn=answer, out=out)
    assert counts["approved"] == 0
    assert "row changed" in out.getvalue()
    assert cat.get("k").status == AWAITING_APPROVAL


def test_cli_digest_flag(tmp_path):
    path = tmp_path / "c.sqlite"
    cat = parked_row(path)
    digest = payload_digest(cat.get("k"))
    cat.close()
    out = io.StringIO()
    assert approve.main(["--sqlite-path", str(path), "--list"], out=out) == 0
    assert digest[:16] in out.getvalue()

    out = io.StringIO()
    assert (
        approve.main(
            ["--sqlite-path", str(path), "--approve", "k", "--scope", "code", "--digest", "0" * 16], out=out
        )
        == 1
    )
    assert "digest differs" in out.getvalue()

    swap_payload(path)
    out = io.StringIO()
    assert (
        approve.main(
            ["--sqlite-path", str(path), "--approve", "k", "--scope", "code", "--digest", digest[:16]],
            out=out,
        )
        == 1
    )
    assert "digest differs" in out.getvalue()
    cat = SqliteCatalog(path)
    assert cat.get("k").status == AWAITING_APPROVAL
    new = payload_digest(cat.get("k"))
    cat.close()
    assert (
        approve.main(
            ["--sqlite-path", str(path), "--approve", "k", "--scope", "code", "--digest", new[:16]],
            out=io.StringIO(),
        )
        == 0
    )


def test_cli_refuses_an_empty_digest_rather_than_dropping_the_guard(tmp_path):
    path = tmp_path / "c.sqlite"
    parked_row(path)
    with pytest.raises(SystemExit):
        approve.main(["--sqlite-path", str(path), "--approve", "k", "--digest", ""], out=io.StringIO())
    assert SqliteCatalog(path).get("k").status == AWAITING_APPROVAL


def test_cli_digest_must_be_the_printed_length(tmp_path):
    with pytest.raises(SystemExit):
        approve.main(["--sqlite-path", str(tmp_path / "c.sqlite"), "--approve", "k", "--digest", "9"])


def test_writeback_passes_the_digest_to_staging(tmp_path):
    path = tmp_path / "c.sqlite"
    staging = parked_row(path)
    digest = payload_digest(staging.get("k"))
    wb = WritebackCatalog.__new__(WritebackCatalog)
    wb._staging, wb._maybe_flush = staging, lambda: None
    swap_payload(path)
    assert not wb.approve("k", "alice", expected_digest=digest)
    assert not wb.reject("k", "alice", "no", expected_digest=digest)
    assert wb.approve("k", "alice", expected_digest=payload_digest(staging.get("k")))


def test_delta_review_pins_the_digested_row():
    from ai_udf_transpile.catalog import CacheRow
    from ai_udf_transpile.catalog.delta import DeltaCatalog

    row = CacheRow(
        udf_key="k",
        status=AWAITING_APPROVAL,
        catalyst_sql="a + 1",
        updated_at="t0",
        impl_binary=b"\x01",
        tolerance=0.1,
        target_kind="sql",
    )
    sql: list[str] = []
    cat = DeltaCatalog.__new__(DeltaCatalog)
    cat.table = "t"
    cat.spark = type("S", (), {"sql": lambda self, q: sql.append(q)})()
    cat._select = lambda key: row  # type: ignore[method-assign]

    assert not cat.approve("k", "alice", expected_digest="0" * 64)
    assert sql == [], "a digest mismatch must not reach the table"
    cat.approve("k", "alice", expected_digest=payload_digest(row))
    [update] = sql
    assert "updated_at <=> 't0'" in update and "catalyst_sql <=> 'a + 1'" in update
    assert "sha2(impl_binary, 256) <=> '" in update
    assert "tolerance <=> CAST('0.1' AS DOUBLE)" in update and "target_kind <=> 'sql'" in update
    for col in ("source_text", "input_types", "return_type", "captures_json"):
        assert f"{col} <=> " in update

    sql.clear()
    row.tolerance = None
    cat.approve("k", "alice", expected_digest=payload_digest(row))
    assert "tolerance <=> NULL" in sql[0]
