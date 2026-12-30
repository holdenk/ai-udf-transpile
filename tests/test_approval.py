# SPDX-License-Identifier: Apache-2.0
"""requireApproval: AI rewrites park in awaiting_approval until a person signs off."""

from __future__ import annotations

import io

import pytest
from review_helpers import pending, run

from ai_udf_transpile import approve, conf
from ai_udf_transpile.approval import (
    approval_reasons,
    network_modules_used,
    parse_triggers,
)
from ai_udf_transpile.backends.fake import kms_encrypt, plus_one
from ai_udf_transpile.catalog import AWAITING_APPROVAL, HIT, WAIT, CacheRow, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.catalog.writeback import WritebackCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.targets import TranspileResult
from ai_udf_transpile.worker import process_row

# -- policy ----------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("", set()),
        ("none", set()),
        ("false", set()),
        ("all", {"all"}),
        ("TRUE", {"all"}),
        ("string, network", {"string", "network"}),
        ("hard", {"string", "struct", "map", "array", "network"}),
        ("string,bogus", {"string"}),
    ],
)
def test_parse_triggers(raw, expected):
    assert parse_triggers(raw) == expected


def test_network_detection():
    assert network_modules_used(canonical_source_from_func(kms_encrypt)) == ["boto3"]
    assert network_modules_used(canonical_source_from_func(plus_one)) == []
    src = "def f(u: str) -> str:\n    from urllib.request import urlopen\n    return urlopen(u).read()\n"
    assert network_modules_used(src) == ["urllib.request", "urlopen"]
    assert network_modules_used("def f(x: str) -> str:\n    return requests.get(x).text\n") == ["requests"]
    # Captured module (keys.extract_captures stores stdlib modules this way).
    assert network_modules_used("def f(x): return x", {"s": {"__module__": "socket"}}) == ["socket"]


def test_approval_reasons_by_type_and_origin():
    hard = parse_triggers("hard")
    assert approval_reasons(input_types=["bigint"], return_type="bigint", triggers=hard) == []
    assert approval_reasons(input_types=["string"], return_type="bigint", triggers=hard) == ["string type"]
    assert approval_reasons(input_types=["bigint"], return_type="struct<a:int>", triggers=hard) == [
        "struct type"
    ]
    assert approval_reasons(
        input_types=["map<string,string>"], return_type="bigint", triggers=parse_triggers("map")
    ) == ["map type"]
    # Not AI output: never gated.
    assert approval_reasons(input_types=["string"], return_type="string", origin="human", triggers=hard) == []
    assert (
        approval_reasons(
            input_types=["bigint"], return_type="bigint", origin="bytecode", triggers=parse_triggers("all")
        )
        == []
    )
    reasons = approval_reasons(
        input_types=["string", "string"],
        return_type="string",
        source_text=canonical_source_from_func(kms_encrypt),
        triggers=parse_triggers("network"),
    )
    assert reasons == ["network call (boto3)"]


def test_conf_default_is_off():
    assert approval_reasons(input_types=["string"], return_type="string") == []


# -- worker + catalog ------------------------------------------------------


def test_worker_parks_string_udf_and_approve_serves_it(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    row = run(cat)
    assert row.status == AWAITING_APPROVAL
    assert row.catalyst_sql  # the rewrite is kept for the reviewer
    assert cat.lookup("k")[0] == WAIT
    assert cat.staged_successes() == []  # never published while parked
    # Not reclaimed as a stale claim.
    assert cat.reclaim_stale(0, 3) == 0
    assert cat.get("k").status == AWAITING_APPROVAL

    assert [r.udf_key for r in cat.awaiting_approval()] == ["k"]
    assert cat.approve("k", "alice", expected_digest=payload_digest(cat.get("k")))
    kind, row = cat.lookup("k")
    assert kind == HIT
    assert (row.reviewed_by, row.status) == ("alice", "success")
    assert row.reviewed_at
    assert [r.udf_key for r in cat.staged_successes()] == ["k"]
    assert not cat.approve("k", "alice", expected_digest=payload_digest(cat.get("k"))), (
        "second approve is a no-op"
    )


def test_worker_does_not_park_ungated_types(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "string,network")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat, func=plus_one)
    assert run(cat).status == "success"


def test_reject_fails_with_reason_and_keeps_candidate(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat, func=plus_one)
    run(cat)
    assert cat.reject("k", "bob", "off by one on negatives", expected_digest=payload_digest(cat.get("k")))
    row = cat.get("k")
    assert row.status == "failed"
    assert row.error == "rejected by reviewer bob: off by one on negatives"
    assert row.catalyst_sql == "_udf_param_0 + 1"
    assert row.reviewed_by == "bob"
    assert cat.lookup("k")[0] == WAIT  # cooldown, like any failure


def test_new_payload_clears_review(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat, func=plus_one)
    run(cat)
    cat.approve("k", "alice", expected_digest=payload_digest(cat.get("k")))
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1 + _udf_param_0"), "fake")
    row = cat.get("k")
    assert row.reviewed_at is None and row.reviewed_by is None
    assert cat.lookup("k")[0] == WAIT, "a fresh payload needs a fresh review"
    assert cat.get("k").status == AWAITING_APPROVAL


def test_turning_approval_on_parks_existing_unreviewed_success(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    assert run(cat).status == "success"
    assert cat.lookup("k")[0] == HIT
    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    assert cat.lookup("k")[0] == WAIT
    assert cat.get("k").status == AWAITING_APPROVAL
    cat.approve("k", "alice", expected_digest=payload_digest(cat.get("k")))
    assert cat.lookup("k")[0] == HIT, "an approved row stays served"


def test_human_rows_are_never_parked(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="concat('hi ', _udf_param_0)"), "human")
    assert cat.lookup("k")[0] == HIT


def test_schema_migration_adds_review_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE cache (udf_key TEXT PRIMARY KEY, return_type TEXT NOT NULL, "
        "status TEXT NOT NULL, attempt_count INTEGER NOT NULL DEFAULT 0)"
    )
    conn.commit()
    conn.close()
    SqliteCatalog(path).close()
    cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(cache)")}
    assert {"reviewed_by", "reviewed_at"} <= cols


# -- write-back: an unreviewed shared row is not served ----------------------


def _bare_writeback(staging, remote):
    wb = WritebackCatalog.__new__(WritebackCatalog)
    wb._staging = staging
    wb._available = True
    wb._remote_success = lambda key: remote if remote and remote.udf_key == key else None
    wb._maybe_flush = lambda: None
    return wb


def test_writeback_unreviewed_remote_is_parked_locally(tmp_path):
    writer = SqliteCatalog(tmp_path / "w.sqlite")
    pending(writer)
    remote = run(writer)  # writer runs without requireApproval
    assert remote.status == "success" and remote.reviewed_at is None

    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    reader = _bare_writeback(SqliteCatalog(tmp_path / "r.sqlite"), remote)
    kind, row = reader.lookup("k")
    assert kind == WAIT
    assert row.status == AWAITING_APPROVAL
    assert reader.approve("k", "alice", expected_digest=payload_digest(reader.get("k")))
    local = reader._staging.get("k")
    assert local.status == "success" and local.written_back_at is None, "approval is re-published"
    assert reader.lookup("k")[0] == HIT


def test_writeback_reviewed_remote_is_served(tmp_path):
    writer = SqliteCatalog(tmp_path / "w.sqlite")
    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    pending(writer)
    run(writer)
    writer.approve("k", "alice", expected_digest=payload_digest(writer.get("k")))
    remote = writer.get("k")
    blind = _bare_writeback(SqliteCatalog(tmp_path / "b.sqlite"), remote)
    assert blind.lookup("k")[0] == WAIT, "the row says reviewed, but no decision is visible here"
    assert blind._staging.get("k").reviewed_by is None, "a parked copy carries no stamp"
    reader = _bare_writeback(SqliteCatalog(tmp_path / "r.sqlite"), remote)
    reader._staging.merge_remote(writer.approvals_for(remote.code_digest), [])
    kind, row = reader.lookup("k")
    assert kind == HIT
    assert reader._staging.get("k").reviewed_by == "alice"


@pytest.mark.parametrize("origin", ["human", "bytecode"])
def test_writeback_remote_exempt_origin_is_not_trusted(tmp_path, origin):
    # Anyone who can append to the shared table can write origin='human':
    # only a row registered here earns the exemption.
    writer = SqliteCatalog(tmp_path / "w.sqlite")
    pending(writer)
    writer.mark_success("k", TranspileResult(kind="catalyst", sql="concat('hi ', _udf_param_0)"), origin)
    remote = writer.get("k")
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    assert writer.lookup("k")[0] == HIT, "the writer's own row stays exempt"

    reader = _bare_writeback(SqliteCatalog(tmp_path / "r.sqlite"), remote)
    kind, row = reader.lookup("k")
    assert kind == WAIT and row.status == AWAITING_APPROVAL
    local = reader._staging.get("k")
    assert local.origin == f"writeback:{origin}", "the backfilled copy keeps provenance, not the exemption"
    assert reader.lookup("k")[0] == WAIT
    assert reader.approve("k", "alice", expected_digest=payload_digest(reader.get("k")))
    assert reader.lookup("k")[0] == HIT


def test_writeback_local_rejection_beats_remote_approval(tmp_path):
    # Reader parks an unreviewed shared rewrite and rejects it.
    writer = SqliteCatalog(tmp_path / "w.sqlite")
    pending(writer)
    unreviewed = run(writer)
    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    reader = _bare_writeback(SqliteCatalog(tmp_path / "r.sqlite"), unreviewed)
    assert reader.lookup("k")[0] == WAIT
    assert reader.reject("k", "bob", "wrong on unicode", expected_digest=payload_digest(reader.get("k")))

    # Another reader then approves and publishes the very same payload.
    writer.mark_awaiting_approval("k")
    assert writer.approve("k", "alice", expected_digest=payload_digest(writer.get("k")))
    reader._remote_success = lambda key: writer.get(key)
    kind, row = reader.lookup("k")
    assert kind == WAIT and row.status == "failed", "local rejection must hold"

    # Still held once the cooldown has expired and the row re-pends.
    reader._staging._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")
    assert reader.lookup("k")[0] == WAIT

    # A different approved payload is a different candidate: served.
    writer.mark_success("k", TranspileResult(kind="catalyst", sql="'hi ' || _udf_param_0"), "fake")
    writer.mark_awaiting_approval("k")
    assert writer.approve("k", "alice", expected_digest=payload_digest(writer.get("k")))
    assert reader.lookup("k")[0] == HIT


class _SqlBackend:
    name = "fake"

    def __init__(self, sql):
        self.sql = sql

    def run(self, job, sandbox):
        return TranspileResult(kind="catalyst", sql=self.sql)


@pytest.mark.parametrize("retry_verifies", [False, True])
def test_writeback_local_rejection_outlives_a_retry(tmp_path, retry_verifies):
    writer = SqliteCatalog(tmp_path / "w.sqlite")
    pending(writer)
    unreviewed = run(writer)
    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    reader = _bare_writeback(SqliteCatalog(tmp_path / "r.sqlite"), unreviewed)
    assert reader.lookup("k")[0] == WAIT
    assert reader.reject("k", "bob", "wrong on unicode", expected_digest=payload_digest(reader.get("k")))
    writer.mark_awaiting_approval("k")
    assert writer.approve("k", "alice", expected_digest=payload_digest(writer.get("k")))
    reader._remote_success = lambda key: writer.get(key)

    # The cooldown expires and the reader's worker retries with a different
    # candidate. Failing writes that candidate over the rejected one; passing
    # parks it for review and clears the reviewed_* stamp.
    reader._staging._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")
    assert reader.claim("k", "fake")
    verdict = (True, None) if retry_verifies else (False, "mismatch")
    process_row(
        reader,
        reader._staging.get("k"),
        _SqlBackend("'hi ' || _udf_param_0"),
        spark=None,
        verify_fn=lambda **k: verdict,
    )
    local = reader._staging.get("k")
    assert local.status == (AWAITING_APPROVAL if retry_verifies else "failed")
    kind, row = reader.lookup("k")
    assert kind == WAIT, "the shared table must not serve the payload rejected here"
    assert row.catalyst_sql == "'hi ' || _udf_param_0"


@pytest.mark.parametrize("rejected_first", [False, True])
def test_an_approved_row_that_is_checked_again_is_not_a_rejected_one(tmp_path, rejected_first):
    conf.set_value(conf.REQUIRE_APPROVAL, "string")
    conf.set_value(conf.TOLERANCE, "0.1")
    local = SqliteCatalog(tmp_path / "c.sqlite")
    pending(local)
    run(local)
    if rejected_first:
        assert local.reject("k", "alice", expected_digest=payload_digest(local.get("k")))
        local._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")
        run(local)
    assert local.approve("k", "alice", expected_digest=payload_digest(local.get("k")))
    wb = _bare_writeback(local, local.get("k"))
    conf.set_value(conf.TOLERANCE, "0")
    assert wb.lookup("k")[0] == WAIT, "checked at a looser tolerance than this session's"
    conf.set_value(conf.TOLERANCE, "0.1")
    assert wb.lookup("k")[0] == HIT, "the shared copy is the payload alice approved"


# -- the review script -------------------------------------------------------


def _parked(tmp_path, n=2):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    path = tmp_path / "c.sqlite"
    cat = SqliteCatalog(path)
    keys = []
    for i in range(n):
        key = f"{i}abc{i}"
        pending(cat, key)
        run(cat, key)
        keys.append(key)
    cat.close()
    return str(path), keys


def test_cli_list(tmp_path):
    path, keys = _parked(tmp_path)
    out = io.StringIO()
    assert approve.main(["--sqlite-path", path, "--list"], out=out) == 0
    text = out.getvalue()
    for key in keys:
        assert key in text
    assert "string type" in text
    assert "concat" in text.lower() or "_udf_param_0" in text


def test_sampling_is_off_by_default():
    assert conf.DEFAULTS[conf.SAMPLING] == "false"


def test_cli_calls_out_missing_samples(tmp_path):
    path, keys = _parked(tmp_path)
    out = io.StringIO()
    assert approve.main(["--sqlite-path", path, "--list"], out=out) == 0
    text = out.getvalue()
    assert f"warning: {len(keys)} of {len(keys)} rewrite(s) have no sampled real inputs" in text
    assert text.count("NO REAL INPUT ROWS SAMPLED") == len(keys)
    assert "aiUdfTranspile.sampling=true" in text


def test_cli_shows_samples_instead_of_warning(tmp_path):
    path, keys = _parked(tmp_path, n=1)
    cat = SqliteCatalog(path)
    cat.record_samples(keys[0], [["bo"]])
    cat.close()
    out = io.StringIO()
    assert approve.main(["--sqlite-path", path, "--list"], out=out) == 0
    text = out.getvalue()
    assert "NO REAL INPUT ROWS SAMPLED" not in text
    assert "warning:" not in text
    assert "['bo']" in text


def test_no_samples_warning_skips_unsampleable_types():
    assert not approve.sampleable(["bigint", "double"])
    assert approve.sampleable(["bigint", "map<string,string>"])
    assert approve.sampleable(["array<string>"])
    assert approve.sampleable(["timestamp"])


def test_cli_approve_and_reject_by_prefix(tmp_path):
    path, keys = _parked(tmp_path)
    out = io.StringIO()
    assert approve.main(["--sqlite-path", path, "--approve", "0abc", "--reviewer", "alice"], out=out) == 0
    assert (
        approve.main(
            ["--sqlite-path", path, "--reject", "1a", "--reason", "nope", "--reviewer", "bob"], out=out
        )
        == 0
    )
    assert approve.main(["--sqlite-path", path, "--approve", "zzz"], out=out) == 1
    cat = SqliteCatalog(path)
    assert cat.get(keys[0]).status == "success"
    assert "alice" in [a.reviewer for a in cat.approvals_for(cat.get(keys[0]).code_digest)]
    assert cat.get(keys[1]).status == "failed" and "nope" in cat.get(keys[1]).error


def test_interactive_review(tmp_path):
    path, keys = _parked(tmp_path, n=3)
    cat = SqliteCatalog(path)
    answers = iter(["?", "y", "n", "looks wrong", "skip"])
    out = io.StringIO()
    counts = approve.review(cat, reviewer="carol", input_fn=lambda _: next(answers), out=out)
    assert counts == {"approved": 1, "rejected": 1, "skipped": 1}
    assert "please answer" in out.getvalue()
    assert cat.get(keys[0]).status == "success"
    assert cat.get(keys[1]).error == "rejected by reviewer carol: looks wrong"
    assert cat.get(keys[2]).status == AWAITING_APPROVAL


def test_interactive_quit_and_eof(tmp_path):
    path, keys = _parked(tmp_path, n=2)
    cat = SqliteCatalog(path)

    def eof(_):
        raise EOFError

    counts = approve.review(cat, reviewer="d", input_fn=eof, out=io.StringIO())
    assert counts == {"approved": 0, "rejected": 0, "skipped": 2}
    assert len(cat.awaiting_approval()) == 2


def test_resolve_ambiguous_prefix(tmp_path):
    path, _ = _parked(tmp_path)
    rows = SqliteCatalog(path).awaiting_approval()
    with pytest.raises(KeyError, match="ambiguous"):
        approve.resolve(rows, "")


def test_browse_is_read_only(tmp_path):
    path, keys = _parked(tmp_path, n=3)
    cat = SqliteCatalog(path)
    answers = iter(["n", "p", "p", "huh", "3", "q"])
    out = io.StringIO()
    shown = approve.browse(cat, input_fn=lambda _: next(answers), out=out)
    text = out.getvalue()
    assert shown == 3
    assert "read-only" in text
    assert "already at the first row" in text
    assert "please answer n, p" in text
    assert "[3/3]" in text
    assert [r.udf_key for r in cat.awaiting_approval()] == keys  # nothing changed
    assert all(cat.get(k).reviewed_at is None for k in keys)


def test_browse_ends_at_last_row_and_cli(tmp_path, monkeypatch):
    path, _ = _parked(tmp_path, n=2)
    cat = SqliteCatalog(path)
    answers = iter(["", ""])
    out = io.StringIO()
    assert approve.browse(cat, input_fn=lambda _: next(answers), out=out) == 2
    assert "end of list" in out.getvalue()
    cat.close()

    monkeypatch.setattr("sys.stdin", io.StringIO("2\nq\n"))
    out = io.StringIO()
    assert approve.main(["--sqlite-path", path, "--browse"], out=out) == 0
    assert "[1/2]" in out.getvalue() and "[2/2]" in out.getvalue()
    assert len(SqliteCatalog(path).awaiting_approval()) == 2


def test_browse_empty(tmp_path):
    out = io.StringIO()
    assert approve.browse(SqliteCatalog(tmp_path / "e.sqlite"), input_fn=lambda _: "q", out=out) == 0
    assert "nothing awaiting approval" in out.getvalue()


def test_describe_shows_a_rust_rewrite():
    """A parked Rust row is native code: the reviewer must see its source, not an empty SQL rewrite."""
    rs = "pub fn udf(x: Option<i64>) -> Result<Option<i64>, String> { Ok(x.map(|v| v + 1)) }"
    row = CacheRow(
        udf_key="k",
        source_text="def plus_one(x: int) -> int:\n    return x + 1\n",
        param_names=["x"],
        input_types=["bigint"],
        return_type="bigint",
        status=AWAITING_APPROVAL,
        target_kind="rust",
        impl_source=rs,
    )
    text = approve.describe(row)
    assert "rust row function" in text and "Ok(x.map(|v| v + 1))" in text
    assert "catalyst sql" not in text


def test_describe_shows_the_java_and_the_kernel_of_a_gpu_rewrite():
    row = CacheRow(
        udf_key="k", target_kind="gpu_kernel", impl_class="J", impl_source="class J {}", impl_entry="CUDA {}"
    )
    text = approve.describe(row)
    assert "gpu_kernel, class J" in text and "class J {}" in text and "CUDA {}" in text
