# SPDX-License-Identifier: Apache-2.0
"""The approve CLI: test-scope decisions, signals from other projects, annotations."""

from __future__ import annotations

import io
import json

import pytest
from review_helpers import decision_on, parked, run

from ai_udf_transpile import approve, conf, review
from ai_udf_transpile.catalog import AWAITING_APPROVAL, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.review import APPROVE, REJECT, SCOPE_CODE, SCOPE_TESTS, Approval


@pytest.fixture(autouse=True)
def _reset_conf(monkeypatch):
    monkeypatch.delenv("AI_UDF_TRANSPILE_PROJECT", raising=False)
    conf.reset_runtime()
    yield
    conf.reset_runtime()


def _cli(path, *args):
    out = io.StringIO()
    code = approve.main(["--sqlite-path", str(path), *args], out=out)
    return code, out.getvalue()


def _setup(tmp_path):
    path = tmp_path / "c.sqlite"
    cat = parked(path)
    row = cat.get("k")
    cat.close()
    return path, row


def _decision(
    row, project, decision, reviewer, test_digest=None, scope=SCOPE_TESTS, created_at="2026-12-01T10:00:00"
):
    return Approval(
        project=project,
        code_digest=row.code_digest,
        scope=scope,
        decision=decision,
        reviewer=reviewer,
        test_digest=test_digest or row.test_digest,
        payload_digest="p" * 64,
        created_at=created_at,
    )


def test_describe_shows_digests_spec_history_and_signals(tmp_path):
    path, row = _setup(tmp_path)
    cat = SqliteCatalog(path)
    cat.record_approval(_decision(row, "etl", APPROVE, "alice"))
    cat.record_approval(_decision(row, "ml", REJECT, "bob", test_digest="f" * 64))
    cat.record_approval(_decision(row, "default", REJECT, "carol"))
    cat.close()

    code, text = _cli(path, "--list")
    assert code == 0
    assert f"code      {row.code_digest[:16]}" in text
    assert f"tests     {row.test_digest[:16]}" in text
    assert "tolerance 0.0  partyOnStrings True  pinned examples 0" in text
    assert "(no annotations)" in text
    assert "approvals in project default:" in text and "carol reject tests" in text
    assert "signal: approved in project etl by alice 2026-12-01 (same tests)" in text
    assert "signal: rejected in project ml by bob 2026-12-01 (different tests)" in text


def test_describe_shows_annotations_and_pinned_examples(tmp_path):
    path, row = _setup(tmp_path)
    ann = review.validate_annotations(
        {"params": {"p0": {"format": "enum", "values": ["A", "B"]}}, "examples": [["A"], ["B"]]},
        ["p0"],
        ["string"],
    )
    cat = SqliteCatalog(path)
    cat.set_annotations("default", row.code_digest, ann, "alice")
    assert run(cat).status == AWAITING_APPROVAL
    cat.close()
    code, text = _cli(path, "--list")
    assert '"format": "enum"' in text and '"values": [' in text
    assert "pinned examples 2" in text


def test_approve_defaults_to_tests_scope_in_the_given_project(tmp_path):
    path, row = _setup(tmp_path)
    code, text = _cli(path, "--approve", "k", "--reviewer", "alice", "--project", "etl")
    assert code == 0 and "approved k" in text
    cat = SqliteCatalog(path)
    assert cat.get("k").status == "success"
    [approval] = cat.approvals_for(row.code_digest, "etl")
    assert approval.reviewer == "alice" and approval.scope == SCOPE_TESTS
    assert decision_on(cat, row, "default") is None


def test_project_defaults_from_the_environment(tmp_path, monkeypatch):
    path, row = _setup(tmp_path)
    monkeypatch.setenv("AI_UDF_TRANSPILE_PROJECT", "envproj")
    assert _cli(path, "--approve", "k", "--reviewer", "alice")[0] == 0
    assert decision_on(SqliteCatalog(path), row, "envproj") == APPROVE


def test_scope_code_approves_only_the_exact_rewrite(tmp_path):
    path, row = _setup(tmp_path)
    assert _cli(path, "--approve", "k", "--scope", "code", "--reviewer", "alice", "--project", "etl")[0] == 0
    cat = SqliteCatalog(path)
    [a] = cat.approvals_for(row.code_digest)
    assert (a.scope, a.project) == (SCOPE_CODE, "etl")
    assert decision_on(cat, row, "etl") is None
    assert cat.get("k").status == "success"
    assert cat.get("k").reviewed_by == "alice"


def test_approve_takes_a_reason_in_either_scope(tmp_path):
    path, row = _setup(tmp_path)
    assert _cli(path, "--approve", "k", "--reason", "covers nulls")[0] == 0
    assert [a.reason for a in SqliteCatalog(path).approvals_for(row.code_digest)] == ["covers nulls"]


def test_reject_defaults_to_tests_scope_with_reason(tmp_path):
    path, row = _setup(tmp_path)
    code, _ = _cli(path, "--reject", "k", "--reason", "no unicode", "--reviewer", "bob")
    assert code == 0
    cat = SqliteCatalog(path)
    assert cat.get("k").status == "failed" and "no unicode" in cat.get("k").error
    [a] = cat.approvals_for(row.code_digest)
    assert (a.scope, a.decision, a.reason) == (SCOPE_TESTS, REJECT, "no unicode")


def test_digest_pins_the_test_digest_in_tests_scope(tmp_path):
    path, row = _setup(tmp_path)
    code, text = _cli(path, "--approve", "k", "--digest", "0" * 16)
    assert code == 1 and "digest differs" in text
    payload = approve.payload_digest(row)[:16]
    assert _cli(path, "--approve", "k", "--digest", payload)[0] == 1, (
        "the payload digest is not the tests digest"
    )
    assert SqliteCatalog(path).get("k").status == AWAITING_APPROVAL
    assert _cli(path, "--approve", "k", "--digest", row.test_digest[:16])[0] == 0


def test_digest_pins_the_payload_digest_in_code_scope(tmp_path):
    path, row = _setup(tmp_path)
    assert _cli(path, "--approve", "k", "--scope", "code", "--digest", row.test_digest[:16])[0] == 1
    assert (
        _cli(path, "--approve", "k", "--scope", "code", "--digest", approve.payload_digest(row)[:16])[0] == 0
    )


def test_a_row_without_tests_needs_code_scope(tmp_path):
    path, row = _setup(tmp_path)
    cat = SqliteCatalog(path)
    cat._conn.execute("UPDATE cache SET test_digest = NULL, test_spec_json = NULL")
    cat.close()
    code, text = _cli(path, "--approve", "k")
    assert code == 1 and "no recorded tests; use --scope code" in text
    assert _cli(path, "--approve", "k", "--scope", "code")[0] == 0


def test_interactive_review_asks_about_the_tests(tmp_path):
    path, row = _setup(tmp_path)
    cat = SqliteCatalog(path)
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        return "y"

    counts = approve.review(cat, reviewer="carol", input_fn=answer, out=io.StringIO(), project="etl")
    assert counts["approved"] == 1 and "are these tests sufficient?" in prompts[0]
    assert decision_on(cat, row, "etl") == APPROVE


def test_interactive_reject_records_a_tests_rejection(tmp_path):
    path, row = _setup(tmp_path)
    cat = SqliteCatalog(path)
    answers = iter(["n", "too thin"])
    counts = approve.review(cat, reviewer="d", input_fn=lambda _: next(answers), out=io.StringIO())
    assert counts["rejected"] == 1
    [a] = cat.approvals_for(row.code_digest)
    assert (a.scope, a.decision, a.reason) == (SCOPE_TESTS, REJECT, "too thin")


def test_interactive_review_of_a_row_without_tests_decides_the_rewrite(tmp_path):
    path, row = _setup(tmp_path)
    cat = SqliteCatalog(path)
    cat._conn.execute("UPDATE cache SET test_digest = NULL")
    prompts = []
    counts = approve.review(cat, reviewer="d", input_fn=lambda p: prompts.append(p) or "y", out=io.StringIO())
    assert counts["approved"] == 1 and prompts[0].startswith("approve this rewrite?")
    assert [a.scope for a in cat.approvals_for(row.code_digest)] == [SCOPE_CODE]


def test_interactive_review_with_scope_code_decides_the_rewrite(tmp_path, monkeypatch):
    path, row = _setup(tmp_path)
    prompts = []
    real = approve.review

    def answering(catalog, **kw):
        return real(catalog, input_fn=lambda p: prompts.append(p) or "y", **kw)

    monkeypatch.setattr(approve, "review", answering)
    assert _cli(path, "--scope", "code")[0] == 0
    assert prompts[0].startswith("approve this rewrite?"), "row has tests, but code scope was asked for"
    [a] = SqliteCatalog(path).approvals_for(row.code_digest)
    assert (a.scope, a.decision, a.payload_digest) == (SCOPE_CODE, APPROVE, payload_digest(row))


# -- --annotate ---------------------------------------------------------------


def _write(tmp_path, data, name="ann.json"):
    f = tmp_path / name
    f.write_text(data if isinstance(data, str) else json.dumps(data))
    return str(f)


def test_annotate_records_and_requeues(tmp_path):
    path, row = _setup(tmp_path)
    f = _write(tmp_path, {"params": {"p0": {"format": "json", "fields": {"a": {"presence": "sometimes"}}}}})
    code, text = _cli(path, "--annotate", "k", f, "--reviewer", "alice", "--project", "etl")
    assert code == 0 and "annotated k" in text
    cat = SqliteCatalog(path)
    record = cat.annotations_for("etl", row.code_digest)
    assert record.author == "alice"
    assert record.annotations["params"]["p0"]["fields"]["a"] == {"type": "string", "presence": "sometimes"}
    assert cat.get("k").status == "pending" and cat.get("k").attempt_count == 0
    assert cat.annotations_for("default", row.code_digest) is None


def test_annotate_reports_the_error_path_and_records_nothing(tmp_path):
    path, row = _setup(tmp_path)
    bad = _write(tmp_path, {"params": {"p0": {"format": "json", "fields": {"a": {"presence": "never"}}}}})
    code, text = _cli(path, "--annotate", "k", bad)
    assert code == 1 and "params.p0.a" in text and "presence" in text
    code, text = _cli(
        path, "--annotate", "k", _write(tmp_path, {"params": {"nope": {"format": "json"}}}, "b.json")
    )
    assert code == 1 and "no such parameter" in text
    assert _cli(path, "--annotate", "k", _write(tmp_path, "{not json", "c.json"))[0] == 1
    assert _cli(path, "--annotate", "k", str(tmp_path / "missing.json"))[0] == 1
    assert _cli(path, "--annotate", "zzz", bad)[0] == 1
    cat = SqliteCatalog(path)
    assert cat.annotation_history("default", row.code_digest) == []
    assert cat.get("k").status == AWAITING_APPROVAL


def test_annotate_is_validated_against_the_row_types(tmp_path):
    from ai_udf_transpile.backends.fake import plus_one

    path = tmp_path / "n.sqlite"
    cat = parked(path, func=plus_one, types=("bigint",), ret="bigint")
    cat.close()
    code, text = _cli(path, "--annotate", "k", _write(tmp_path, {"params": {"p0": {"format": "date"}}}))
    assert code == 1 and "annotate string inputs" in text
