# SPDX-License-Identifier: Apache-2.0
"""Review files: export determinism, import idempotence, project scoping, and the round trip."""

from __future__ import annotations

import copy
import io
import json
import logging

import pytest
from review_helpers import ScriptedBackend, decision_on, pending, review_tests, run

from ai_udf_transpile import conf, export, review
from ai_udf_transpile.backends.fake import plus_one
from ai_udf_transpile.catalog import AWAITING_APPROVAL, HIT, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.targets import TranspileResult

ANN = review.validate_annotations({"params": {"p0": {"format": "date"}}}, ["p0"], ["string"])


@pytest.fixture(autouse=True)
def _reset_conf(monkeypatch):
    monkeypatch.delenv("AI_UDF_TRANSPILE_PROJECT", raising=False)
    conf.reset_runtime()
    yield
    conf.reset_runtime()


def _reviewed(path, project="etl", annotations=None):
    """A catalog whose tests were approved in ``project``; leaves conf at that project."""
    conf.set_value(conf.PROJECT, project)
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(path)
    row = pending(cat)
    if annotations:
        cat.set_annotations(project, row.code_digest, annotations, "alice")
    parked = run(cat)
    assert parked.status == AWAITING_APPROVAL
    assert review_tests(cat, "k", review.APPROVE, project=project)
    assert cat.get("k").status == "success"
    return cat


def _fresh(tmp_path, name="fresh.sqlite"):
    cat = SqliteCatalog(tmp_path / name)
    pending(cat)
    return cat


def _cli(*args):
    out = io.StringIO()
    code = export.main(list(args), out=out)
    return code, out.getvalue()


def test_export_is_deterministic_and_shaped(tmp_path):
    cat = _reviewed(tmp_path / "a.sqlite", annotations=ANN)
    data = export.build_review_file(cat, "etl")
    assert export.dumps_review_file(data) == export.dumps_review_file(export.build_review_file(cat, "etl"))
    text = export.dumps_review_file(data)
    assert text.endswith("}\n") and json.loads(text) == data
    assert (data["format"], data["version"], data["project"]) == (export.FORMAT, export.VERSION, "etl")
    [entry] = data["entries"]
    row = cat.get("k")
    assert entry["code_digest"] == row.code_digest
    assert entry["annotations"] == ANN and entry["annotated_by"] == "alice"
    [approval] = entry["approvals"]
    assert (approval["reviewer"], approval["test_digest"]) == ("alice", row.test_digest)
    assert "id" not in approval
    rewrite = entry["rewrite"]
    assert (rewrite["kind"], rewrite["sql"]) == ("catalyst", row.catalyst_sql)
    assert set(rewrite) <= set(review.REWRITE_FIELDS), "only what import reads"


def test_other_projects_are_not_exported(tmp_path):
    cat = _reviewed(tmp_path / "a.sqlite")
    assert export.build_review_file(cat, "ml")["entries"] == []


def test_annotations_only_entry_has_no_rewrite(tmp_path):
    cat = SqliteCatalog(tmp_path / "a.sqlite")
    row = pending(cat)
    cat.set_annotations("etl", row.code_digest, ANN, "bob")
    [entry] = export.build_review_file(cat, "etl")["entries"]
    assert (entry["annotated_by"], entry["approvals"]) == ("bob", [])
    assert "rewrite" not in entry


def test_all_rewrites_adds_unreviewed_successes_sorted(tmp_path):
    cat = _reviewed(tmp_path / "a.sqlite")
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    pending(cat, "k2", func=plus_one, types=("bigint",), ret="bigint")
    assert run(cat, "k2").status == "success"
    assert len(export.build_review_file(cat, "etl")["entries"]) == 1
    entries = export.build_review_file(cat, "etl", all_rewrites=True)["entries"]
    assert [e["code_digest"] for e in entries] == sorted(e["code_digest"] for e in entries)
    extra = next(e for e in entries if e["code_digest"] == cat.get("k2").code_digest)
    assert extra["approvals"] == [] and "annotations" not in extra and extra["rewrite"]["sql"]


def test_java_rewrite_exports_source_not_binary(tmp_path):
    cat = SqliteCatalog(tmp_path / "a.sqlite")
    row = pending(cat)
    result = TranspileResult(
        kind="java_udf", java_source="class A {}", class_name="A", binary=b"\x00jar", entry="call"
    )
    cat.upsert_success(
        udf_key="k",
        source_text=row.source_text,
        param_names=row.param_names,
        input_types=row.input_types,
        input_categories=row.input_categories,
        return_type=row.return_type,
        spark_version="test",
        closure_fingerprint="",
        captures={},
        result=result,
        origin="fake",
        hypothesis_passed=True,
    )
    [entry] = export.build_review_file(cat, "etl", all_rewrites=True)["entries"]
    assert entry["rewrite"]["java_source"] == "class A {}"
    assert b"jar" not in export.dumps_review_file(entry).encode()
    fresh = _fresh(tmp_path)
    data = {"format": export.FORMAT, "version": 1, "project": "etl", "entries": [entry]}
    assert export.import_review_file(fresh, data)["seeds"] == 1
    seed = fresh.seed_for("etl", row.code_digest)
    assert (seed.kind, seed.java_source, seed.class_name, seed.binary) == (
        "java_udf",
        "class A {}",
        "A",
        None,
    )


@pytest.mark.parametrize("annotated", [False, True])
def test_round_trip_serves_the_seed_under_the_imported_approval(tmp_path, annotated):
    src = _reviewed(tmp_path / "a.sqlite", annotations=ANN if annotated else None)
    data = export.build_review_file(src, "etl")
    fresh = _fresh(tmp_path)
    counts = export.import_review_file(fresh, data)
    assert counts == {"annotations": int(annotated), "approvals": 1, "seeds": 1, "skipped": 0}
    backend = ScriptedBackend()
    row = run(fresh, backend=backend)
    assert backend.jobs == [], "the seed replaces the backend call"
    assert (row.status, row.origin, row.reviewed_by) == ("success", "manifest", None)
    assert decision_on(fresh, row, "etl") == review.APPROVE
    assert row.catalyst_sql == src.get("k").catalyst_sql


def test_import_twice_adds_nothing(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite", annotations=ANN), "etl")
    fresh = _fresh(tmp_path)
    export.import_review_file(fresh, data)
    again = export.import_review_file(fresh, data)
    assert (again["annotations"], again["approvals"], again["skipped"]) == (0, 0, 0)
    digest = data["entries"][0]["code_digest"]
    assert len(fresh.approvals_for(digest, "etl")) == 1
    assert len(fresh.annotation_history("etl", digest)) == 1


def test_changed_annotations_append_and_author_defaults(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite", annotations=ANN), "etl")
    fresh = _fresh(tmp_path)
    export.import_review_file(fresh, data)
    newer = copy.deepcopy(data)
    del newer["entries"][0]["annotated_by"]
    newer["entries"][0]["annotations"] = {"params": {"p0": {"format": "enum", "values": ["a"]}}}
    assert export.import_review_file(fresh, newer)["annotations"] == 1
    digest = data["entries"][0]["code_digest"]
    assert [r.author for r in fresh.annotation_history("etl", digest)] == ["review-file", "alice"]


def test_reimport_does_not_revert_a_ui_edit(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite", annotations=ANN), "etl")
    fresh = _fresh(tmp_path)
    export.import_review_file(fresh, data)
    digest = data["entries"][0]["code_digest"]
    edited = review.validate_annotations(
        {"params": {"p0": {"format": "enum", "values": ["a"]}}}, ["p0"], ["string"]
    )
    fresh.set_annotations("etl", digest, edited, "carol")
    assert export.import_review_file(fresh, data)["annotations"] == 0
    assert fresh.annotations_for("etl", digest).annotations == edited
    assert [r.author for r in fresh.annotation_history("etl", digest)] == ["carol", "alice"]


def test_reimport_does_not_outvote_a_later_local_reject(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    fresh = _fresh(tmp_path)
    export.import_review_file(fresh, data)
    assert run(fresh).status == "success"
    assert review_tests(fresh, "k", review.REJECT, project="etl", reviewer="bob")
    assert export.import_review_file(fresh, data)["approvals"] == 0
    digest = data["entries"][0]["code_digest"]
    assert [a.decision for a in fresh.approvals_for(digest, "etl")] == [review.REJECT, review.APPROVE]
    assert fresh.lookup("k")[0] != HIT


@pytest.mark.parametrize("stamp", ["2999-01-01T00:00:00", "", None])
def test_a_future_or_missing_timestamp_is_skipped(tmp_path, caplog, stamp):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    data["entries"][0]["approvals"][0]["created_at"] = stamp
    fresh = _fresh(tmp_path)
    with caplog.at_level(logging.WARNING, logger="ai_udf_transpile.export"):
        assert export.import_review_file(fresh, data)["approvals"] == 0
    assert "in the future" in caplog.text
    assert run(fresh).status == AWAITING_APPROVAL


def test_a_repeated_decision_in_a_later_file_is_not_dropped(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    approve = data["entries"][0]["approvals"][0]
    reject = dict(approve, decision=review.REJECT)
    data["entries"][0]["approvals"] = [dict(reject, created_at="2001-01-01T00:00:00")]
    fresh = _fresh(tmp_path)
    assert export.import_review_file(fresh, data)["approvals"] == 1
    data["entries"][0]["approvals"] += [
        dict(approve, created_at="2002-01-01T00:00:00"),
        dict(reject, created_at="2003-01-01T00:00:00"),
    ]
    assert export.import_review_file(fresh, data)["approvals"] == 2
    digest = data["entries"][0]["code_digest"]
    assert review.latest_decision(fresh.approvals_for(digest, "etl")).decision == review.REJECT
    assert run(fresh).status != "success"


def test_an_older_file_approval_loses_to_a_reject_made_before_the_import(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    for approval in data["entries"][0]["approvals"]:
        approval["created_at"] = "2000-01-01T00:00:00"
    digest = data["entries"][0]["code_digest"]
    fresh = _fresh(tmp_path)
    fresh.record_approval(
        review.Approval(
            project="etl",
            code_digest=digest,
            scope=review.SCOPE_TESTS,
            decision=review.REJECT,
            reviewer="bob",
            test_digest=data["entries"][0]["approvals"][0]["test_digest"],
        )
    )
    assert export.import_review_file(fresh, data)["approvals"] == 1
    assert review.latest_decision(fresh.approvals_for(digest, "etl")).decision == review.REJECT
    assert run(fresh).status == AWAITING_APPROVAL


def test_approvals_are_scoped_to_the_file_project(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    conf.set_value(conf.PROJECT, "default")
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    fresh = _fresh(tmp_path)
    export.import_review_file(fresh, data)
    digest = data["entries"][0]["code_digest"]
    assert fresh.approvals_for(digest, "default") == []
    assert len(fresh.approvals_for(digest, "etl")) == 1
    assert run(fresh).status == AWAITING_APPROVAL, "another project's approval is only a signal"


def _parked_then_imported(tmp_path, project="etl"):
    """A row parked in ``project`` before a review file with its approval is imported."""
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    conf.set_value(conf.PROJECT, project)
    fresh = _fresh(tmp_path)
    assert run(fresh).status == AWAITING_APPROVAL
    assert fresh.lookup("k")[0] != HIT
    export.import_review_file(fresh, data)
    return fresh, data


def test_a_parked_row_is_served_once_an_import_approves_its_tests(tmp_path):
    fresh, _ = _parked_then_imported(tmp_path)
    kind, row = fresh.lookup("k")
    assert kind == HIT and row.status == "success"
    assert [r.udf_key for r in fresh.staged_successes()] == ["k"]
    assert fresh.lookup("k")[0] == HIT


def test_a_parked_row_is_not_served_by_another_projects_approval(tmp_path):
    fresh, _ = _parked_then_imported(tmp_path, project="ml")
    kind, row = fresh.lookup("k")
    assert kind != HIT and row.status == AWAITING_APPROVAL


def test_a_parked_row_stays_parked_under_a_later_reject(tmp_path):
    fresh, data = _parked_then_imported(tmp_path)
    fresh.record_approval(
        review.Approval(
            project="etl",
            code_digest=data["entries"][0]["code_digest"],
            scope=review.SCOPE_TESTS,
            decision=review.REJECT,
            reviewer="bob",
            test_digest=fresh.get("k").test_digest,
        )
    )
    kind, row = fresh.lookup("k")
    assert kind != HIT and row.status == AWAITING_APPROVAL


def test_a_parked_row_is_not_served_after_its_annotations_change_the_tests(tmp_path):
    fresh, data = _parked_then_imported(tmp_path)
    fresh.set_annotations("etl", data["entries"][0]["code_digest"], ANN, "carol")
    kind, row = fresh.lookup("k")
    assert kind != HIT and row.status == "pending"


def test_switching_requireapproval_off_does_not_release_a_parked_row(tmp_path):
    fresh, _ = _parked_then_imported(tmp_path)
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    kind, row = fresh.lookup("k")
    assert kind != HIT and row.status == AWAITING_APPROVAL


def _decision(row, project, scope, decision, **kw):
    return review.Approval(
        project=project,
        code_digest=row.code_digest,
        scope=scope,
        decision=decision,
        reviewer="bob",
        test_digest=row.test_digest,
        **kw,
    )


def test_a_tied_approve_and_reject_leave_the_row_parked(tmp_path):
    conf.set_value(conf.PROJECT, "etl")
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    fresh = _fresh(tmp_path)
    assert run(fresh).status == AWAITING_APPROVAL
    row = fresh.get("k")
    for decision in (review.APPROVE, review.REJECT):
        fresh.record_approval(
            _decision(row, "etl", review.SCOPE_TESTS, decision, created_at="2020-01-01T00:00:00")
        )
    assert fresh.lookup("k")[0] != HIT


@pytest.mark.parametrize("pinned,served", [("same", True), ("other", False)])
def test_a_code_scope_approval_serves_only_its_own_payload(tmp_path, pinned, served):
    conf.set_value(conf.PROJECT, "etl")
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    fresh = _fresh(tmp_path)
    assert run(fresh).status == AWAITING_APPROVAL
    row = fresh.get("k")
    digest = payload_digest(row) if pinned == "same" else "0" * 64
    fresh.record_approval(_decision(row, "etl", review.SCOPE_CODE, review.APPROVE, payload_digest=digest))
    assert (fresh.lookup("k")[0] == HIT) is served


def test_invalid_annotations_skip_the_entry_and_log(tmp_path, caplog):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    data["entries"][0]["annotations"] = {"params": {"nope": {"format": "date"}}}
    fresh = _fresh(tmp_path)
    with caplog.at_level(logging.WARNING, logger="ai_udf_transpile.export"):
        counts = export.import_review_file(fresh, data)
    assert counts == {"annotations": 0, "approvals": 0, "seeds": 0, "skipped": 1}
    assert "no such parameter" in caplog.text
    digest = data["entries"][0]["code_digest"]
    assert fresh.annotations_for("etl", digest) is None and fresh.approvals_for(digest) == []


def test_entry_whose_digest_does_not_match_its_signature_is_skipped(tmp_path):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl")
    data["entries"][0]["source_text"] += "\n# edited"
    assert export.import_review_file(_fresh(tmp_path), data)["skipped"] == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("approvals", [None]),
        ("approvals", "approve"),
        ("approvals", [{"decision": "approve"}]),
        ("rewrite", {"kind": "catalyst", "sql": 42}),
        ("rewrite", {"kind": "cobol", "sql": "1"}),
        ("rewrite", {"kind": "java_udf", "class_name": "A"}),
        ("rewrite", ["catalyst"]),
    ],
)
def test_a_malformed_record_skips_its_entry_and_the_import_goes_on(tmp_path, caplog, field, value):
    data = export.build_review_file(_reviewed(tmp_path / "a.sqlite", annotations={"notes": "n"}), "etl")
    good = copy.deepcopy(data["entries"][0])
    data["entries"][0][field] = value
    digest = good["code_digest"]
    fresh = _fresh(tmp_path)
    with caplog.at_level(logging.WARNING, logger="ai_udf_transpile.export"):
        counts = export.import_review_file(fresh, data)
    assert counts == {"annotations": 0, "approvals": 0, "seeds": 0, "skipped": 1}
    assert fresh.annotations_for("etl", digest) is None and fresh.approvals_for(digest) == []
    assert fresh.seed_for("etl", digest) is None, "nothing from a skipped entry is stored"
    data["entries"].append(good)
    counts = export.import_review_file(fresh, data)
    assert (counts["skipped"], counts["approvals"], counts["seeds"]) == (1, len(good["approvals"]), 1)


@pytest.mark.parametrize(
    "bad",
    [
        {"format": "other", "version": 1, "project": "etl", "entries": []},
        {"format": export.FORMAT, "version": 2, "project": "etl", "entries": []},
        {"format": export.FORMAT, "version": 1, "project": "", "entries": []},
        {"format": export.FORMAT, "version": 1, "project": "etl", "entries": {}},
    ],
)
def test_wrong_format_raises(tmp_path, bad):
    with pytest.raises(ValueError):
        export.import_review_file(SqliteCatalog(tmp_path / "c.sqlite"), bad)


def test_import_configured_never_raises_and_keeps_going(tmp_path, caplog):
    good = tmp_path / "good.json"
    good.write_text(
        export.dumps_review_file(export.build_review_file(_reviewed(tmp_path / "a.sqlite"), "etl"))
    )
    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"format": "nope"}')
    garbage = tmp_path / "garbage.json"
    garbage.write_text("not json")
    fresh = _fresh(tmp_path)
    paths = f"{wrong}, {tmp_path / 'missing.json'},{garbage},,{good}"
    conf.set_value(conf.REVIEW_FILES, paths)
    with caplog.at_level(logging.WARNING, logger="ai_udf_transpile.export"):
        export.import_configured(fresh)
    assert caplog.text.count("not imported") == 3
    assert len(fresh.approvals_for(fresh.get("k").code_digest, "etl")) == 1


def test_import_configured_skips_a_catalog_without_a_review_store(tmp_path, caplog):
    conf.set_value(conf.REVIEW_FILES, str(tmp_path / "whatever.json"))
    with caplog.at_level(logging.WARNING, logger="ai_udf_transpile.export"):
        export.import_configured(object())
    assert "no review store" in caplog.text


def test_cli_export_to_stdout_and_file(tmp_path, monkeypatch):
    path = tmp_path / "a.sqlite"
    _reviewed(path).close()
    code, text = _cli("--sqlite-path", str(path), "--project", "etl")
    assert code == 0 and len(json.loads(text)["entries"]) == 1
    target = tmp_path / "review.json"
    code, msg = _cli(
        "--sqlite-path", str(path), "--project", "etl", "--output", str(target), "--all-rewrites"
    )
    assert code == 0 and "wrote 1 entries" in msg and target.read_text() == text
    monkeypatch.setenv("AI_UDF_TRANSPILE_PROJECT", "etl")
    assert _cli("--sqlite-path", str(path))[1] == text
    assert json.loads(_cli("--sqlite-path", str(path), "--project", "ml")[1])["entries"] == []


def test_cli_import_and_errors(tmp_path):
    src = tmp_path / "a.sqlite"
    _reviewed(src).close()
    _, text = _cli("--sqlite-path", str(src), "--project", "etl")
    review_file = tmp_path / "review.json"
    review_file.write_text(text)
    dest = tmp_path / "b.sqlite"
    fresh = SqliteCatalog(dest)
    digest = pending(fresh).code_digest
    fresh.close()
    code, msg = _cli("--sqlite-path", str(dest), "--import", str(review_file))
    assert code == 0 and "1 approvals" in msg and "1 seeds" in msg
    fresh = SqliteCatalog(dest)
    assert len(fresh.approvals_for(digest, "etl")) == 1
    fresh.close()
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "nope"}')
    code, msg = _cli("--sqlite-path", str(dest), "--import", str(bad))
    assert code == 1 and msg.startswith("error:")
    assert _cli("--sqlite-path", str(dest), "--import", str(tmp_path / "missing.json"))[0] == 1
    with pytest.raises(SystemExit):
        _cli("--sqlite-path", str(dest), "--import", str(review_file), "--output", "x")


@pytest.mark.spark
def test_enable_imports_the_configured_review_files(spark, sqlite_path, tmp_path):
    from ai_udf_transpile import enable

    src = _reviewed(tmp_path / "a.sqlite")
    data = export.build_review_file(src, "etl")
    review_file = tmp_path / "review.json"
    review_file.write_text(export.dumps_review_file(data))
    conf.reset_runtime()
    keys = (conf.REVIEW_FILES, conf.PROJECT)
    try:
        spark.conf.set(conf.REVIEW_FILES, str(review_file))
        spark.conf.set(conf.PROJECT, "etl")
        catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
        digest = data["entries"][0]["code_digest"]
        assert len(catalog.approvals_for(digest, "etl")) == 1
        assert catalog.seed_for("etl", digest) is not None
    finally:
        for key in keys:
            spark.conf.unset(key)
