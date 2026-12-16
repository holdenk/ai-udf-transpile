# SPDX-License-Identifier: Apache-2.0
"""SQLite review store: test decisions, the serving gate, annotations, seeds, and the digest columns."""

from __future__ import annotations

import sqlite3

import pytest
from review_helpers import decision_on, parked, pending, review_tests, run

from ai_udf_transpile import conf, review
from ai_udf_transpile.approval import PARK, SERVE, STALE, gate
from ai_udf_transpile.backends.fake import plus_one
from ai_udf_transpile.catalog import AWAITING_APPROVAL, HIT, WAIT, payload_digest
from ai_udf_transpile.catalog.sqlite import _SCHEMA, SqliteCatalog
from ai_udf_transpile.review import APPROVE, REJECT, SCOPE_CODE, SCOPE_TESTS, Approval
from ai_udf_transpile.targets import TranspileResult

DATE = review.validate_annotations({"params": {"p0": {"format": "date"}}}, ["p0"], ["string"])


@pytest.fixture(autouse=True)
def _reset_conf():
    conf.reset_runtime()
    yield
    conf.reset_runtime()


def _tests_approval(row, decision, reviewer="alice", project="p", created_at=None):
    return Approval(
        project=project,
        code_digest=row.code_digest,
        scope=SCOPE_TESTS,
        decision=decision,
        reviewer=reviewer,
        test_digest=row.test_digest,
        created_at=created_at,
    )


# -- columns, migration ------------------------------------------------------


def test_migration_from_an_old_schema_backfills_code_digest(tmp_path):
    path = tmp_path / "old.sqlite"
    seeded = parked(tmp_path / "seed.sqlite")
    row = seeded.get("k")
    conn = sqlite3.connect(path)
    conn.execute(_SCHEMA)  # the schema before review columns
    conn.execute(
        "INSERT INTO cache (udf_key, source_text, param_names, input_types, input_categories, return_type, "
        "closure_fingerprint, status, attempt_count) VALUES (?, ?, ?, ?, ?, ?, ?, 'success', 0)",
        ("old", row.source_text, '["p0"]', '["string"]', '["string"]', "string", ""),
    )
    conn.commit()
    conn.close()

    cat = SqliteCatalog(path)
    old = cat.get("old")
    assert old.code_digest == row.code_digest == review.row_code_digest(old)
    assert old.test_digest is None and old.test_spec == {}
    stored = cat._conn.execute("SELECT code_digest FROM cache WHERE udf_key = 'old'").fetchone()[0]
    assert stored == row.code_digest, "stored too: set_annotations finds rows by it"
    SqliteCatalog(path).close()  # a second open is a no-op


def test_code_digest_is_stored_on_insert_and_upsert(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    assert row.code_digest == review.row_code_digest(row)
    cat.upsert_success(
        udf_key="u",
        source_text=row.source_text,
        param_names=row.param_names,
        input_types=row.input_types,
        input_categories=row.input_categories,
        return_type=row.return_type,
        spark_version="other-spark",
        closure_fingerprint="",
        captures={},
        result=TranspileResult(kind="catalyst", sql="x"),
        origin="writeback",
        hypothesis_passed=True,
        test_digest="t" * 64,
        test_spec={"a": 1},
    )
    up = cat.get("u")
    assert up.code_digest == row.code_digest, "same UDF on another Spark version keeps its code digest"
    assert (up.test_digest, up.test_spec) == ("t" * 64, {"a": 1})


def test_worker_stores_the_tests_it_verified_against(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    # The worker always verifies string rewrites as if partyOnStrings were on.
    spec = review.spec_for(row.code_digest, {}, tolerance=0.0, party_on_strings=True)
    assert row.test_spec == spec and row.test_digest == review.spec_digest(spec)
    assert review.current_digest(row, {}) == row.test_digest
    assert review.current_digest(row, DATE) != row.test_digest
    assert review.current_digest(row, {"notes": "n"}) == row.test_digest
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1"), "fake")
    assert cat.get("k").test_digest is None, "a payload written without tests carries none"
    assert review.current_digest(cat.get("k"), {}) is None


# -- latest_decision, timestamps ---------------------------------------------


def test_latest_decision_newest_wins_and_a_tie_goes_to_reject():
    def a(decision, at):
        return Approval("p", "c", SCOPE_TESTS, decision, "x", created_at=at)

    assert review.latest_decision([]) is None
    old, new = a(APPROVE, "2026-12-01T10:00:00"), a(REJECT, "2026-12-01T10:00:01")
    assert review.latest_decision([new, old]) is new
    assert review.latest_decision([a(APPROVE, "2026-12-01T10:00:02"), new]).decision == APPROVE
    tie = [a(APPROVE, "2026-12-01T10:00:00.5"), a(REJECT, "2026-12-01T10:00:00.5")]
    assert review.latest_decision(tie).decision == REJECT
    assert review.latest_decision(tie[::-1]).decision == REJECT


def test_microsecond_timestamps_sort_against_old_second_resolution_ones():
    stamp = review.now()
    assert len(stamp) == len("2026-12-01T10:00:00.123456") and stamp.endswith(tuple("0123456789"))
    assert "2026-12-01T10:00:00" < "2026-12-01T10:00:00.000000" < "2026-12-01T10:00:00.5"
    assert "2026-12-01T10:00:00.999999" < "2026-12-01T10:00:01"
    assert "2026-12-01T10:00:00" < review.now()


def test_decisions_in_the_same_second_keep_their_order(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    for decision in (APPROVE, REJECT, APPROVE):
        assert review_tests(cat, "k", decision)
    row = cat.get("k")
    assert [a.decision for a in cat.approvals_for(row.code_digest)] == [APPROVE, REJECT, APPROVE]
    assert decision_on(cat, row) == APPROVE


# -- test decisions ----------------------------------------------------------


def test_approve_tests_serves_the_parked_row_without_stamping_it(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    assert review_tests(cat, "k", APPROVE, reviewer="alice", reason="covers nulls")
    served = cat.get("k")
    assert served.status == "success" and served.written_back_at is None
    assert (served.reviewed_by, served.reviewed_at) == (None, None), "the decision is the record"
    assert [r.udf_key for r in cat.staged_successes()] == ["k"]
    assert cat.lookup("k")[0] == HIT

    [a] = cat.approvals_for(row.code_digest)
    assert (a.project, a.scope, a.decision, a.reviewer, a.reason) == (
        "default",
        SCOPE_TESTS,
        APPROVE,
        "alice",
        "covers nulls",
    )
    assert a.test_digest == row.test_digest and a.spec == row.test_spec
    assert a.payload_digest == payload_digest(row) and a.udf_key == "k" and a.id and a.created_at


def test_review_tests_is_pinned_to_the_digests(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    for bad in ("0" * 64, ""):
        assert not review_tests(cat, "k", APPROVE, expected_test_digest=bad)
    for decision in (APPROVE, REJECT):
        assert not review_tests(cat, "k", decision, expected_digest="0" * 64), "payload pin, both decisions"
    assert not cat.review_tests("nope", "alice", APPROVE, project="p", expected_test_digest=row.test_digest)
    assert cat.approvals_for(row.code_digest) == [], "a refused decision leaves no record"
    assert cat.get("k").status == AWAITING_APPROVAL
    assert review_tests(cat, "k", APPROVE, expected_digest=payload_digest(row))


def test_review_tests_refuses_a_row_without_tests(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1"), "fake")
    assert cat.get("k").test_digest is None
    assert not cat.review_tests("k", "alice", APPROVE, project="default", expected_test_digest="")


def test_review_tests_is_recorded_whatever_the_row_status(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    row = run(cat)
    assert row.status == "success"
    assert review_tests(cat, "k", APPROVE, project="p")
    assert cat.get("k").reviewed_by is None, "not parked, so untouched"
    assert decision_on(cat, row, "p") == APPROVE


def test_tests_approval_is_per_project(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    review_tests(cat, "k", APPROVE, project="etl")
    assert decision_on(cat, row, "etl") == APPROVE
    assert decision_on(cat, row, "ml") is None
    assert [a.project for a in cat.approvals_for(row.code_digest)] == ["etl"]
    assert cat.approvals_for(row.code_digest, "ml") == []


def test_reject_tests_fails_a_parked_row(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    assert review_tests(cat, "k", REJECT, reviewer="bob", reason="no nulls")
    failed = cat.get("k")
    assert failed.status == "failed" and failed.error == "rejected by reviewer bob: no nulls"
    assert failed.catalyst_sql, "the candidate is kept"
    assert payload_digest(row) not in failed.rejected_digests, (
        "tests insufficient: the payload is not condemned"
    )
    [a] = cat.approvals_for(row.code_digest)
    assert (a.scope, a.decision, a.reason) == (SCOPE_TESTS, REJECT, "no nulls")
    assert decision_on(cat, row) == REJECT


def test_code_scope_approve_stamps_the_row_and_records_why(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    assert cat.approve("k", "alice", expected_digest=payload_digest(row), project="etl", reason="reads fine")
    assert (cat.get("k").reviewed_by, cat.get("k").status) == ("alice", "success")
    assert cat.get("k").reviewed_at
    [a] = cat.approvals_for(row.code_digest)
    assert (a.scope, a.decision, a.project, a.reason) == (SCOPE_CODE, APPROVE, "etl", "reads fine")
    assert a.payload_digest == payload_digest(row) and a.test_digest == row.test_digest
    assert decision_on(cat, row, "etl") is None


def test_code_scope_reject_records_and_failed_review_records_nothing(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    assert not cat.reject("k", "bob", "x", expected_digest="0" * 64)
    assert cat.approvals_for(row.code_digest) == []
    assert cat.reject("k", "bob", "wrong", expected_digest=payload_digest(row), project="etl")
    [a] = cat.approvals_for(row.code_digest)
    assert (a.scope, a.decision, a.reason, a.project) == (SCOPE_CODE, REJECT, "wrong", "etl")
    assert payload_digest(row) in cat.get("k").rejected_digests
    assert not cat.reject("k", "bob", expected_digest=payload_digest(row)), "already failed: no second record"
    assert len(cat.approvals_for(row.code_digest)) == 1


# -- the serving gate --------------------------------------------------------


def test_gate_by_decision_in_the_current_project(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    assert gate(row, None, cat) == PARK
    cat.record_approval(_tests_approval(row, APPROVE, project="other"))
    assert gate(row, None, cat) == PARK, "another project's approval is not ours"
    cat.record_approval(_tests_approval(row, APPROVE, project="default"))
    assert gate(row, None, cat) == SERVE
    cat.record_approval(_tests_approval(row, REJECT, "bob", project="default"))
    assert gate(row, None, cat) == PARK, "a later reject revokes"
    conf.set_value(conf.PROJECT, "other")
    assert gate(row, None, cat) == SERVE, "per project"
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    assert gate(row, None, cat) == SERVE


def test_gate_applies_a_code_scope_decision_to_its_payload_only(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    code = Approval(
        "default", row.code_digest, SCOPE_CODE, APPROVE, "alice", payload_digest=payload_digest(row)
    )
    cat.record_approval(code)
    assert gate(row, None, cat) == SERVE
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1"), "fake", test_digest=row.test_digest)
    other = cat.get("k")
    assert payload_digest(other) != payload_digest(row)
    other.test_spec = row.test_spec
    assert gate(other, None, cat) == PARK, "a different rewrite needs its own decision or approved tests"


def test_gate_keeps_the_reviewed_at_rule_for_rows_without_tests(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1"), "fake")
    legacy = cat.get("k")
    assert gate(legacy, None, cat) == PARK and cat.lookup("k")[0] == WAIT
    legacy.reviewed_at = "2026-12-01T00:00:00"
    assert gate(legacy, None, cat) == SERVE


def test_gate_is_stale_when_the_annotations_changed(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    cat.set_annotations("default", row.code_digest, {"notes": "only notes"}, "alice")
    assert gate(cat.get("k"), None, cat) == PARK, "notes are not part of the tests"
    cat.mark_success(
        "k",
        TranspileResult(kind="catalyst", sql="1"),
        "fake",
        test_digest=row.test_digest,
        test_spec=row.test_spec,
    )
    cat.set_annotations("default", row.code_digest, DATE, "alice")
    assert gate(cat.get("k"), None, cat) == STALE


def test_lookup_does_not_serve_another_projects_approval(tmp_path):
    conf.set_value(conf.PROJECT, "etl")
    cat = parked(tmp_path / "c.sqlite")
    assert review_tests(cat, "k", APPROVE, project="etl")
    assert cat.lookup("k")[0] == HIT
    conf.set_value(conf.PROJECT, "ml")
    kind, row = cat.lookup("k")
    assert kind == WAIT and row.status == AWAITING_APPROVAL
    assert review_tests(cat, "k", APPROVE, project="ml")
    assert cat.lookup("k")[0] == HIT


def test_a_row_another_project_parked_is_served_again_on_its_existing_approval(tmp_path):
    conf.set_value(conf.PROJECT, "etl")
    cat = parked(tmp_path / "c.sqlite")
    assert review_tests(cat, "k", APPROVE, project="etl")
    conf.set_value(conf.PROJECT, "ml")
    assert cat.lookup("k")[1].status == AWAITING_APPROVAL, "ml has not approved: parked"
    conf.set_value(conf.PROJECT, "etl")
    kind, row = cat.lookup("k")
    assert kind == HIT and row.status == "success", "etl's approval still covers these tests"
    assert [a.project for a in cat.approvals_for(row.code_digest)] == ["etl"], "no new decision needed"


def test_a_reject_revokes_a_row_served_under_tests(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    assert review_tests(cat, "k", APPROVE)
    assert cat.lookup("k")[0] == HIT
    assert review_tests(cat, "k", REJECT, reviewer="bob"), "recorded though the row is not parked"
    assert cat.get("k").status == "success"
    kind, row = cat.lookup("k")
    assert kind == WAIT and row.status == AWAITING_APPROVAL
    assert review_tests(cat, "k", APPROVE, reviewer="carol")
    assert cat.lookup("k")[0] == HIT


def test_lookup_requeues_a_served_row_whose_annotations_changed(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    assert review_tests(cat, "k", APPROVE)
    code = cat.get("k").code_digest
    cat.set_annotations("default", code, DATE, "alice")
    assert cat.get("k").status == "success", "set_annotations only restarts rows in review"
    kind, row = cat.lookup("k")
    assert kind == WAIT and row.status == "pending"


def test_review_tests_refuses_tests_that_are_stale_under_the_annotations(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    assert review_tests(cat, "k", APPROVE)
    row = cat.get("k")
    cat.set_annotations("default", row.code_digest, DATE, "alice")
    assert not review_tests(cat, "k", REJECT, expected_test_digest=row.test_digest)
    assert len(cat.approvals_for(row.code_digest)) == 1


def test_lookup_requeues_a_row_parked_under_another_projects_tests(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.set_annotations("ml", row.code_digest, DATE, "alice")
    assert run(cat).status == AWAITING_APPROVAL, "parked under default's tests"
    conf.set_value(conf.PROJECT, "etl")
    assert cat.lookup("k")[0] == WAIT and cat.get("k").status == AWAITING_APPROVAL, "etl has the same tests"
    conf.set_value(conf.PROJECT, "ml")
    kind, again = cat.lookup("k")
    assert (kind, again.status) == (WAIT, "pending"), "ml's tests differ: verified again under them"


# -- annotations -------------------------------------------------------------


def test_annotations_latest_wins_and_history_is_kept(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    assert cat.annotations_for("etl", "cd") is None
    first = cat.set_annotations("etl", "cd", {"notes": "one"}, "alice")
    cat.set_annotations("etl", "cd", {"notes": "two"}, "bob")
    cat.set_annotations("ml", "cd", {"notes": "other project"}, "carol")
    assert first.created_at and first.id and (first.project, first.author) == ("etl", "alice")
    assert cat.annotations_for("etl", "cd").annotations == {"notes": "two"}
    assert [r.author for r in cat.annotation_history("etl", "cd")] == ["bob", "alice"]
    assert cat.annotations_for("ml", "cd").author == "carol"
    assert cat.annotations_for("etl", "cd").id != first.id


def test_annotations_requeue_parked_rows_and_clear_their_tests(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    pending(cat, "other", func=plus_one, types=("bigint",), ret="bigint")
    assert run(cat, "other").status == AWAITING_APPROVAL
    row = cat.get("k")
    assert row.attempt_count == 1 and row.test_digest
    cat.set_annotations("p", row.code_digest, DATE, "alice")
    again = cat.get("k")
    assert (again.status, again.attempt_count) == ("pending", 0)
    assert (again.test_digest, again.test_spec) == (None, {}), "a stale spec cannot be approved"
    assert cat.get("other").status == AWAITING_APPROVAL, "a different UDF is not requeued"
    assert cat.oldest_pending().udf_key == "k"


def test_annotations_that_leave_the_tests_alone_keep_parked_rows(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    cat.set_annotations("default", row.code_digest, {"notes": "for the next reviewer"}, "alice")
    assert (cat.get("k").status, cat.get("k").test_digest) == (AWAITING_APPROVAL, row.test_digest), "notes"
    cat.set_annotations("default", row.code_digest, DATE, "alice")
    reparked = run(cat)
    assert reparked.status == AWAITING_APPROVAL and reparked.test_digest != row.test_digest
    older = review.AnnotationRecord("default", row.code_digest, {}, "carol", "2001-01-01T00:00:00")
    cat.merge_remote([], [older])
    assert cat.annotation_history("default", row.code_digest)[-1].author == "carol", "history keeps it"
    after = cat.get("k")
    assert (after.status, after.test_digest) == (AWAITING_APPROVAL, reparked.test_digest), "not the newest"


def test_set_annotations_refuses_a_stale_expected_id(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    with pytest.raises(review.AnnotationConflict):
        cat.set_annotations("etl", "cd", {"notes": "x"}, "alice", expected_id="7")
    first = cat.set_annotations("etl", "cd", {"notes": "one"}, "alice", expected_id="")
    cat.set_annotations("etl", "cd", {"notes": "two"}, "bob", expected_id=str(first.id))
    with pytest.raises(review.AnnotationConflict):
        cat.set_annotations("etl", "cd", {"notes": "three"}, "carol", expected_id=str(first.id))
    assert [r.author for r in cat.annotation_history("etl", "cd")] == ["bob", "alice"]


@pytest.mark.parametrize(
    "spec",
    [
        {"format": []},
        {"format": {"date": 1}},
        {"format": "number", "kind": ["int"]},
        {"format": "json", "fields": {"a": {"type": []}}},
        {"format": "json", "fields": {"a": {"presence": {}}}},
        {"format": "json", "fields": {"a": {"type": "array", "items": []}}},
    ],
)
def test_malformed_annotation_values_are_annotation_errors(spec):
    with pytest.raises(review.AnnotationError):
        review.validate_annotations({"params": {"p0": spec}}, ["p0"], ["string"])


def test_annotations_also_restart_a_row_still_being_checked(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.claim("k", "fake")
    cat.mark_success("k", TranspileResult(kind="catalyst", sql="1"), "fake", visible=False, test_digest="t")
    cat.set_annotations("default", row.code_digest, DATE, "alice")
    assert (cat.get("k").status, cat.get("k").test_digest) == ("pending", None)


def test_annotations_leave_served_and_unrelated_rows_alone(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat, "served")
    served = run(cat, "served")
    cat2 = parked(tmp_path / "d.sqlite")
    cat.set_annotations("p", served.code_digest, {}, "alice")
    assert cat.get("served").status == "success"
    cat2.set_annotations("p", "unrelated-digest", {}, "alice")
    assert cat2.get("k").status == AWAITING_APPROVAL


def test_requeue_only_takes_a_row_a_worker_holds(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    cat.claim("k", "fake")
    cat.requeue("k")
    assert cat.get("k").status == "pending"
    cat.mark_failed("k", "x")
    cat.requeue("k")
    assert cat.get("k").status == "failed"


def test_requeue_with_a_reclaimed_token_leaves_the_new_claim_alone(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    first = cat.claim("k", "fake")
    cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")  # reclaimed
    second = cat.claim("k", "fake")
    cat.requeue("k", claim_token=first)
    assert (cat.get("k").status, cat.get("k").claim_token) == ("running", second)
    cat.requeue("k", claim_token=second)
    assert (cat.get("k").status, cat.get("k").claim_token) == ("pending", None)


def test_merge_remote_adds_once_marks_written_back_and_requeues(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    approval = _tests_approval(row, REJECT, "bob", created_at="2026-12-01T10:00:00.000001")
    record = review.AnnotationRecord("default", row.code_digest, DATE, "carol", "2026-12-01T10:00:00.000002")
    cat.merge_remote([approval], [record])
    cat.merge_remote([approval], [record])
    assert [a.reviewer for a in cat.approvals_for(row.code_digest)] == ["bob"]
    assert [r.author for r in cat.annotation_history("default", row.code_digest)] == ["carol"]
    assert cat.staged_approvals() == [] and cat.staged_annotations() == []
    assert cat.get("k").status == "pending", "an annotation published elsewhere restarts parked rows too"


@pytest.mark.parametrize("stamp", [None, "", "2999-01-01T00:00:00"])
def test_merge_remote_skips_records_without_a_past_time(tmp_path, stamp):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    approval = _tests_approval(row, APPROVE, "bob", created_at=stamp)
    record = review.AnnotationRecord("default", row.code_digest, DATE, "carol", stamp)
    for _ in range(2):
        cat.merge_remote([approval], [record])
    assert cat.approvals_for(row.code_digest) == []
    assert cat.annotation_history("default", row.code_digest) == []
    assert cat.get("k").status == AWAITING_APPROVAL


# -- seeds -------------------------------------------------------------------


def test_seeds_round_trip_without_the_binary(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    assert cat.seed_for("etl", "cd") is None
    java = TranspileResult(
        kind="java_udf", java_source="class A {}", class_name="A", entry="e", binary=b"\x00", model="m"
    )
    cat.put_seed("etl", "cd", java)
    got = cat.seed_for("etl", "cd")
    assert (got.kind, got.java_source, got.class_name, got.entry) == ("java_udf", "class A {}", "A", "e")
    assert got.binary is None and got.model is None
    assert cat.seed_for("ml", "cd") is None, "seeds are per project"
    cat.put_seed("etl", "cd", TranspileResult(kind="catalyst", sql="1"))
    assert cat.seed_for("etl", "cd").sql == "1", "a changed payload replaces the seed"
    cat.put_seed("etl", "rs", TranspileResult(kind="rust", rust_source="pub fn udf() {}"))
    assert cat.seed_for("etl", "rs").rust_source == "pub fn udf() {}"


def test_a_failed_seed_stays_failed_until_its_payload_changes(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    seed = TranspileResult(kind="catalyst", sql="1")
    cat.put_seed("etl", "cd", seed)
    cat.fail_seed("etl", "cd")
    assert cat.seed_for("etl", "cd") is None
    cat.put_seed("etl", "cd", seed)
    assert cat.seed_for("etl", "cd") is None, "the same file again does not revive it"
    cat.put_seed("etl", "cd", TranspileResult(kind="catalyst", sql="2"))
    assert cat.seed_for("etl", "cd").sql == "2"


def test_failing_the_seed_that_was_tried_leaves_a_replacement_alone(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    cat.put_seed("etl", "cd", TranspileResult(kind="catalyst", sql="1"))
    tried = cat.seed_for("etl", "cd")
    cat.put_seed("etl", "cd", TranspileResult(kind="catalyst", sql="2"))  # imported meanwhile
    cat.fail_seed("etl", "cd", tried)
    assert cat.seed_for("etl", "cd").sql == "2", "not tried yet"
    cat.fail_seed("etl", "cd", cat.seed_for("etl", "cd"))
    assert cat.seed_for("etl", "cd") is None


# -- listing -----------------------------------------------------------------


def test_list_rows_and_status_counts(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    assert cat.list_rows() == [] and cat.status_counts() == {}
    for key in ("a", "b", "c"):
        pending(cat, key)
    cat.mark_failed("b", "nope")
    assert cat.status_counts() == {"pending": 2, "failed": 1}
    assert [r.udf_key for r in cat.list_rows("failed")] == ["b"]
    assert sorted(r.udf_key for r in cat.list_rows()) == ["a", "b", "c"]
    assert len(cat.list_rows(limit=2)) == 2
    assert cat.list_rows("success") == []


# -- write-back staging ------------------------------------------------------


def test_staged_review_records_until_marked(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    review_tests(cat, "k", APPROVE, project="p")
    cat.set_annotations("p", row.code_digest, {"notes": "n"}, "alice")
    [approval] = cat.staged_approvals()
    [record] = cat.staged_annotations()
    assert approval.reviewer == "alice" and record.annotations == {"notes": "n"} and record.id
    cat.mark_review_written_back(approvals=[approval], annotations=[record])
    assert cat.staged_approvals() == [] and cat.staged_annotations() == []
    assert len(cat.approvals_for(row.code_digest)) == 1, "marking never deletes"


# -- delta: listing and the stubs --------------------------------------------


def test_delta_lists_counts_and_has_no_review_records():
    from ai_udf_transpile.catalog.delta import DeltaCatalog

    queries: list[str] = []

    class Result:
        def __init__(self, rows):
            self.rows = rows

        def collect(self):
            return self.rows

    class Spark:
        def sql(self, q):
            queries.append(q)
            if "GROUP BY" in q:
                return Result([("success", 3), ("failed", 1)])
            return Result([{"udf_key": "k", "status": "success", "test_digest": "t", "code_digest": "c"}])

    cat = DeltaCatalog.__new__(DeltaCatalog)
    cat.table, cat.spark = "t", Spark()
    assert cat.status_counts() == {"success": 3, "failed": 1}
    [row] = cat.list_rows("failed", limit=7)
    assert (row.udf_key, row.test_digest, row.test_spec) == ("k", "t", {})
    assert row.code_digest != "c", "the stored digest is not trusted: it is recomputed from the row"
    assert "WHERE status = 'failed'" in queries[-1] and "LIMIT 7" in queries[-1]
    cat.list_rows()
    assert "WHERE" not in queries[-1]

    cat.mark_success(
        "k", TranspileResult(kind="catalyst", sql="1"), "fake", test_digest="x", test_spec={"a": 1}
    )
    assert "test_digest" not in queries[-1], "Delta has no test columns"
    cat.promote_success("k")
    assert "reviewed_by" not in queries[-1]
    assert (cat.annotations_for("p", "c"), cat.seed_for("p", "c"), cat.approvals_for("c")) == (None, None, [])


def test_delta_fills_the_code_digest_it_does_not_store():
    from ai_udf_transpile.catalog.delta import _row_from_spark

    row = _row_from_spark({"udf_key": "k", "source_text": "def f(x): return x", "param_names": '["x"]'})
    assert row.code_digest == review.row_code_digest(row) and row.test_digest is None


def test_a_shared_row_cannot_carry_another_udfs_code_digest():
    from ai_udf_transpile.catalog.delta import _row_from_spark
    from ai_udf_transpile.review import row_code_digest

    row = _row_from_spark(
        {"udf_key": "k", "source_text": "def f(x): return x", "param_names": '["x"]', "code_digest": "forged"}
    )
    assert row.code_digest != "forged" and row.code_digest == row_code_digest(row)


def test_annotating_a_provisional_row_drops_the_old_attempts_claim(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    cat._conn.execute("UPDATE cache SET status = 'provisional', claim_token = 'old' WHERE udf_key = 'k'")
    cat.set_annotations("default", cat.get("k").code_digest, {"params": {}}, "carol")
    row = cat.get("k")
    assert row.status == "pending" and row.claim_token is None


def test_restoring_a_row_keeps_its_approved_tests(tmp_path):
    from ai_udf_transpile import _restore_success

    cat = parked(tmp_path / "c.sqlite")
    assert review_tests(cat, "k", APPROVE)
    before = cat.get("k")
    _restore_success(cat, before)
    after = cat.get("k")
    assert (after.test_digest, after.test_spec) == (before.test_digest, before.test_spec)
    assert after.test_digest and gate(after, None, cat) == SERVE
