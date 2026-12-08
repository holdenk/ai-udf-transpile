# SPDX-License-Identifier: Apache-2.0
"""Write-back of approvals and annotations to their sibling tables (parquet)."""

from __future__ import annotations

import uuid

import pytest
from review_helpers import decision_on, review_tests

pytest.importorskip("pyspark")

from ai_udf_transpile import conf, enable, review
from ai_udf_transpile.backends.fake import FakeBackend, plus_one
from ai_udf_transpile.catalog import AWAITING_APPROVAL, HIT, WAIT
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.catalog.writeback import WritebackCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.review import APPROVE, REJECT, SCOPE_TESTS, Approval
from ai_udf_transpile.worker import process_row

pytestmark = pytest.mark.spark


@pytest.fixture
def table(spark):
    name = f"default.wbr_{uuid.uuid4().hex[:12]}"
    yield name
    for suffix in ("", "_approvals", "_annotations"):
        spark.sql(f"DROP TABLE IF EXISTS {name}{suffix}")


@pytest.fixture(autouse=True)
def _no_smoke(monkeypatch):
    monkeypatch.setattr("ai_udf_transpile.worker.smoke_test_reconstruction", lambda *a, **k: None)


def _enable_wb(spark, sqlite_path, table, threshold="1"):
    conf.set_value(conf.WRITEBACK_TABLE, table, spark)
    conf.set_value(conf.WRITEBACK_FORMAT, "parquet", spark)
    conf.set_value(conf.WRITEBACK_THRESHOLD, threshold, spark)
    catalog = enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    assert isinstance(catalog, WritebackCatalog)
    return catalog


def _count(spark, name) -> int:
    return int(spark.sql(f"SELECT COUNT(*) FROM {name}").collect()[0][0])


def _verified(spark, catalog, key="k"):
    """A row run through the worker (parks under requireApproval=all)."""
    catalog.insert_pending(
        udf_key=key,
        source_text=canonical_source_from_func(plus_one),
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    assert catalog.claim(key, "fake")
    process_row(catalog, catalog.get(key), FakeBackend(), spark=spark, verify_fn=lambda **k: (True, None))
    return catalog.get(key)


def _tests_approval(row, decision, project="default", created_at=None):
    return Approval(
        project=project,
        code_digest=row.code_digest,
        scope=SCOPE_TESTS,
        decision=decision,
        reviewer="alice",
        test_digest=row.test_digest,
        created_at=created_at,
    )


def test_review_records_are_appended_immediately(spark, sqlite_path, table):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    catalog = _enable_wb(spark, sqlite_path, table, threshold="100")
    row = _verified(spark, catalog)
    assert row.status == AWAITING_APPROVAL
    assert _count(spark, f"{table}_approvals") == 0

    assert review_tests(catalog, "k", APPROVE, project="etl", reason="ok")
    catalog.set_annotations("etl", row.code_digest, {"notes": "n"}, "alice")
    [rec] = spark.sql(f"SELECT * FROM {table}_approvals").collect()
    assert (rec.project, rec.scope, rec.decision, rec.reviewer, rec.reason) == (
        "etl",
        SCOPE_TESTS,
        APPROVE,
        "alice",
        "ok",
    )
    assert rec.test_digest == row.test_digest and rec.code_digest == row.code_digest
    assert _count(spark, f"{table}_annotations") == 1
    assert catalog._staging.staged_approvals() == [] and catalog._staging.staged_annotations() == []
    catalog.flush()
    assert _count(spark, f"{table}_approvals") == 1, "marked written back: never appended twice"


def test_code_digest_and_test_digest_reach_the_shared_row(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    assert review_tests(writer, "k", APPROVE)
    [remote] = spark.sql(f"SELECT code_digest, test_digest, test_spec_json FROM {table}").collect()
    assert (remote.code_digest, remote.test_digest) == (row.code_digest, row.test_digest)

    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    kind, got = reader.lookup("k", spark=spark)
    assert kind == HIT
    assert (got.code_digest, got.test_digest, got.test_spec) == (
        row.code_digest,
        row.test_digest,
        row.test_spec,
    )
    local = reader._staging.get("k")
    assert (local.code_digest, local.test_digest, local.test_spec) == (
        row.code_digest,
        row.test_digest,
        row.test_spec,
    )


def test_a_fresh_process_sees_published_approvals_and_annotations(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    assert review_tests(writer, "k", APPROVE, project="etl")
    writer.set_annotations("etl", row.code_digest, {"notes": "from the writer"}, "alice")

    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    assert len(reader._staging.approvals_for(row.code_digest)) == 1, "pulled when the reader started"
    assert reader._staging.staged_approvals() == [], "and not echoed back"
    assert decision_on(reader, row, "etl") == APPROVE
    assert decision_on(reader, row, "ml") is None
    assert reader.annotations_for("etl", row.code_digest).annotations == {"notes": "from the writer"}
    assert len(writer.approvals_for(row.code_digest)) == 1, "local and shared copies are one approval"
    assert len(reader.approvals_for(row.code_digest, "etl")) == 1


def test_latest_annotation_wins_across_local_and_shared(spark, sqlite_path, table, tmp_path):
    writer = _enable_wb(spark, sqlite_path, table)
    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    writer.set_annotations("p", "cd", {"notes": "old"}, "alice")
    assert reader.annotations_for("p", "cd").annotations == {"notes": "old"}
    # Stamp the local record later than the published one.
    reader._staging.set_annotations("p", "cd", {"notes": "newer"}, "bob")
    reader._staging._conn.execute("UPDATE annotations SET created_at = '2999-01-01T00:00:00'")
    assert reader.annotations_for("p", "cd").annotations == {"notes": "newer"}


def test_a_later_shared_reject_beats_an_earlier_local_approve(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    writer.record_approval(_tests_approval(row, REJECT, created_at="2026-12-02T00:00:00"))

    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    reader._staging.record_approval(_tests_approval(row, APPROVE, created_at="2026-12-01T00:00:00"))
    assert decision_on(reader, row) == REJECT
    reader._staging.record_approval(_tests_approval(row, APPROVE, created_at="2026-12-03T00:00:00"))
    assert decision_on(reader, row) == APPROVE
    assert [a.decision for a in reader.approvals_for(row.code_digest)] == [APPROVE, REJECT, APPROVE]


def test_records_made_without_spark_are_published_by_the_next_session(spark, sqlite_path, table):
    local = SqliteCatalog(sqlite_path)  # what the approve CLI opens
    local.record_approval(
        Approval(
            "default", "cd", SCOPE_TESTS, APPROVE, "alice", test_digest="td", created_at="2026-12-01T00:00:00"
        )
    )
    local.set_annotations("default", "cd", {"notes": "n"}, "alice")
    local.close()

    catalog = _enable_wb(spark, sqlite_path, table, threshold="100")
    assert _count(spark, f"{table}_approvals") == 1 and _count(spark, f"{table}_annotations") == 1
    assert catalog._staging.staged_approvals() == []


def test_publish_failure_is_fail_open_and_retried(spark, sqlite_path, table, monkeypatch):
    catalog = _enable_wb(spark, sqlite_path, table)

    def boom(*a, **k):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(catalog, "_append", boom)
    catalog.set_annotations("p", "cd", {"notes": "n"}, "alice")  # must not raise
    assert catalog.annotations_for("p", "cd").annotations == {"notes": "n"}
    assert len(catalog._staging.staged_annotations()) == 1
    monkeypatch.undo()
    catalog.flush()
    assert _count(spark, f"{table}_annotations") == 1


def test_an_unreadable_decisions_table_falls_back_to_local(spark, sqlite_path, table):
    catalog = _enable_wb(spark, sqlite_path, table)
    catalog.record_approval(Approval("default", "cd", SCOPE_TESTS, APPROVE, "alice", test_digest="td"))
    spark.sql(f"DROP TABLE {table}_approvals")
    assert [a.reviewer for a in catalog.approvals_for("cd")] == ["alice"]


def test_an_unreadable_annotations_table_raises_rather_than_reading_as_none(spark, sqlite_path, table):
    catalog = _enable_wb(spark, sqlite_path, table)
    spark.sql(f"DROP TABLE {table}_annotations")
    with pytest.raises(Exception):
        catalog.annotations_for("default", "cd")


def test_without_review_tables_annotations_are_local_only(spark, sqlite_path, table):
    catalog = _enable_wb(spark, sqlite_path, table)
    catalog._reviews_available = False
    catalog._staging.set_annotations("default", "cd", {"notes": "n"}, "alice")
    assert catalog.annotations_for("default", "cd").annotations == {"notes": "n"}


def test_shared_row_is_served_under_tests_approved_in_this_project(spark, sqlite_path, table, tmp_path):
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)  # no requireApproval: published unreviewed
    assert row.status == "success" and row.reviewed_at is None

    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    kind, _ = reader.lookup("k", spark=spark)
    assert kind == WAIT, "unreviewed and no approved tests"
    reader.record_approval(_tests_approval(row, APPROVE))
    assert review.current_project(spark) == "default"
    assert reader.lookup("k", spark=spark)[0] == HIT


def test_another_projects_approval_does_not_serve_through_the_backfill(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    conf.set_value(conf.PROJECT, "etl")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    assert review_tests(writer, "k", APPROVE, project="etl")
    assert spark.sql(f"SELECT reviewed_by FROM {table}").collect()[0][0] is None, (
        "tests scope leaves no stamp"
    )

    conf.set_value(conf.PROJECT, "ml")
    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    kind, got = reader.lookup("k", spark=spark)
    assert kind == WAIT and got.status == AWAITING_APPROVAL
    assert reader.lookup("k", spark=spark)[0] == WAIT, "the parked copy is not a decision"
    assert reader._staging.get("k").reviewed_at is None
    assert review_tests(reader, "k", APPROVE, project="ml")
    assert reader.lookup("k", spark=spark)[0] == HIT
    assert decision_on(reader, row, "etl") == APPROVE


def test_a_remote_reject_stops_a_served_row_in_the_next_process(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    assert review_tests(writer, "k", APPROVE)
    path = str(tmp_path / "reader.sqlite")
    reader = _enable_wb(spark, path, table)
    assert reader.lookup("k", spark=spark)[0] == HIT

    assert review_tests(writer, "k", REJECT, reviewer="bob")
    kind, parked = _enable_wb(spark, path, table).lookup("k", spark=spark)
    assert kind == WAIT and parked.status == AWAITING_APPROVAL, "pulled when the next process started"
    assert decision_on(reader._staging, row) == REJECT


def test_flush_pulls_decisions_published_since_start(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    assert review_tests(writer, "k", APPROVE)
    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    assert reader.lookup("k", spark=spark)[0] == HIT

    assert review_tests(writer, "k", REJECT, reviewer="bob")
    assert decision_on(reader._staging, row) == APPROVE
    reader.flush()
    assert decision_on(reader._staging, row) == REJECT
    assert reader._staging.lookup("k", spark=spark)[0] == WAIT


def test_a_reject_published_by_someone_else_is_seen_by_a_merged_read(spark, sqlite_path, table, tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    writer = _enable_wb(spark, sqlite_path, table)
    row = _verified(spark, writer)
    assert review_tests(writer, "k", APPROVE)
    reader = _enable_wb(spark, str(tmp_path / "reader.sqlite"), table)
    assert review_tests(writer, "k", REJECT, reviewer="bob")
    assert decision_on(reader._staging, row) == APPROVE
    assert decision_on(reader, row) == REJECT, "approvals_for pulls"
    assert decision_on(reader._staging, row) == REJECT
