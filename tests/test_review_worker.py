# SPDX-License-Identifier: Apache-2.0
"""The worker under approved tests, annotations and seeds."""

from __future__ import annotations

from conftest import _ConfOnlySession
from review_helpers import ScriptedBackend, parked, pending, review_tests, run

from ai_udf_transpile import conf, review
from ai_udf_transpile.catalog import AWAITING_APPROVAL, HIT, WAIT, payload_digest
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.targets import TranspileResult
from ai_udf_transpile.worker import process_row

DATE = {"params": {"p0": {"format": "date"}}}


def _repend(cat, key="k"):
    cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = ?", (key,))


def _approve_tests(cat, project="default", key="k"):
    row = cat.get(key)
    assert review_tests(cat, key, review.APPROVE, project=project)
    return row


def test_approved_tests_serve_a_new_rewrite_without_review(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    first = _approve_tests(cat)
    _repend(cat)
    again = run(cat, backend=ScriptedBackend("'hi ' || _udf_param_0"))
    assert again.status == "success"
    assert again.catalyst_sql == "'hi ' || _udf_param_0" != first.catalyst_sql
    assert (again.reviewed_by, again.reviewed_at, again.origin) == (None, None, "scripted")
    assert again.test_digest == first.test_digest
    assert cat.lookup("k")[0] == HIT
    assert len(cat.approvals_for(first.code_digest)) == 1, "serving under approval adds no record"


def test_another_projects_approval_is_only_a_signal(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    _approve_tests(cat, project="etl")
    _repend(cat)
    assert run(cat).status == AWAITING_APPROVAL
    conf.set_value(conf.PROJECT, "etl")
    _repend(cat)
    assert run(cat).status == "success"


def test_unapproved_tests_still_park(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = cat.get("k")
    cat.record_approval(
        review.Approval(
            "default", row.code_digest, review.SCOPE_TESTS, review.REJECT, "bob", test_digest=row.test_digest
        )
    )
    _repend(cat)
    assert run(cat).status == AWAITING_APPROVAL


def test_annotations_change_the_tests_and_reach_the_backend_and_verifier(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    before = _approve_tests(cat)
    ann = review.validate_annotations(DATE, ["p0"], ["string"])
    _repend(cat)
    cat.set_annotations("default", before.code_digest, ann, "alice")

    seen = {}

    def verify(**kwargs):
        seen.update(kwargs)
        return True, None

    backend = ScriptedBackend()
    row = run(cat, backend=backend, verify_fn=verify)
    assert backend.jobs[0].annotations == ann and seen["annotations"] == ann
    assert seen["param_names"] == ["p0"], "params annotations are matched by name"
    assert row.test_digest != before.test_digest
    assert row.test_spec["annotations"] == ann
    assert row.status == AWAITING_APPROVAL, "the old approval does not cover the new tests"


def test_notes_do_not_change_the_tests(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    before = _approve_tests(cat)
    _repend(cat)
    cat.set_annotations("default", before.code_digest, {"notes": "for the next reviewer"}, "alice")
    assert run(cat).status == "success", "notes are not part of the spec, so the approval still holds"


def test_a_seed_is_used_instead_of_the_backend(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.put_seed("default", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    backend = ScriptedBackend()
    done = run(cat, backend=backend)
    assert backend.jobs == []
    assert (done.status, done.origin, done.catalyst_sql) == ("success", "manifest", "seeded")


def test_a_failed_seed_goes_to_the_backend_at_once_and_is_not_retried(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.put_seed("default", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    backend = ScriptedBackend("fresh")
    done = run(cat, backend=backend, verify_fn=lambda **k: (k["result"].sql != "seeded", "mismatch"))
    assert (done.status, done.catalyst_sql, done.origin) == ("success", "fresh", "scripted")
    assert len(backend.jobs) == 1 and cat.seed_for("default", row.code_digest) is None

    _repend(cat)
    cat.put_seed("default", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    again = run(cat, backend=backend)
    assert again.origin == "scripted" and len(backend.jobs) == 2, "the same file does not bring it back"


def test_a_seed_that_fails_everywhere_fails_the_row_once(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.put_seed("default", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    backend = ScriptedBackend("fresh")
    failed = run(cat, backend=backend, verify_fn=lambda **k: (False, "mismatch"))
    assert (failed.status, failed.catalyst_sql, failed.origin) == ("failed", "fresh", "scripted")
    assert len(backend.jobs) == 1


def test_a_seed_is_per_project(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.put_seed("etl", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    backend = ScriptedBackend()
    assert run(cat, backend=backend).origin == "scripted" and len(backend.jobs) == 1


def test_a_seed_is_not_exempt_from_approval(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.put_seed("default", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    parked_row = run(cat)
    assert (parked_row.status, parked_row.origin) == (AWAITING_APPROVAL, "manifest")
    assert cat.lookup("k")[0] == WAIT
    _approve_tests(cat)
    _repend(cat)
    assert run(cat).status == "success"


def test_a_seed_that_does_not_compile_goes_to_the_backend(tmp_path, monkeypatch):
    import ai_udf_transpile.worker as worker_mod

    def no_javac(spark, source, class_name=None):
        raise RuntimeError("cannot find symbol")

    monkeypatch.setattr("ai_udf_transpile.javac.compile_java", no_javac)
    monkeypatch.setattr(worker_mod, "smoke_test_reconstruction", lambda *a, **k: None)
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    java = TranspileResult(kind="java_udf", java_source="class A {}", class_name="A", entry="e")
    cat.put_seed("default", row.code_digest, java)
    backend = ScriptedBackend("fresh")
    token = cat.claim("k", "fake")
    process_row(
        cat,
        cat.get("k"),
        backend,
        spark=_ConfOnlySession(),
        verify_fn=lambda **k: (True, None),
        claim_token=token,
    )
    done = cat.get("k")
    assert (done.status, done.catalyst_sql, done.origin) == ("success", "fresh", "scripted")
    assert len(backend.jobs) == 1 and cat.seed_for("default", row.code_digest) is None


def test_a_reclaimed_attempt_does_not_requeue_the_new_claim(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    row = _approve_tests(cat)
    _repend(cat)
    first = cat.claim("k", "fake")
    taken = {}

    def verify(**kwargs):
        # This attempt's claim went stale, another worker took the row, and
        # the tests changed before this attempt finished verifying.
        _repend(cat)
        taken["token"] = cat.claim("k", "other")
        ann = review.validate_annotations(DATE, ["p0"], ["string"])
        cat.set_annotations("default", row.code_digest, ann, "alice")
        return True, None

    process_row(cat, cat.get("k"), ScriptedBackend(), spark=None, verify_fn=verify, claim_token=first)
    after = cat.get("k")
    assert (after.status, after.claim_token) == ("running", taken["token"]), "the new attempt keeps the row"


def test_a_result_whose_tests_changed_before_the_approval_check_is_requeued(tmp_path):
    ann = review.validate_annotations(DATE, ["p0"], ["string"])

    class Racing(SqliteCatalog):
        raced = False

        def mark_success(self, key, *args, **kwargs):
            if not self.raced:
                self.raced = True
                # Recorded after the worker's last look at the annotations, while the row still runs.
                self.set_annotations("default", self.get(key).code_digest, ann, "alice")
            return super().mark_success(key, *args, **kwargs)

    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = Racing(tmp_path / "c.sqlite")
    pending(cat)
    assert run(cat).status == "pending", "verified against the old tests: not parked, verified again"
    again = run(cat)
    assert again.status == AWAITING_APPROVAL and again.test_spec["annotations"] == ann


def test_a_failing_annotation_read_fails_the_row_instead_of_verifying_without_it(tmp_path):
    class Flaky(SqliteCatalog):
        def annotations_for(self, *a):
            raise RuntimeError("remote down")

    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = Flaky(tmp_path / "c.sqlite")
    pending(cat)
    backend = ScriptedBackend()
    row = run(cat, backend=backend)
    assert row.status == "failed" and "remote down" in row.error
    assert backend.jobs == []


def test_annotations_edited_while_verifying_send_the_row_back_to_pending(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "none")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    ann = review.validate_annotations(DATE, ["p0"], ["string"])

    def verify(**kwargs):
        cat.set_annotations("default", row.code_digest, ann, "alice")
        return True, None

    done = run(cat, verify_fn=verify)
    assert (done.status, done.test_digest) == ("pending", None)
    assert cat.lookup("k")[0] == WAIT
    seen = {}
    again = run(cat, verify_fn=lambda **k: seen.update(k) or (True, None))
    assert again.status == "success" and seen["annotations"] == ann
    assert again.test_digest == review.current_digest(again, {"params": ann["params"]})


def test_a_decision_made_before_the_worker_finished_serves_the_row(tmp_path):
    cat = parked(tmp_path / "c.sqlite")
    _approve_tests(cat)
    _repend(cat)
    assert run(cat).status == "success"


def test_the_worker_takes_its_project_from_the_flag_or_the_environment(tmp_path, monkeypatch):
    from ai_udf_transpile import worker

    path = str(tmp_path / "c.sqlite")
    monkeypatch.delenv("AI_UDF_TRANSPILE_PROJECT", raising=False)
    worker.main(["--sqlite-path", path, "--once", "--no-spark", "--project", "etl"])
    assert conf.get_value(conf.PROJECT) == "etl"
    conf.reset_runtime()
    monkeypatch.setenv("AI_UDF_TRANSPILE_PROJECT", "ml")
    worker.main(["--sqlite-path", path, "--once", "--no-spark"])
    assert conf.get_value(conf.PROJECT) == "ml"


def test_verify_gets_empty_annotations_by_default(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    pending(cat)
    seen = {}
    run(cat, verify_fn=lambda **k: seen.update(k) or (True, None))
    assert seen["annotations"] == {}


def test_a_rejected_seed_is_not_tried_again(tmp_path):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    row = pending(cat)
    cat.put_seed("default", row.code_digest, TranspileResult(kind="catalyst", sql="seeded"))
    seeded = run(cat, backend=ScriptedBackend())
    assert (seeded.status, seeded.catalyst_sql) == (AWAITING_APPROVAL, "seeded")
    assert cat.reject("k", "alice", expected_digest=payload_digest(seeded))
    cat._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")  # the cooldown is over
    backend = ScriptedBackend()
    assert run(cat, backend=backend).catalyst_sql == backend.sql and len(backend.jobs) == 1
