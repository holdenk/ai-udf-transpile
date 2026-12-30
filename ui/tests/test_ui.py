import importlib
import json
from datetime import datetime

import pytest
from django.contrib.auth.models import Group
from django.urls import reverse

from ai_udf_transpile.catalog import WAIT, payload_digest
from ai_udf_transpile.review import APPROVE, REJECT, SCOPE_TESTS, Approval

pytestmark = pytest.mark.django_db

ANNOTATIONS = {"params": {"name": {"format": "enum", "values": ["A", "B"]}}}


def _decide(client, row, decision, **overrides):
    form = {
        "decision": decision,
        "scope": "tests",
        "test_digest": row.test_digest,
        "payload_digest": payload_digest(row),
        "reason": "",
        "project": "default",
        **overrides,
    }
    return client.post(reverse("decide", args=[row.udf_key]), form, follow=True)


def _messages(response):
    return [str(m) for m in response.context["messages"]]


def test_login_required(client, parked):
    for url in ("/", "/row/k/", "/export/", "/api/rows", "/api/rows/k"):
        response = client.get(url)
        assert response.status_code == 302 and response.url.startswith("/login/"), url
    assert client.get("/login/").status_code == 200


def test_reviewers_group_is_created(db):
    assert Group.objects.filter(name="reviewers").exists()


def test_catalog_lists_parked_row_and_counts(reader_client, parked):
    page = reader_client.get("/").content.decode()
    assert "(name: string) -&gt; string" in page and "awaiting_approval (1)" in page
    assert "no rows" in reader_client.get("/", {"status": "failed"}).content.decode()
    assert "<code>k</code>" in reader_client.get("/", {"status": "all"}).content.decode()


def test_reader_sees_no_forms_and_cannot_post(reader_client, parked):
    row = parked.get("k")
    page = reader_client.get("/row/k/").content.decode()
    assert '<form method="post" action="/row/k/' not in page
    assert "(read-only)" in page
    assert _decide(reader_client, row, "approve").status_code == 403
    response = reader_client.post("/row/k/annotate/", {"annotations": "{}"})
    assert response.status_code == 403
    assert parked.get("k").status == "awaiting_approval"
    assert parked.approvals_for(row.code_digest) == []
    assert parked.annotation_history("default", row.code_digest) == []


def test_unauthenticated_posts_go_to_login_and_write_nothing(client, parked):
    row = parked.get("k")
    for url, form in (
        ("/row/k/decide/", {"decision": "approve", "scope": "tests", "test_digest": row.test_digest}),
        ("/row/k/annotate/", {"annotations": json.dumps(ANNOTATIONS)}),
    ):
        response = client.post(url, form)
        assert response.status_code == 302 and response.url.startswith("/login/"), url
    assert parked.get("k").status == "awaiting_approval"
    assert parked.approvals_for(row.code_digest) == []
    assert parked.annotation_history("default", row.code_digest) == []


def test_a_superuser_is_a_reviewer(client, parked, django_user_model):
    client.force_login(django_user_model.objects.create_superuser("root", password="pw"))
    row = parked.get("k")
    assert "approved; served" in _messages(_decide(client, row, "approve"))
    assert parked.get("k").status == "success"


def test_write_endpoints_do_not_answer_get(reviewer_client, parked):
    assert reviewer_client.get("/row/k/decide/").status_code == 405
    assert reviewer_client.get("/row/k/annotate/").status_code == 405
    assert parked.get("k").status == "awaiting_approval"


def test_reviewer_approves_tests(reviewer_client, parked):
    row = parked.get("k")
    page = reviewer_client.get("/row/k/").content.decode()
    assert "approve tests" in page and row.test_digest in page and payload_digest(row) in page
    response = _decide(reviewer_client, row, "approve")
    assert "approved; served" in _messages(response)
    after = parked.get("k")
    assert after.status == "success" and after.reviewed_by is None, "the decision is the record"
    [approval] = parked.approvals_for(row.code_digest, "default")
    assert (approval.reviewer, approval.decision, approval.scope) == ("alice", APPROVE, SCOPE_TESTS)
    assert approval.test_digest == row.test_digest


def test_reviewer_rejects_tests_with_reason(reviewer_client, parked):
    row = parked.get("k")
    response = _decide(reviewer_client, row, "reject", reason="too thin")
    assert "rejected" in _messages(response)
    after = parked.get("k")
    assert after.status == "failed" and "too thin" in after.error
    assert parked.approvals_for(row.code_digest)[0].decision == "reject"


def test_stale_test_digest_is_refused(reviewer_client, parked):
    row = parked.get("k")
    response = _decide(reviewer_client, row, "approve", test_digest="0" * 64)
    assert any(m.startswith("refused") for m in _messages(response))
    assert parked.get("k").status == "awaiting_approval"
    assert parked.approvals_for(row.code_digest) == []


def test_stale_payload_digest_is_refused(reviewer_client, parked):
    row = parked.get("k")
    response = _decide(reviewer_client, row, "approve", payload_digest="0" * 64)
    assert any(m.startswith("refused") for m in _messages(response))
    assert parked.get("k").status == "awaiting_approval"


def test_a_stale_reject_after_an_approve_is_recorded_and_stops_serving(reviewer_client, parked):
    row = parked.get("k")
    assert "approved; served" in _messages(_decide(reviewer_client, row, "approve"))
    assert parked.lookup("k")[0] == "hit"
    response = _decide(reviewer_client, row, "reject", reason="old page")
    [note] = _messages(response)
    assert "decision recorded; row is success, unchanged" in note and "stops being served" in note
    assert [a.decision for a in parked.approvals_for(row.code_digest)] == [REJECT, APPROVE]
    kind, again = parked.lookup("k")
    assert kind == WAIT and again.status == "awaiting_approval"


def test_a_stale_approve_after_a_reject_leaves_the_failed_row_alone(reviewer_client, parked):
    row = parked.get("k")
    _decide(reviewer_client, row, "reject")
    [note] = _messages(_decide(reviewer_client, row, "approve"))
    assert note == "decision recorded; row is failed, unchanged"
    assert parked.get("k").status == "failed"


def test_legacy_row_without_tests_gets_code_scope(reviewer_client, parked):
    parked._conn.execute("UPDATE cache SET test_digest = NULL, test_spec_json = NULL WHERE udf_key = 'k'")
    row = parked.get("k")
    page = reviewer_client.get("/row/k/").content.decode()
    assert "approve rewrite" in page and "None recorded (legacy row)" in page
    response = _decide(reviewer_client, row, "approve", scope="code", test_digest="")
    assert "approved; served" in _messages(response)
    assert parked.get("k").status == "success" and parked.get("k").reviewed_by == "alice"
    assert parked.approvals_for(row.code_digest)[0].scope == "code"


def test_annotate_valid_saves_and_reparks(reviewer_client, parked):
    row = parked.get("k")
    response = reviewer_client.post(
        "/row/k/annotate/",
        {"annotations": json.dumps(ANNOTATIONS), "project": "default"},
        follow=True,
    )
    assert any("annotations saved" in m for m in _messages(response))
    assert parked.annotations_for("default", row.code_digest).annotations == {
        "params": {"name": {"format": "enum", "nullable": True, "values": ["A", "B"]}}
    }
    assert parked.annotations_for("default", row.code_digest).author == "alice"
    assert parked.get("k").status == "pending"


def _api_row(client):
    return client.get("/api/rows/k").json()


def test_annotate_is_refused_when_the_annotations_changed_since_the_page(reviewer_client, parked):
    row = parked.get("k")
    page = _api_row(reviewer_client)
    assert page["annotation_id"] == ""
    mine = {"annotations": json.dumps(ANNOTATIONS), "annotation_id": page["annotation_id"]}
    assert reviewer_client.post("/row/k/annotate/", mine).status_code == 302
    clash = reviewer_client.post("/row/k/annotate/", {**mine, "annotations": "{}"})
    assert clash.status_code == 409 and "changed since this page" in clash.content.decode()
    assert len(parked.annotation_history("default", row.code_digest)) == 1
    fresh = {"annotations": "{}", "annotation_id": _api_row(reviewer_client)["annotation_id"]}
    assert reviewer_client.post("/row/k/annotate/", fresh).status_code == 302
    assert len(parked.annotation_history("default", row.code_digest)) == 2


def test_pinning_samples_is_refused_when_they_changed_since_the_page(reviewer_client, parked):
    row = parked.get("k")
    parked.record_samples("k", [["plain"]])
    shown = _api_row(reviewer_client)["samples_digest"]
    parked.record_samples("k", [["arrived later"]])
    response = reviewer_client.post(
        "/row/k/annotate/", {"annotations": "{}", "pin": "on", "samples_digest": shown}
    )
    assert response.status_code == 409 and "sampled rows changed" in response.content.decode()
    assert parked.annotation_history("default", row.code_digest) == []
    current = _api_row(reviewer_client)["samples_digest"]
    posted = {"annotations": "{}", "pin": "on", "samples_digest": current}
    assert reviewer_client.post("/row/k/annotate/", posted).status_code == 302
    assert sorted(parked.annotations_for("default", row.code_digest).annotations["examples"]) == [
        ["arrived later"],
        ["plain"],
    ]


def test_annotate_invalid_shows_path_and_saves_nothing(reviewer_client, parked):
    row = parked.get("k")
    bad = {"params": {"nope": {"format": "json"}}}
    response = reviewer_client.post("/row/k/annotate/", {"annotations": json.dumps(bad)})
    assert response.status_code == 400
    assert "no such parameter" in response.content.decode()
    response = reviewer_client.post("/row/k/annotate/", {"annotations": "{not json"})
    assert response.status_code == 400 and "Expecting property name" in response.content.decode()
    assert parked.annotations_for("default", row.code_digest) is None
    assert parked.get("k").status == "awaiting_approval"


def test_annotate_pins_json_native_samples_only(reviewer_client, parked):
    row = parked.get("k")
    parked.record_samples("k", [["plain"], [datetime(2024, 1, 1)], ["other"]])
    posted = {"annotations": "{}", "pin": "on", "project": "default"}
    posted["samples_digest"] = _api_row(reviewer_client)["samples_digest"]
    response = reviewer_client.post("/row/k/annotate/", posted, follow=True)
    [note] = [m for m in _messages(response) if "pinned" in m]
    assert "pinned 2" in note and "skipped 1" in note
    examples = parked.annotations_for("default", row.code_digest).annotations["examples"]
    assert sorted(examples) == [["other"], ["plain"]]


def test_signals_from_another_project(reviewer_client, parked):
    row = parked.get("k")
    parked.record_approval(
        Approval(
            project="etl",
            code_digest=row.code_digest,
            scope=SCOPE_TESTS,
            decision=APPROVE,
            reviewer="carol",
            test_digest=row.test_digest,
            payload_digest="p" * 64,
        )
    )
    parked.record_approval(
        Approval(
            project="ml",
            code_digest=row.code_digest,
            scope=SCOPE_TESTS,
            decision=APPROVE,
            reviewer="dave",
            test_digest="f" * 64,
            payload_digest="p" * 64,
        )
    )
    page = reviewer_client.get("/row/k/").content.decode()
    assert "carol" in page and "(same tests)" in page
    assert "dave" in page and "(different tests)" in page
    assert parked.approvals_for(row.code_digest, "default") == []
    mine, others = (
        reviewer_client.get("/row/k/", {"project": "etl"})
        .content.decode()
        .split("Signals from other projects")
    )
    assert "carol" in mine and "carol" not in others and "dave" in others


def test_project_selector_scopes_decisions(reviewer_client, parked):
    row = parked.get("k")
    page = reviewer_client.get("/", {"project": "etl"}).content.decode()
    assert 'value="etl"' in page
    _decide(reviewer_client, row, "approve", project="etl")
    assert parked.approvals_for(row.code_digest, "etl")[0].reviewer == "alice"
    assert parked.approvals_for(row.code_digest, "default") == []


def test_default_project_comes_from_settings(reviewer_client, parked, settings):
    settings.AI_UDF_DEFAULT_PROJECT = "etl"
    assert 'value="etl"' in reviewer_client.get("/").content.decode()


def test_a_blank_project_is_the_default_project(reviewer_client, parked):
    row = parked.get("k")
    assert 'value="default"' in reviewer_client.get("/", {"project": "  "}).content.decode()
    _decide(reviewer_client, row, "approve", project="   ")
    assert [a.project for a in parked.approvals_for(row.code_digest)] == ["default"]


def test_catalog_says_when_the_list_is_capped(reader_client, parked, monkeypatch):
    from aut_ui.review import views

    parked.insert_pending(
        udf_key="k2",
        source_text="def f(x): return x",
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    assert "showing" not in reader_client.get("/", {"status": "all"}).content.decode()
    monkeypatch.setattr(views, "ROW_LIMIT", 1)
    assert "showing 1 of 2" in reader_client.get("/", {"status": "all"}).content.decode()


def test_proxy_header_and_csrf_origins_come_from_the_environment(monkeypatch):
    import aut_ui.settings as ui_settings

    try:
        assert not hasattr(importlib.reload(ui_settings), "SECURE_PROXY_SSL_HEADER")
        monkeypatch.setenv("AI_UDF_UI_BEHIND_PROXY", "1")
        monkeypatch.setenv("AI_UDF_UI_CSRF_TRUSTED_ORIGINS", "https://a.example, https://b.example")
        reloaded = importlib.reload(ui_settings)
        assert reloaded.SECURE_PROXY_SSL_HEADER == ("HTTP_X_FORWARDED_PROTO", "https")
        assert reloaded.CSRF_TRUSTED_ORIGINS == ["https://a.example", "https://b.example"]
    finally:
        monkeypatch.undo()
        importlib.reload(ui_settings)


def test_catalog_content_is_escaped(reader_client, parked):
    parked._conn.execute("UPDATE cache SET source_text = '<script>alert(1)</script>' WHERE udf_key = 'k'")
    page = reader_client.get("/row/k/").content.decode()
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page


def test_unknown_row_is_404(reader_client, parked):
    assert reader_client.get("/row/nope/").status_code == 404
    assert reader_client.get("/api/rows/nope").status_code == 404


def test_row_page_shows_both_counters(reader_client, parked):
    parked._conn.execute("UPDATE cache SET attempt_count = 3, verification_retries = 2 WHERE udf_key = 'k'")
    assert "3 (verification retries: 2" in reader_client.get("/row/k/").content.decode()


def test_api(reader_client, parked):
    row = parked.get("k")
    listed = reader_client.get("/api/rows", {"status": "awaiting_approval", "limit": "5"}).json()
    [item] = listed["rows"]
    assert item["udf_key"] == "k" and item["test_digest"] == row.test_digest
    assert (item["attempts"], item["verification_retries"]) == (row.attempt_count, 0)
    assert listed["counts"] == {"awaiting_approval": 1}
    assert reader_client.get("/api/rows", {"status": "failed"}).json() == {
        "rows": [],
        "counts": {"awaiting_approval": 1},
    }
    assert reader_client.get("/api/rows", {"limit": "x"}).status_code == 400
    detail = reader_client.get("/api/rows/k").json()
    assert detail["payload_digest"] == payload_digest(row) and detail["code_digest"] == row.code_digest
    assert detail["test_spec"]["annotations"] == {} and "approvals" in detail and "signals" in detail
    assert reader_client.post("/api/rows").status_code == 405


def test_api_row_stays_valid_json_with_non_finite_samples(reader_client, parked):
    parked.record_samples("k", [[float("nan")], [float("inf")], ["Ada"]])

    def reject(constant):
        raise AssertionError(f"bare {constant} in the body")

    detail = json.loads(reader_client.get("/api/rows/k").content, parse_constant=reject)
    assert sorted(detail["samples"]) == [["Ada"], ["inf"], ["nan"]]


def test_api_row_keeps_the_shape_of_nested_samples(reader_client, parked):
    stamp = datetime(2024, 1, 1)
    parked.record_samples("k", [[[stamp, None]], [[1.0, float("nan")]], [{1: "a"}]])
    samples = reader_client.get("/api/rows/k").json()["samples"]
    for expected in ([["2024-01-01T00:00:00", None]], [[1.0, "nan"]], [{"1": "a"}]):
        assert expected in samples


def test_export_filename_survives_a_non_ascii_project(reviewer_client, parked):
    header = reviewer_client.get("/export/", {"project": "проект"})["Content-Disposition"]
    assert header.startswith("attachment; filename*=utf-8''ai_udf_review_%D0%BF")


def test_export_download(reviewer_client, parked):
    row = parked.get("k")
    _decide(reviewer_client, row, "approve", project="etl")
    response = reviewer_client.get("/export/", {"project": "etl"})
    assert response.status_code == 200
    assert 'filename="ai_udf_review_etl.json"' in response["Content-Disposition"]
    review_file = json.loads(response.content)
    assert review_file["project"] == "etl"
    [entry] = review_file["entries"]
    assert entry["code_digest"] == row.code_digest
    assert [a["reviewer"] for a in entry["approvals"]] == ["alice"]
    assert json.loads(reviewer_client.get("/export/", {"project": "ml"}).content)["entries"] == []


def test_catalog_names_the_udf_and_shows_this_projects_newest_decision(reviewer_client, parked):
    row = parked.get("k")
    page = reviewer_client.get("/", {"project": "etl"}).content.decode()
    assert ">greet</a>" in page and "decision in etl" in page
    _decide(reviewer_client, row, "approve", project="etl")
    page = reviewer_client.get("/", {"status": "all", "project": "etl"}).content.decode()
    assert "approved by alice" in page and "(same tests)" not in page
    assert "approved by alice" not in reviewer_client.get("/", {"status": "all"}).content.decode()
    # A decision on other tests is shown as such: the gate does not count it for these.
    parked._conn.execute("UPDATE cache SET test_digest = ? WHERE udf_key = 'k'", ("e" * 64,))
    page = reviewer_client.get("/", {"status": "all", "project": "etl"}).content.decode()
    assert 'approved by alice <span class="muted">(different tests)</span>' in page
    parked.record_approval(
        Approval(
            project="ml", code_digest=row.code_digest, scope=SCOPE_TESTS, decision=REJECT, reviewer="dave"
        )
    )
    assert (
        "rejected in <code>ml</code> by dave"
        in reviewer_client.get("/row/k/", {"project": "etl"}).content.decode()
    )
    assert "rejected by dave" in reviewer_client.get("/", {"status": "all", "project": "ml"}).content.decode()


def test_row_page_heading_is_the_function_name(reader_client, parked):
    page = reader_client.get("/row/k/").content.decode()
    assert "<h1>greet<span" in page and "<title>greet</title>" in page


def test_a_row_that_failed_verification_is_not_called_legacy(reader_client, parked):
    parked._conn.execute(
        "UPDATE cache SET status = 'failed', test_digest = NULL, test_spec_json = NULL WHERE udf_key = 'k'"
    )
    page = reader_client.get("/row/k/").content.decode()
    assert "legacy" not in page and "did not pass verification" in page
    parked._conn.execute("UPDATE cache SET status = 'pending' WHERE udf_key = 'k'")
    assert "none yet: not verified" in reader_client.get("/row/k/").content.decode()


def test_samples_are_a_table_that_marks_null_and_empty(reader_client, parked, monkeypatch):
    from aut_ui.review import data

    monkeypatch.setattr(data, "SAMPLES_SHOWN", 4)
    parked.record_samples("k", [[None], [" Ada "], [""], ['{"a": 1}']])
    page = reader_client.get("/row/k/").content.decode()
    assert '<table class="samples">' in page and "<th>name</th>" in page
    assert '<td class="null"><span>NULL</span></td>' in page
    assert '<td class="null"><span>&quot;&quot;</span></td>' in page
    assert '<td class="str"><span> Ada </span></td>' in page
    assert '<td class="str"><span>{&quot;a&quot;: 1}</span></td>' in page
    assert "The latest 4 sampled rows." in page


def test_annotation_errors_scroll_to_the_form(reviewer_client, parked):
    page = reviewer_client.get("/row/k/").content.decode()
    assert 'action="/row/k/annotate/#annotations"' in page and 'id="annotations"' in page


def test_reader_is_told_the_annotations_are_the_tested_ones(reader_client, parked):
    row = parked.get("k")
    parked.set_annotations("default", row.code_digest, {**ANNOTATIONS, "notes": "codes A or B"}, "alice")
    page = reader_client.get("/row/k/").content.decode()
    assert "The tests above ran" not in page, "re-verification pending: the shown tests are the old ones"
    assert "<details><summary>" in page and "alice" in page
    from ai_udf_transpile.backends.fake import FakeBackend
    from ai_udf_transpile.worker import process_row

    assert parked.claim("k", "fake")
    process_row(parked, parked.get("k"), FakeBackend(), spark=None, verify_fn=lambda **k: (True, None))
    page = reader_client.get("/row/k/").content.decode()
    assert "The tests above ran with these annotations. Notes: codes A or B" in page


def test_login_page_has_no_nav_links(client, db):
    page = client.get("/login/").content.decode()
    assert 'href="/export/' not in page and "log out" not in page


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("def greet(name: str) -> str:\n    return name\n", "greet"),
        ("@cached\nasync def fetch(x):\n    return x\n", "fetch"),
        ("lambda x: x + 1", ""),
        ("", ""),
    ],
)
def test_udf_name(source, name):
    from aut_ui.review.data import udf_name

    assert udf_name(source) == name


def test_a_tie_shows_the_reject_the_gate_counts(reviewer_client, parked):
    row = parked.get("k")
    for decision, who in ((REJECT, "dave"), (APPROVE, "erin")):  # the approve is stored last
        parked.record_approval(
            Approval(
                project="default",
                code_digest=row.code_digest,
                scope=SCOPE_TESTS,
                decision=decision,
                reviewer=who,
                test_digest=row.test_digest,
                created_at="2026-12-01T10:00:00.000000",
            )
        )
    page = reviewer_client.get("/", {"status": "all"}).content.decode()
    assert "rejected by dave" in page and "approved by erin" not in page


def test_a_gpu_kernel_row_shows_its_java_and_its_kernel(reader_client, parked):
    parked._conn.execute(
        "UPDATE cache SET target_kind = 'gpu_kernel', impl_source = 'class LowBits {}', "
        "impl_entry = '__device__ void udf() {}', catalyst_sql = NULL WHERE udf_key = 'k'"
    )
    page = reader_client.get("/row/k/").content.decode()
    assert (
        "Rewrite (gpu_kernel)" in page and "class LowBits {}" in page and "__device__ void udf() {}" in page
    )


def test_a_bad_hidden_annotate_field_is_a_400(reviewer_client, parked):
    form = {"annotations": "{}", "annotation_id": "9" * 33}
    response = reviewer_client.post("/row/k/annotate/", form)
    assert response.status_code == 400 and "at most 32 characters" in response.content.decode()


def test_a_save_that_lands_after_the_page_check_is_refused(reviewer_client, parked, monkeypatch):
    from aut_ui.review import views

    row = parked.get("k")
    parked.record_samples("k", [["Ada"]])
    page = _api_row(reviewer_client)
    real_pin = views.pin_examples

    def racing(annotations, rows):
        # Another reviewer's save commits between this request's check and its write.
        parked.set_annotations("default", row.code_digest, ANNOTATIONS, "bob")
        return real_pin(annotations, rows)

    monkeypatch.setattr(views, "pin_examples", racing)
    form = {"annotations": "{}", "pin": "on", "samples_digest": page["samples_digest"], "annotation_id": ""}
    response = reviewer_client.post("/row/k/annotate/", form)
    assert response.status_code == 409 and "changed since this page" in response.content.decode()
    assert [r.author for r in parked.annotation_history("default", row.code_digest)] == ["bob"]


def test_a_served_row_with_tests_can_still_be_rejected(reviewer_client, parked):
    row = parked.get("k")
    _decide(reviewer_client, row, "approve")
    page = reviewer_client.get("/row/k/").content.decode()
    assert 'id="decide"' in page and "A reject here stops serving it" in page
    [note] = _messages(_decide(reviewer_client, parked.get("k"), "reject"))
    assert "stops being served at its next lookup" in note
    parked._conn.execute("UPDATE cache SET test_digest = NULL, test_spec_json = NULL WHERE udf_key = 'k'")
    assert 'id="decide"' not in reviewer_client.get("/row/k/").content.decode(), "legacy: exact rewrite only"


def test_samples_are_not_called_the_inputs_it_was_checked_on(reader_client, parked):
    parked.record_samples("k", [["Ada"]])
    page = reader_client.get("/row/k/").content.decode()
    assert "Sampled real inputs" in page and "may not have been checked" in page
    assert "checked on" not in page
