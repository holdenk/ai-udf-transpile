from datetime import datetime

from django.conf import settings
from django.contrib import messages
from django.http import Http404, HttpResponse, JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils.http import content_disposition_header, urlencode
from django.views.decorators.http import require_GET, require_POST

from ai_udf_transpile import approve
from ai_udf_transpile.export import build_review_file, dumps_review_file
from ai_udf_transpile.review import SCOPE_TESTS, AnnotationConflict, pin_examples, test_annotations
from aut_ui.review import data
from aut_ui.review.access import reviewer_only
from aut_ui.review.forms import AnnotateForm, DecisionForm

DEFAULT_STATUS = "awaiting_approval"
ROW_LIMIT = 500
REFUSED = (
    "refused: the rewrite or tests changed since this page was shown, or the row is not awaiting approval"
)


def _project(request):
    asked = request.GET.get("project") or request.POST.get("project") or ""
    return asked.strip() or settings.AI_UDF_DEFAULT_PROJECT


def _row_url(udf_key, project):
    return f"{reverse('row', args=[udf_key])}?{urlencode({'project': project})}"


def _row_page(request, catalog, udf_key, project, status=200, **extra):
    row = catalog.get(udf_key)
    if row is None:
        raise Http404(udf_key)
    context = {"row": data.detail(catalog, row, project), "project": project, **extra}
    return render(request, "review/row.html", context, status=status)


@require_GET
def index(request):
    project = _project(request)
    status = request.GET.get("status", DEFAULT_STATUS)
    with data.open_catalog() as catalog:
        counts = catalog.status_counts()
        rows = [
            {**data.summary(r), "decision": data.latest_decision(catalog, r, project)}
            for r in catalog.list_rows(None if status == "all" else status, ROW_LIMIT)
        ]
    tabs = [("all", sum(counts.values())), *sorted(counts.items())]
    context = {
        "project": project,
        "status": status,
        "tabs": tabs,
        "total": dict(tabs).get(status, 0),
        "rows": rows,
    }
    return render(request, "review/catalog.html", context)


@require_GET
def row(request, udf_key):
    with data.open_catalog() as catalog:
        return _row_page(request, catalog, udf_key, _project(request))


def _outcome(approved, scope, before, after):
    if before.status == "awaiting_approval" and after.status == "success" and approved:
        return "approved; served"
    if before.status == "awaiting_approval" and after.status == "failed" and not approved:
        return "rejected"
    note = f"decision recorded; row is {after.status}, unchanged"
    if not approved and scope == SCOPE_TESTS and after.status == "success":
        return f"{note}; it stops being served at its next lookup"
    return note


@require_POST
@reviewer_only
def decide(request, udf_key):
    project = _project(request)
    form = DecisionForm(request.POST)
    if not form.is_valid():
        messages.error(request, f"refused: {form.errors.as_text()}")
        return redirect(_row_url(udf_key, project))
    d = form.cleaned_data
    approved = d["decision"] == "approve"
    with data.open_catalog() as catalog:
        before = catalog.get(udf_key)
        if before is None:
            raise Http404(udf_key)
        ok = approve.decide(
            catalog,
            udf_key,
            approved,
            scope=d["scope"],
            reviewer=request.user.get_username(),
            project=project,
            reason=d["reason"],
            tests=d["test_digest"],
            pinned=d["payload_digest"],
        )
        after = catalog.get(udf_key)
    if ok:
        messages.success(request, _outcome(approved, d["scope"], before, after))
    else:
        messages.error(request, REFUSED)
    return redirect(_row_url(udf_key, project))


@require_POST
@reviewer_only
def annotate(request, udf_key):
    project = _project(request)
    with data.open_catalog() as catalog:
        row = catalog.get(udf_key)
        if row is None:
            raise Http404(udf_key)
        form = AnnotateForm(request.POST, row=row)

        def refuse(error, status):
            text = request.POST.get("annotations", "")
            return _row_page(
                request, catalog, udf_key, project, status=status, annotate_error=error, annotate_text=text
            )

        if not form.is_valid():
            return refuse("; ".join(e for errors in form.errors.values() for e in errors), 400)
        changed = "refused: the annotations were changed since this page was shown"
        current = catalog.annotations_for(project, row.code_digest)
        if form.cleaned_data["annotation_id"] != (str(current.id) if current else ""):
            return refuse(changed, 409)
        annotations = form.cleaned_data["annotations"]
        pinned = skipped = 0
        if form.cleaned_data["pin"]:
            samples = catalog.samples_for(udf_key, limit=data.SAMPLES_SHOWN)
            if data.samples_digest(samples) != form.cleaned_data["samples_digest"]:
                return refuse("refused: the sampled rows changed since this page was shown", 409)
            usable = [s for s in samples if len(s) == len(row.param_names) and data.json_native(s)]
            pinned, skipped = len(usable), len(samples) - len(usable)
            annotations = pin_examples(annotations, usable)
        try:
            # Checked again in the write's own transaction: another save may have landed since.
            catalog.set_annotations(
                project,
                row.code_digest,
                annotations,
                request.user.get_username(),
                expected_id=form.cleaned_data["annotation_id"],
            )
        except AnnotationConflict:
            return refuse(changed, 409)
    note = (
        f"; pinned {pinned} sampled row(s), skipped {skipped} (not JSON-native)" if pinned or skipped else ""
    )
    retest = test_annotations(annotations) != test_annotations(current.annotations if current else {})
    then = "parked rewrites will be re-verified" if retest else "the tests are unchanged"
    messages.success(request, f"annotations saved{note}; {then}")
    return redirect(_row_url(udf_key, project))


@require_GET
def export(request):
    project = _project(request)
    with data.open_catalog() as catalog:
        review_file = build_review_file(catalog, project, all_rewrites=request.GET.get("all_rewrites") == "1")
    return HttpResponse(
        dumps_review_file(review_file),
        content_type="application/json",
        headers={"Content-Disposition": content_disposition_header(True, f"ai_udf_review_{project}.json")},
    )


@require_GET
def api_rows(request):
    try:
        limit = int(request.GET.get("limit", 100))
    except ValueError:
        return JsonResponse({"error": "limit must be an integer"}, status=400)
    with data.open_catalog() as catalog:
        rows = catalog.list_rows(request.GET.get("status") or None, limit)
        counts = catalog.status_counts()
    return JsonResponse({"rows": [data.summary(r) for r in rows], "counts": counts})


def _json_safe(value):
    """Sampled values with what JSON cannot hold (NaN, infinity, bytes, other keys) as text."""
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k if isinstance(k, str) else str(k): _json_safe(v) for k, v in value.items()}
    return value if data.json_native(value) or isinstance(value, datetime) else str(value)


@require_GET
def api_row(request, udf_key):
    with data.open_catalog() as catalog:
        found = catalog.get(udf_key)
        if found is None:
            return JsonResponse({"error": "not found"}, status=404)
        detail = data.detail(catalog, found, _project(request))
    detail["samples"] = _json_safe(detail["samples"])
    return JsonResponse(detail)
