# BASIC_UI: review, annotations, and the catalog UI

Status: built on `feature/review-annotations-ui` (stacked on the
approve/reject digest fix, `feature/streamlit-support`). The Streamlit
prototype on `wip/streamlit-dashboard` (`1cf49ae`) is superseded.

## What a reviewer approves: the tests, per project

An approval says "these tests are sufficient for this UDF in this project",
not "this rewrite is fine". Any rewrite that passes approved tests is served
without another review, so the backend can keep iterating on the code.

- **code digest** -- the UDF (source, params, types, return type, closure),
  without the Spark version `udf_key` folds in. Same code, same digest, in
  any project and across Spark upgrades.
- **test spec** -- code digest + input annotations (with pinned example rows)
  + tolerance + partyOnStrings (always on now: string rewrites are verified
  that way whatever the session says). Its sha256 is the **test digest**. Sampled
  rows are extra evidence on top, not part of the spec, so an approval moves
  between machines whose samples differ.
- **approval record** -- project, code digest, scope (`tests`, or `code` for
  the old exact-payload sign-off), decision, reviewer, reason, test digest,
  payload digest, a snapshot of the spec, timestamp (microseconds). Append-only.
- **signals** -- the same code digest approved or rejected in another
  project is shown next to the row. It never counts as an approval here: the
  data is different even when the code is not.

Approve/reject pin what was rendered (test digest, payload digest, and for
annotations the record being edited and the sampled rows being pinned), so a
row that changed under the reviewer is refused, not signed off.

### The gate

A row with a test digest is served under `requireApproval` iff:

1. the latest decision in the **current project** on its code digest that
   applies to it is an approve (newest wins, a tie goes to reject; it applies
   if it is a `tests` decision on the row's test digest, or a `code` decision
   on its payload digest), **and**
2. the row's test digest is still the digest of the *current* annotations.
   If not, lookup requeues the row to pending, whether it was served or
   parked (under another project's annotations, say); a remote row is
   neither served nor parked here.

A later reject therefore revokes a row that was already served, at its next
lookup; `reviewed_by`/`reviewed_at` are not consulted. Rows without a test
digest (pre-review rows, or `mark_success` with no tests) keep the old
`reviewed_at` rule. A `tests` approve/reject does not stamp the row; the
`code` scope still does (and records the decision).

**One SQLite file is one project's gate.** The row cache is project-agnostic,
the decisions are not; the gate asks "approved *here*", using the project of
the running session (`AI_UDF_TRANSPILE_PROJECT`, `--project`). To serve
several projects from one cache, share through write-back: each reader keeps
its own staging file.

## Annotations

Reviewers say what a string input really holds, so verification generates
realistic values instead of random text, which is weak evidence for a string
UDF (the reason string inputs need partyOnStrings):

```json
{
  "params": {
    "payload": {"format": "json", "fields": {
      "name": {"type": "string", "presence": "always"},
      "age":  {"type": "int",    "presence": "sometimes"}}},
    "day":  {"format": "date", "pattern": "%Y-%m-%d", "nullable": false},
    "code": {"format": "enum", "values": ["A", "B"]}
  },
  "examples": [["{\"name\": \"x\"}", "2024-01-01", "A"]],
  "notes": "for the next reviewer; does not change the tests"
}
```

Formats: `json` (fields present always/sometimes, nested objects/arrays),
`date` (strftime pattern), `number` (int/float in a string), `enum`.
`examples` always run, first, and are never cut by the example cap. Changing
annotations changes the test digest: parked (and still-verifying) rows go
back through verification against the new tests, test digest cleared (fresh
retry budget). A notes-only edit, or an imported record older than the
current one, leaves the tests, and the rows, as they are. The backend sees the
annotations in `types.json`. A worker that sees the annotations change
mid-verification, or before its approval check, requeues the row instead of
writing a stale digest; one that cannot read them fails the row. A UI save is
refused (409) if another save landed after the page was shown, checked in the
same transaction as the write.

## Where it lives

- **SQLite** (local): `approvals`, `annotations` (history kept), `seeds`
  tables next to `cache`.
- **Write-back** (Iceberg or Parquet, the shared path): `<table>_approvals`
  and `<table>_annotations`, appended on write and on the next flush, so a
  decision made in the UI or CLI (no Spark) is published by the next Spark
  process. Remote decisions and annotations are pulled into local staging at
  start, on every flush, and when a merged read sees them, so a reject made
  elsewhere stops serving here from the next process start (or flush).
- **Delta**: browse only (`list_rows`, `status_counts`). Approvals stay the
  old per-row sign-off there. Not planned further.

## Checked-in review files

`python -m ai_udf_transpile.export --project etl --output ai_udf_review.json`
writes one project's annotations, approvals, and verified rewrites as
JSON (approvals keep their timestamps) to commit next to the code.
`reviewFiles` (conf) imports them at `enable()`: annotations and approvals
land in the catalog, rewrites become seeds the worker verifies against the
tests before serving -- no AI call. An imported approval keeps its timestamp,
one with no timestamp or a future one is skipped (same for records pulled from
the write-back tables), and none is added twice, so a file cannot outvote a
newer local decision; annotation content already seen in the history is not
re-imported, so a UI edit sticks. A seed that fails verification is marked
failed and the worker goes straight to the backend. Anyone who can merge to that repo can approve for that project; that is
the GitOps trust model, same as `register_impl`.

## The UI: Django, separate distribution

`ui/` is `ai-udf-transpile-ui`: Django because approval needs a real identity
(auth, sessions, CSRF, groups are solved; `request.user` is the reviewer) and
because a request/response model makes the digest a hidden form field instead
of a rerun workaround. It talks to the catalog only through the library; no
ORM models over the catalog, no Spark session. Reviewers are the `reviewers`
group (or superusers); everyone else logged in is read-only.

Pages: catalog by status with counts, each UDF by its function name and its
newest decision in the project, row detail (source, rewrite, test spec,
samples, approval history, signals, annotation history), annotate (JSON,
validated, optional "pin sampled rows as examples"), approve/reject tests
(also on a served row with tests, so a reviewer can revoke it), export
download. Read-only JSON at `/api/`. A decision says what happened
("approved; served", "decision recorded; row is success, unchanged; it stops
being served at its next lookup", or refused). Behind a TLS proxy set
`AI_UDF_UI_BEHIND_PROXY=1` (trusts `X-Forwarded-Proto`) and
`AI_UDF_UI_CSRF_TRUSTED_ORIGINS` (comma-separated).

The CLI (`python -m ai_udf_transpile.approve`) stays a supported path: same
tests-scope approvals, `--annotate`, `--scope code` for the old behaviour.

## Postgres, or a separate server

Looked at three shapes:

1. **Postgres for the UI's own database** (users, sessions). Done: set
   `AI_UDF_UI_DB=postgres` plus the usual `PG*` variables. Costs nothing.
2. **`PostgresCatalog`** -- the catalog itself in Postgres. Real row CAS
   (`UPDATE ... WHERE status = 'pending'`, `SELECT ... FOR UPDATE` where
   SQLite uses `BEGIN IMMEDIATE`), every driver and the UI see the same rows
   live, no Spark needed to share approvals. Cost: a driver dependency
   (psycopg) and credentials on every driver; executor sampling must use the
   accumulator transport. Not done -- the natural next step if
   SQLite + Iceberg write-back stops being enough. Ticket it.
3. **REST catalog** (`catalog=rest`, the runtime calls the Django server).
   Puts a network service in UDF definition, which today never blocks on
   anything remote. Not doing it; the review-file export is the cross-machine
   path instead.

## Not planned

- Editing or hand-writing rewrites in the UI (use `register_impl`).
- Per-UDF ACLs, multi-tenant catalogs beyond the project tag.
- Write API with tokens (the JSON API is read-only; writes go through forms).
- Anything that holds a Spark session.

## Tickets (not done)

- Per-project cache rows, so one SQLite file can gate several projects
  without write-back.
- `maxExamples` and targets are not in the test spec: an approval carries
  into a session with `maxExamples=1`. A design call, not a bug fix.
