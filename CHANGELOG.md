# Changelog

Alpha software: no releases yet, so everything sits under Unreleased, newest
first. Perf numbers are from one local machine (4 cores, PyPI PySpark 4.3.0,
JDK 21, local mode, min of 3 rounds) and the `claude` CLI backend; they are
evidence for a direction, not a promise about your cluster.

## Unreleased

### Whole-repo review: correctness fixes and less code (2026-12-30)

A review of everything so far; about a thousand fewer lines. Cache keys change
for UDFs that capture a tuple or `bytes`, and for nested UDFs with multi-line
strings; their old rows are no longer used.

**Spark 4.3 and Arrow.** Spark 4.3 turns
`spark.sql.execution.pythonUDF.arrow.enabled` on by default. With pandas and
pyarrow installed, plain `udf()` then makes Arrow UDFs, which Spark never
offers to transpilers, so the plugin silently did nothing. `enable()` now
warns; the tests, examples and docs turn the setting off.

**Verification gate**
- The gate judges the value that is served: after the cast to the declared
  return type, with a Python `Decimal` rounded to the declared scale. Correct
  rewrites are no longer rejected for that difference.
- An `int` parameter called on a `double` or `decimal` column fails the query
  on a value that is not a whole number, for SQL, Java and Rust rewrites. It
  used to compute on the truncated value. Annotate the parameter `float` if
  the column has fractions.
- A UDF that changes its list or dict argument in place no longer changes what
  the rewrite is tested on, which could verify a wrong rewrite.
- A Python UDF that loops for too long fails verification after
  `verifyQueryTimeoutSeconds` instead of hanging the worker (one long C call is
  interrupted only when it returns), and `sys.exit()` no longer ends the worker.
- The scan for `reflect` / `java_method` splits SQL the way Spark does. Escaped
  quotes, raw literals, backticks, nested comments and hints could hide a call.
  `IDENTIFIER(..)` is refused.
- With `sampling` on, UDFs can be called with keyword arguments.

**Keys and `enable()`**
- Captured tuples and `bytes` are stored as such. They came back as lists and
  strings, so a rewrite could be verified against the wrong function.
- Captured enum members, NumPy scalars and named tuples are not plain literals:
  those UDFs stay in Python, as do bound methods and functions that
  rebind a name outside themselves (`global`, `nonlocal`).
- A type name in a local annotation no longer stops a UDF from being transpiled.
- `enable()` uses the `catalog` and `sqlitePath` set on the session unless you
  pass them. A second `enable()` closes the previous catalog and moves the
  inline worker to the new one.
- `register_impl` accepts an `@udf`-decorated function and return types such as
  `"long"` or `"decimal(10, 2)"`. When it fails, a rewrite awaiting approval or
  a row a worker is processing is left as it was.
- Prefill revisits files when `targets` changes and reports a parked rewrite as
  in-flight, not failed. Files scanned by an earlier version are scanned again.

**Catalog and review**
- An approved rewrite that is checked again is no longer taken for a rejected
  one. Approving a payload that was rejected before lifts that rejection.
- A failed retry replaces the whole previous candidate, not parts of it.
- Rejecting a rewrite that came from a review file retires it.
- A rewrite replaced while its predecessor was being written back is still
  published.
- Several processes can open the same SQLite catalog at once.
- `approve` shows the Java and CUDA of a GPU kernel row, and `model_stats` works
  with a write-back table.

**Backends and targets**
- An error message from a CLI is no longer taken for a rewrite: it goes into the
  row's error and the row is retried. With `backend=ensemble` the next backend
  gets its turn, and the GPU kernel offer reaches all of them.
- The bytecode backend declines comparing an integer with a non-constant double
  (`2**53 + 1 == 2.0**53` was true) and `str + int`.
- Java rewrites may declare a helper class first, and jars are no longer staged
  in a `/tmp` directory shared between users.
- The per-CLI backend classes are gone; `get_backend(name)` is unchanged.

**Examples and benchmarks**
- Scripts read only rows of the running Spark version, and report a Python
  fallback when Spark drops a rewrite at plan time.
- `bench_catalog.py` times Python on the same Parquet frame as Comet, and
  aibench medians count repeats at or below the baseline. Earlier Comet
  speedups and aibench medians are not comparable.
- Removed `bench/tools/compare_standalone.py` (use `aibench summarize`) and five
  aibench config keys that nothing read.

### Review: fixes from code review (2026-12-16)

A parked row whose tests are stale for the current project (another project's
annotations) is verified again at lookup, as a served one already was, and a
worker requeues a result whose tests changed before its approval check
instead of parking it. A notes-only annotation edit, or an imported record
older than the current one, no longer restarts verified rows. An attempt that
was reclaimed cannot requeue the next attempt's row; a review-file rewrite
that does not compile is dropped like one that fails verification, and only
the seed that was tried is dropped. `approve --scope code` is honoured in
interactive review. Review-file import refuses malformed approvals and seeds
per entry, before storing anything from it; malformed annotation values are
annotation errors, not crashes. In the UI: a served row with tests keeps its
decide form, so a reviewer can revoke it; an annotation save is checked
against concurrent saves in the write's transaction; any bad form field is a
400; ties show the reject the gate counts; GPU kernel rows show their Java and
CUDA; sampled rows are no longer called the inputs a rewrite was checked on.

### Review UI: function names, this project's decision, readable samples (2026-12-15)

From a screenshot pass over the Django UI. The catalog and row pages name
each UDF by its Python function (the 64-character key stays, smaller), and
the catalog shows each row's newest decision in the selected project, marked
when it was made on other tests or another rewrite. That replaces "reviewed
by", which tests-scope decisions never fill in. A failed or pending row is no
longer called a "legacy row": it has no tests because it never passed
verification. Sampled rows are a table under the parameter names, with `NULL`
and the empty string marked. Other projects' rejects read "rejected", not
"rejectd". An annotation error scrolls to the form. Approve and reject look
different. A reader sees the tested annotations once instead of three times,
and older annotations are collapsed. The pages fit a phone, and the login
page shows no navigation links.

### Reviewer annotations beat string formats (2026-12-11)

A reviewer's annotation for a parameter wins over a format set with
`ai_udf_transpile.annotate` or learned from samples; without this the learned
format replaced it, so the approved tests were not the tests that ran. Those
two stay outside the test digest, like samples. Not done: `string_formats`,
`structuredStrings` and `minStringEvidence` in the test spec (it would stale
existing approvals, and `maxExamples` is outside it too).

### Where the approval gate meets claim tokens and shared rows (2026-12-11)

Annotating a parked or provisional row now drops its claim token, so the
superseded attempt cannot fail the restarted row. A failed `register_impl`
restores the row with its tests, so it is not parked for lack of a test
digest. Only a code-scope reject remembers the payload in `rejected_digests`
(a tests-scope reject says the tests are insufficient, not that the payload
is bad). A shared-table row's `code_digest` is recomputed, never trusted, so
it cannot ride another UDF's approvals. Not done: the shared table's review
stamps and approval rows are still trusted (only the origin is not); the
rejection memory keys on `payload_digest`, which includes tolerance and
captures, so a shared row with the rejected SQL and another tolerance is not
recognised as rejected; and `requeue` is still not fenced by the claim token.

### A parked row is served once its tests are approved (2026-12-11)

A row in `awaiting_approval` is served at its next lookup once the current
project's newest decision approves its current tests, however that decision
arrived (review file, `merge_remote`, another process; with write-back, at the
next review sync); before, only
`approve` released it. "Approval not required" does not release a parked row.

### String inputs need partyOnStrings; JSON draws keep the sampled keys (2026-12-11)

With `partyOnStrings` off (the default), a string parameter drew only `NULL`.
Without samples, a string UDF was then verified on no string content at all,
and an identity rewrite of a string reversal passed. Now a UDF with a `string`
input is not transpiled unless `partyOnStrings` is on. The hook declines it
and `prefill` skips it with the reason, so the Python UDF runs. Breaking: set
`spark.sql.experimental.aiUdfTranspile.partyOnStrings=true` to keep transpiling
string UDFs. The `string` category in `inputCategories` is still required too,
and the return type does not matter.

A string rewrite is always verified as if the flag were on: random text and
`NULL`, the built-in adversarial strings (`1_000`, `nan`, `ß`, ...), and any
sampled rows. The worker and `register_impl` verify that way even in a session
with the flag off, because only a session with the flag on serves the row.
`hypothesis_check` itself now draws random text for strings with or without
`party_on_strings`, and `_strategy_for` no longer takes `party_on_strings`.

A JSON or query-string parameter mixes in plain text and `NULL`. The old
`one_of(documents, documents, documents, none)` did not weight documents,
because `st.one_of` drops repeated branches, so an explicit selector now picks
a document four times in six and text or `NULL` once each. Half the
JSON draws now keep every top-level sampled key, so a parser that indexes them
is compared instead of raising `KeyError`. A nested object keeps its keys only
when its value takes the observed type. Values still switch to another type
about half the time.

Every benchmark sets `partyOnStrings=true` before `enable()`, because the inline
worker may poll at once. That covers `bench_catalog`, `bench_micro`,
`bench_tpcds_udfs`, `bench_fhi_udfs`, `bench_bytecode_vs_static` and
`fill_targets`; the `bench/` harness already did. `bench_catalog` did not set
it before and would have served no string UDF. `bench_fhi_udfs
--sampled-strings-only` is gone: with the flag off it would now refuse every
string UDF.

### The gate and prompts cover the bugs filed against Spark's own transpiler (2026-12-11)

The bugs and fixes filed under SPARK-54783 (Spark's static Python UDF
transpiler) are mostly bug classes an AI rewrite can hit too. The gate now
tests for them and the prompts warn about them:

- **NaN, ±inf, −0.0.** Double params get NaN, ±inf, −0.0, 0.1, 2^53, 2^24+1
  and the smallest subnormal as built-in examples, and random draws are
  float64 (they were float32) mixed with those values. NaN results agree with
  NaN. Spark orders NaN above +inf and has `NaN = NaN`, so `x > 0`, `a == b`
  as `<=>`, and `greatest`/`least` rewrites now fail where they used to pass
  (SPARK-58781, SPARK-59091, SPARK-60819, SPARK-61913). The `np_clip` and
  `tpcds_below_threshold` fixtures were wrong on NaN and are fixed.
- **float32.** A `float` param gets float32 values only, and a `float`
  return is compared after rounding to float32. A rewrite that leaves `x * x`
  in float32 is rejected (SPARK-59089).
- **Narrow columns at serve time.** A rewrite verified on `bigint` or `double`
  params was served with the placeholders bound to whatever column the call
  passed: `_udf_param_0 + 1` overflowed on an `int` column at 2^31−1, `x * x`
  ran in float32 on a `float` column, and a Java UDF got a `ClassCastException`
  (`Integer` to `Long`). Those placeholders and Java arguments are now cast to
  `BIGINT` / `DOUBLE`, in verification and when served
  (`verify.pin_param_types`).
- **An all-`NULL` row** is always an explicit example, so `None == None`
  rewritten as `=` is caught on every run.
- **Results no row can hold.** A string or binary result of 2 GiB or more is
  out of contract, like `round(1e37)` for a `bigint` return: PySpark refuses
  to send a frame that large back from a Python worker. So `repeat`'s
  `CAST_OVERFLOW` past int32 no longer fails a correct `s * n` rewrite.
- **Strings** (with `partyOnStrings`): tab/newline/NBSP padding (`strip()` vs
  `trim()`), a code point past U+FFFF (Java's UTF-16 `length()`), `ΟΔΟΣ`
  (final sigma) and `İ` (`lower()` grows the string) (SPARK-59816).
- **Prompts.** New rules for NaN comparisons with `isnan` templates, `==` with
  `None` as `<=>`, truthiness, fractional literals being DECIMAL (`0.1D`),
  `AND`/`OR` not short-circuiting a raising operand (`REMAINDER_BY_ZERO` under
  subexpression elimination: use nested `CASE WHEN`), narrow numeric inputs,
  `str * n` and `repeat`'s `CAST_OVERFLOW` (SPARK-62816), and for Java, code
  points vs UTF-16, whole-string case mapping with `Locale.ROOT`, and
  `Math.max` with NaN. The Rust prompt covers `f64::max` with NaN and `f32`
  params.
- **The bytecode backend** emitted plain `<`/`<=`/`==` on doubles and `0.1`
  (a DECIMAL) for float constants. Comparisons on values that may be NaN now
  carry `isnan` guards, and float constants are double literals (`0.1D`).

`tests/test_property_mutants.py` has a mutant for each class, and on the old
gate five of them survived or a correct rewrite was rejected.

### Benchmark harness (2026-12-10)

`bench/` is a config-driven harness that runs the python, arrow, static, bytecode and replayed AI
arms over the same seeded data with setup excluded, a per-query baseline subtracted and a plan
check per arm. It reports coverage, speedup, slower-than-Python cases and time payback of the
one-time rewrite cost. Code only: no results and no AI catalogs. See `bench/README.md`.

### Serving honours `targets` (2026-12-10)

The worker asked for and accepted only the kinds in `targets`, but serving
took any cached row: the key has no kind, so a session pinned to `java_udf`
was served a Catalyst rewrite another session had filled. A row this session
would never serve now sends the UDF to a twin key, the way a Rust row a
session cannot run already did: `spark_version` gains one `+no-<kind>` per
excluded kind, in sorted order (`+no-rust` is the one-kind case, unchanged).
The twin gets its own rewrite, and the worker offers it only the kinds its
sessions serve. The other row is never touched: routing is decided on
side-effect-free reads (the write-back table's row included) before lookup,
which may park or re-queue a row. Provisional and awaiting-approval rows count
too. A `gpu_kernel` row counts as `java_udf`, as in the worker.

### Write-back readers agree on a key's newest row (2026-12-10)

A reader picked a key's row from the shared table with `ORDER BY updated_at
DESC LIMIT 1`, on one-second stamps. Two writers publishing in the same
second tied, and which row a reader served depended on append order.
Catalog stamps now carry microseconds (rows written before still sort
correctly against them, and `parse_iso` reads both forms), and ties on
`updated_at` break on `created_at`, then the payload columns, so every
reader picks the same row. Writers with skewed clocks still order by their
own clocks: a writer whose clock is behind can lose to an older row.

### register_impl no longer overwrites rows it should leave alone (2026-12-10)

`register_impl` replaced the catalog row in any status. If its reconstruction
smoke test then failed, the rewrite that had been serving was gone: the key
was left failed with nothing to serve. It also overwrote a row a worker was
still transpiling, and re-registering the exact rewrite a reviewer had
rejected, or that was awaiting approval, put it in service, since human rows
are never gated. Now a failed smoke test puts the previous local success
back, publish state included (a shared-table row is never copied in this
way), and `register_impl` raises `ValueError` for a `running` or
`provisional` row whose claim is younger than `claimTimeoutSeconds`, and for
the same payload that is awaiting approval or was rejected (also after a
retry cleared the review stamp, through `rejected_digests`). A different
payload still replaces the row and clears its review. Catalogs gain
`get_local()`, which never falls through to the shared table.

### Library approve and reject require the reviewed digest (2026-12-10)

The 2026-12-07 pin was opt-in: `catalog.approve(key, reviewer)` with no
`expected_digest` still signed off whatever payload sat on the row by then,
on SQLite, Delta and the write-back wrapper. `expected_digest` is now a
required keyword on `approve` and `reject`, and an empty one raises
`ValueError`. Breaking for key-only callers: pass `payload_digest(row)` of the
row you reviewed. The CLI's `--approve`/`--reject` without `--digest` pin the
row they resolve, so a payload swapped in after that is still refused.
### A shared-table row cannot claim it needs no review (2026-12-10)

`requireApproval` exempts rewrites with origin `human` or `bytecode`, and the
write-back read trusted the origin stored on the shared-table row, then copied
it into the local catalog. Anyone who could append to the shared table could
write `origin='human'` and have an unreviewed rewrite served under
`requireApproval=all`. A remote row with an exempt origin is now read as
`writeback:human` (or `writeback:bytecode`): it is served only once reviewed
or when no trigger applies, and the backfilled copy keeps that origin. Rows
registered or translated locally stay exempt.
### A rewrite rejected here stays rejected after a retry (2026-12-10)

With a write-back table, a reader's rejection of a shared rewrite held only
while its local row still carried that candidate and its review stamp. Once
the cooldown let the UDF retry, a failed retry wrote its own candidate over
the rejected one, and a passing retry cleared the stamp, so the next lookup
served the rejected payload from the shared table again. `reject()` now also
records the rejected payload's digest in a local `rejected_digests` column
that retries leave alone, and the shared-table fallthrough refuses any row
whose payload digest is in it.
### A reclaimed worker attempt can no longer overwrite the next one (2026-12-10)

`mark_success`, `mark_failed` and `promote_success` matched on `udf_key`
alone, and `reclaim_stale` never stopped the attempt it reclaimed. So a late
attempt could fail another worker's published success, put its payload on
the other worker's row, or promote a payload it never smoke-tested.
`claim()` now stamps a `claim_token` on the row and returns it (`None` when
not claimed); the worker's writes require it, and reclaiming, failing,
parking or promoting the row clears it. `promote_success` returns whether it
promoted, and an attempt that was superseded neither publishes the row nor
logs success. Calls without a token (`register_impl`) behave as before. A provisional SQLite row
also restarts its claim clock, as Delta rows already did, so the smoke test
is not reclaimed the moment verification ends.
### Built-in examples mix NULLs and pair integer edges (2026-12-10)

Verification accepted `_udf_param_1 <= _udf_param_0 AND _udf_param_0 <=
_udf_param_1 + _udf_param_2` for `tpcds_in_quarter`, which is wrong twice: on
`moy=0, start_moy=1, span=NULL` SQL's `false AND NULL` is `false` where Python
returns `None`, and `start_moy + span` overflows bigint where Python's int does
not. No built-in example reached either case: a row had one non-NULL param or
none NULL, and the type's min and max sat last in each param's list, past the
160-row cap for three bigints. Each param now also gets three rows with it
`NULL` beside the first value combos of the others, ahead of the full combos,
and the integer edges come first. Combos with fewer than two values (they
repeat a one-param example) no longer spend the cap.

### ANSI mode is required, not just recommended (2026-12-10)

`enable()` used to warn and carry on when `spark.sql.ansi.enabled` was off.
Rewrites are generated and verified under ANSI semantics, so it now raises
`AnsiModeRequired` (a `RuntimeError`) before registering anything, and so does
`register_impl()`. The standalone worker and `prefill` exit with status 2 on a
non-ANSI session. If ANSI is switched off after `enable()`, the hook declines
(UDFs stay Python), the worker leaves rows `pending` without spending a retry,
and `hypothesis_check` fails closed. An unreadable conf counts as off.

### `verification_retries` next to `attempt_count` (2026-12-09)

`attempt_count` mixed every worker claim: declines, CLI crashes and rewrites
that failed verification all looked the same. The new `verification_retries`
counts only attempts where the AI answered and verification rejected the
rewrite (a rewrite that fails to compile is not counted: the compile error
cannot be told apart from a missing javac). Shown in `approve --list`, the UI row page, `/api/rows` and the
generated `docs/EXAMPLES_TRANSPILED.md` (after its next regeneration).
SQLite column added by migration; Delta accepts and ignores it; the
write-back table does not carry it. Not done: a counter for performance
regressions (`regress.py` stays report-only).

### Annotate the format of a string parameter (2026-12-09)

`python -m ai_udf_transpile.annotate set <key-prefix> <index> json|query` stores
a format per UDF and string parameter in the SQLite catalog (`list` and
`clear` too). The worker and `register_impl` pass it to verification as
`string_formats`, so a UDF with no samples still gets valid JSON or query
strings drawn. The Delta catalog refuses annotations.

### Opt-in minimum of real string comparisons (2026-12-09)

Verification passed a string UDF once Python succeeded on any one row, even an
all-`NULL` row, and a row where Python raises is never compared. New
`minStringEvidence` (default 0, off) fails a string parameter compared on
fewer than N rows where both sides returned a value and that parameter was
not `NULL`. A real mismatch is still reported first.

### Random string draws follow the sampled format (2026-12-09)

Random text makes a JSON or query-string parser raise, and a row where Python
raises is never compared, so a wrong rewrite verified on same-shape samples.
When every sampled value of a string parameter is a JSON object or a
`k=v&k=v` string, Hypothesis now draws that parameter as documents of the
format: known keys present or missing, values of an observed type or any JSON
value, extra, prefixed and repeated keys. On by default
(`structuredStrings`, `structured_strings=`). `string_formats={index: "json"}`
names a format without samples.

### Approve the tests, per project; annotations; review files; a UI (2026-12-08)

Approval now says "these tests are sufficient" rather than "this rewrite is
fine", so the backend can keep iterating on code a reviewer already covered.
A decision is an append-only record (project, reviewer, reason, scope, the
test digest of code + annotations + tolerance) and the gate serves a row only
if the newest decision in the current project approves its current tests.
The same code approved in another project is a signal, not an approval.
`--scope code` keeps the old exact-payload sign-off. Input annotations (JSON
fields, date patterns, numbers, enums, pinned examples) drive Hypothesis and
reach the prompt. `python -m ai_udf_transpile.export` writes a per-project
review file to check in; new confs `project` and `reviewFiles` select the
project and import those files at `enable()`. SQLite and write-back
(Iceberg/Parquet) store it all; Delta is browse only. New Django review UI in
`ui/` (separate package, Django 5.2 LTS, optional Postgres for its own
users). Not done: a Postgres catalog, a REST catalog, per-project cache rows
(see BASIC_UI.md).

### Approval is pinned to the payload reviewed (2026-12-07)

`approve`/`reject` took a `udf_key` alone, so a worker rewriting a parked row
between the reviewer reading it and answering got the new payload approved
unseen. Both now take `expected_digest` (`catalog.payload_digest(row)`, a
SHA-256 of the UDF, its rewrite and tolerance), checked inside `BEGIN IMMEDIATE`
on SQLite and pinned on the payload columns on Delta. The interactive review
loop passes it every time; `approve --digest` does it for scripted review.

### Opt-in cluster-safe sampling transport (2026-12-03)

Real-row sampling has executors write sample rows straight into the driver's
SQLite file, so on YARN, Kubernetes and standalone every write fails silently
and string UDFs verify against NULL-only inputs. New opt-in conf
`spark.sql.experimental.aiUdfTranspile.sampling.accumulator=true` ships the
rows to the driver in a Spark accumulator (deduped, capped at 64); a flusher
thread writes them to SQLite and `samples_for` flushes first. That wrapper
also accepts keyword arguments and stops after a per-process quota. Default
stays the direct write: with the accumulator, early-stopping jobs (`show()`,
`limit()`) sample nothing because updates ride task completion. Not done:
Spark Connect (no Python accumulators).

### CI stays on its Spark master pin; Rust target vs `branch-4.x` (2026-11-17)

The ported move of CI's Spark pin to the `branch-4.x` tip is reverted.
`branch-4.x`'s `sql/core` ships `arrow-c-data`, whose unshaded
`org.apache.arrow.c` classes shadow the ones the pinned Comet's native UDF
path calls with its shaded allocator: every Rust UDF failed with
`NoSuchMethodError` on `ArrowArrayStream.allocateNew` (the SQL and Java targets
were fine). The README's Rust section records the conflict; the Spark and Comet
pins have to move together. `setup_spark.sh --spark branch-4.x` still works for
the SQL/Java benchmarks.

The Comet job's other failure, also red on main (the test JVM dying with
`SIGILL` in `libcomet.so`, then hundreds of `ConnectionRefusedError`s), was the
CI cache: Comet's `make release` compiles with `-Ctarget-cpu=native`, and the
cached build was restored onto runners whose CPUs lack an instruction the build
runner had. `setup_comet.sh --target-cpu CPU` builds the same two steps for a
portable target; CI uses `x86-64-v2` under a new cache key.

### Every target filled separately; no more `*_java` / `*_rust` twin UDFs (2026-11-17)

The bench, demos and tests used to reach the Java and Rust arms through
renamed copies of a UDF (`plus_one_java`, `backwards_rust`, ...): same body,
different def name, so a different catalog key that the fake backend mapped
to another rewrite kind. A real backend never honored that mapping, and the
copies showed up in the docs as UDFs of their own. They are gone:

- `bench_micro.py` times one function per row and fills each AI kind in its
  own catalog with `targets` pinned to that kind (`--targets all`, the
  default, or any list of `catalyst,java_udf,rust`). A kind the backend
  cannot produce leaves its arm empty with the reason, and the run still
  writes its CSVs before exiting 1 (`--allow-missing-arms` to exit 0). The
  CSV schema is unchanged; the timing CSV's `kind` column now names the
  kind (`catalyst`, `java_udf`, `rust`).
- `fill_targets.py --target all` runs every kind, each in its own process.
- The fake backend keeps per-kind fixtures and answers with the most
  preferred kind the job accepts, declining when it has none.
- `dump_results.py` attaches a micro-bench number to a catalog row only for
  the kind that row was served as.
- Docs: the Rust target is marked as a preview that is not ready for real
  use, at the top of the README and in its own section; the `targets` conf
  is documented as what it is (the kinds a backend may answer with; one kind
  pins it).

### Rust target docs: distribution and maturity (2026-11-16)

Docs only. The Rust target is now flagged as very new (local masters only
so far). The README and `rustc.py` spell out why `addFile` / `spark.files`
does not distribute the library: Comet takes an absolute path, and those
land in a per-executor temp directory. On a cluster, use a shared mount for
`rust.buildDir` plus `rust.sharedBuildDir=true`.

### Benchmarks: run against the 4.3 release or a branch-4.x build (2026-11-16)

`examples/setup_spark.sh --spark 4.3|branch-4.x|REF` fetches the Spark to
benchmark against: a release is the Apache binary tarball (sha512-checked,
cached), a git ref is a shallow clone built like CI and rebuilt only when
the ref moves. `run_demos.sh --spark SPEC` runs it first, records what ran
in a `spark.txt` beside the CSVs, and `--graph-dir` keeps per-bench PNGs out
of `docs/`, so a 4.3 run and a branch-4.x run sit side by side.
`setup_comet.sh` now accepts a binary release (no `pom.xml`) by reading
the version from `jars/spark-core_*.jar`.

### Verification: narrow-int and decimal inputs, gate tests, docs (2026-11-16)

**Correct rewrites of `int` / `smallint` / `tinyint` / `decimal` UDFs no
longer fail verification.** The Hypothesis gate drew int32 values for
`smallint`/`tinyint` columns, ran the int64 built-ins (2^31, 2^53, ...)
against `int` columns, and built `decimal` columns as `bigint`. Spark
refused those rows, which read as "sql raised" while Python returned, so
`CAST(x AS BIGINT) + 1` for an `int` input was rejected. Draws and
built-ins now stay inside each column's range, each narrow type's own
min/max are added as built-ins (where `int + 1` or `tinyint * tinyint`
overflows under ANSI), and decimals are drawn exactly at `(p, s)` with
built-in halves and extremes. Return-range checks cover the narrow ints and
decimal precision too.

New tests check the gate itself: `tests/test_property_inputs.py`
property-tests the generators (this caught `st.decimals` drawing `-1E20`
for `decimal(38,18)` by rounding in the 28-digit default context), and
`tests/test_property_mutants.py` asserts that each correct rewrite
verifies and each mutant is killed by a deterministic example. How
verification works, and its blind spots:
[docs/PROPERTY_TESTING.md](docs/PROPERTY_TESTING.md).

### Real-row sampling is now opt-in (2026-11-16)

`spark.sql.experimental.aiUdfTranspile.sampling` now defaults to `false`.
Sampling copies real UDF arguments into the SQLite catalog file, which is
the wrong default for columns holding personal or secret data, and it
records nothing in cluster mode with a driver-local catalog path anyway.
Set it to `true` to get the old behaviour; the README has a new
"Real-row sampling" section on what it captures and when it works.

The approval CLI (`python -m ai_udf_transpile.approve`) now says when a
parked rewrite with string, map, timestamp or array inputs has no sampled
rows: a count in a banner at the start of `--list`, `--browse` and the
interactive review, and a `!! NO REAL INPUT ROWS SAMPLED` note on each
such row saying how to turn sampling on. Previously only string inputs got
a one-line note.

### Prefill: extract UDFs from scripts into the catalog (2026-11-13)

`python -m ai_udf_transpile.prefill PATH...` parses (never imports) Python
files, finds `@udf` defs, `udf(fn, returnType)` calls and
`spark.udf.register(...)`, rebuilds the exact key the runtime hook will
compute, and runs each UDF through the worker's path (lookup, backend,
Hypothesis, reconstruction smoke test, write-back), flushing the write-back
table at the end regardless of `writebackThreshold`. A `prefill_files`
table tracks path + SHA-256 so unchanged files are not re-read and
identical content under a new path is deduped; a file is complete only
once every UDF in it has settled. Anything whose runtime key cannot be
proven statically is skipped with a reason. `--dry-run` lists what it
would key; `--queue-only` leaves pending rows for a worker.

**`@udf`-decorated functions now transpile.** The decorator line was part
of the keyed source and `udf` counted as a non-stdlib capture, so every
decorated UDF declined. PySpark's own `udf` decorator (resolved, not
matched by name) is now dropped before keying; undecorated keys are
unchanged.

### Rust target: Comet native UDFs, opt-in (2026-11-12)

A new rewrite kind, `rust`, for Apache DataFusion Comet 1.2+'s experimental
native UDFs (`comet-udf-sdk` / `CometNativeUDF`). Turn it on with
`spark.sql.experimental.aiUdfTranspile.targets=catalyst,java_udf,rust` in a
session where Comet is live. SQL is still the first choice; Rust is offered
before Java for UDFs with no SQL form.

**The model writes one row function**, `pub fn udf(Option<..>, ..) ->
Result<Option<..>, String>`, with the signature fixed by the UDF's declared
types. `ai_udf_transpile/rustc.py` generates the Arrow glue, builds a cdylib
with cargo against the Comet SDK of the session's jar (or `$COMET_HOME`),
caches it by content, and registers it. Verification runs the built library
through Comet on the same Hypothesis inputs as the other targets. A scan
refuses `unsafe`, FFI, filesystem/process/network/env access, include
macros, `#[path]`, and `use` aliases that hide those.

**A stack overflow aborts the process** (the driver, in local mode), so the
scan also refuses whatever can overflow the stack. That covers recursion by
name through helpers, methods, paths, aliases and function values; trait
impls, `dyn` and `std::any`; recursive types; and more than 256 KB of
arrays. Three adversarial rounds shaped those rules. A bypass counted only
if rustc compiled it and the binary really overflowed its stack: 6, then 4,
then 35 variants of 3 more shapes, all now tests in `tests/test_rust_target.py`.
59 realistic non-recursive rewrites written by the attackers pass, except
methods named after a std method they call on a parameter (`fn parse`
calling `p.parse()`), which the error message asks the model to rename.

**Verification has a deadline** (`verifyQueryTimeoutSeconds`, 300): a
Java or Rust candidate whose loop never ends fails verification instead of
hanging the worker. The task thread cannot be stopped mid-row, so in local
mode it keeps one core busy (native batches run in one partition so it is
one).

**Numbers.** From `examples/demo_rust_udf.py` (2M rows, native range, Comet
1.2.0): `collatz_steps` 20.5x and `is_prime` 16.8x over the interpreted UDF,
both served as Rust. `longest_digit_run` was answered as SQL. The catalog
bench (smaller cached samples) measures the same two Rust rewrites at 4.1x
and 3.6x. In the micro bench every `*_rust` twin was answered as SQL
(`reverse`, `levenshtein`, ...), so those rows time SQL, not Rust.

**Not fail-open.** Spark cannot evaluate a Comet native UDF: a query whose
operator Comet does not take fails instead of falling back to Python. That
includes a Rust UDF beside a still-interpreted Python UDF in the same
`select`, scans over `createDataFrame`/`spark.range`/cached frames without
the matching Comet conversion confs, and a global sort keyed on the call.
A session that cannot run Rust gets a separate `+no-rust` cache row with its
own SQL/Java rewrite instead of a Rust one it would fail on. Atomic types
only; `local` masters only unless `rust.sharedBuildDir` says the build
directory is cluster-visible. See the README's Rust target section.

### Manual approval for hard-to-verify rewrites (2026-11-12)

`spark.sql.experimental.aiUdfTranspile.requireApproval` (default `none`)
parks AI rewrites in a new `awaiting_approval` status after they pass
Hypothesis and the reconstruction smoke test, so a person signs off before
they are served or written back. Gate everything (`all`) or only the cases
Hypothesis is weakest on: `string` / `struct` / `map` / `array` / `binary` /
`timestamp` types, `network` (the UDF imports or calls a network client),
or `hard` (`string,struct,map,array,network`). Human (`register_impl`) and
`bytecode` rows are exempt.

`python -m ai_udf_transpile.approve` walks the queue, showing the Python,
the rewrite, the flags it tripped and sampled inputs, and prompts
`[y/n/skip]`; `--browse` is the same view read-only, and `--list` /
`--approve` / `--reject` script it. `reviewed_by` / `reviewed_at` are
recorded on the row (SQLite, Delta, and the write-back table) and cleared
whenever the payload changes. Lookups enforce the policy too: unreviewed
successes it covers park on their next lookup, and an unreviewed shared
write-back row is copied locally for review instead of served.

### Real pipeline UDFs, and when a faithful rewrite is a regression (2026-11-11)

Seven scalar text UDFs from Fight Health Insurance's training-data pipeline
(verdict parsing, entity cleanup, the findings regex extractors, the regex PII
scrubber) joined the benches: ported self-contained into
`ai_udf_transpile/backends/fhi_udfs.py`, timed by
`examples/bench_fhi_udfs.py` (`examples/run_demos.sh --bench-fhi`).

**The finding.** Every one got a rewrite that passed the Hypothesis gate on
the first attempt, and most of those rewrites were slower than the Python
they replaced. The slowdown is per-row, not fixed overhead: it held from
100k to 50M rows (0.4x for `fhi_clean_health_history` at 10M and at 50M).
A rewrite removes one thing for certain, the trip to the Python worker
(about 0.2 us/row here); a faithful rewrite of `str.strip()`,
`splitlines()` or Python's unicode `\s`/`\d`/`\b` that spells them out as
`java.util.regex` classes and lookarounds costs more than that per regex
evaluation.

**Both rewrites are kept.** Each function has two pinned, faithful rewrites
(`ai_udf_transpile/backends/fhi_rewrites.py`, `resources/fhi/`): `naive` is
verbatim what the backend served on its first verified attempt, `tuned` is
hand-written from what the naive one cost. The bench times python, naive,
tuned and (with `--ai`) whatever the backend serves today, each over a
column Spark must treat as nullable and one it can prove non-null.

Speedup vs the interpreted Python UDF, nullable column (`naive` on a
non-null column in brackets where it differs):

| Function | naive (AI, old prompt) | AI, new prompt | tuned (hand) |
|---|---|---|---|
| `fhi_verdict_has_legal_check` | 0.5x | 2.2x (Java loop) | 7.2x (Java loop) |
| `fhi_parse_verdict` | not served (lambda) | 20.0x (Java loop) | 8.5x (Java loop) |
| `fhi_clean_health_history` | 0.3x (0.7x) | 1.7x (`btrim`) | 1.8x (`btrim`) |
| `fhi_treatment_from_findings` | 0.9x | 1.5x (Java, ASCII path) | 1.4x (SQL, ASCII guard) |
| `fhi_diagnosis_from_findings` | 2.5x | 2.3x (same shape) | -- |
| `fhi_normalize_entity_text` | 0.8x | 6.3x (Java, keyword prefilter) | 0.9x (SQL, ASCII guard) |
| `fhi_deidentify_text` | 0.4x | 0.8x (Java, ASCII path) | 0.8x (Java, ASCII path) |

2M rows (500k for treatment/normalize, 200k for the scrubber), cached
inputs, noop sink. Between runs the AI column moved by up to 2x for the
fastest rewrites (the legal check measured 3.9x-4.1x in two earlier runs),
so read the signs and the orders of magnitude, not the decimals. Five of the
seven naive rewrites are slower than Python; with the new prompt, six of
seven AI rewrites are faster.

What the tuned rewrites change, each measured on its own first:

- `clean_health_history`: `btrim(x, <Python's 29 whitespace code points>)`
  instead of a regex strip, and no leading `CASE WHEN x IS NULL THEN NULL`.
  That guard is the only WHEN condition Spark always evaluates, so
  subexpression elimination shares nothing after it and all three repeated
  strips run. On a non-nullable column the optimizer deletes the guard and
  the naive rewrite improves from 0.3x to 0.7x by itself. The same guard in
  front of the `btrim` shape takes it from 1.8x to 1.0x on a nullable column
  and costs nothing on a non-null one. **That is what strong typing
  (provably non-null inputs) buys: it undoes the guard. It does nothing for
  a rewrite written without one, and nothing about the regex**, which is
  where the rest of the cost was (the naive rewrite is still 0.7x
  non-null).
- `verdict_has_legal_check`, `parse_verdict`: a Java UDF walking the lines
  with plain loops instead of regexes over the whole text.
  `parse_verdict`'s naive SQL needs `transform`/`filter` lambdas, which Spark
  4.3 never serves (see Fixed).
- `treatment_from_findings`, `normalize_entity_text`: the naive expression
  twice, behind `length(x) = octet_length(x)`. On pure-ASCII text Java's
  cheap classes mean what Python's mean, so that arm drops the spelled-out
  unicode classes.
- `deidentify_text`: the same split inside the Java UDF.
- `diagnosis_from_findings`: no tuned variant; two simple patterns already
  win.

### Prompt: "Faster than the Python, or it is not a rewrite" (2026-11-11)

`ai_udf_transpile/resources/prompt.md` gained a section on speed, written
from the measurements above:

- never turn a `str` method into a regex (`strip()` is `btrim` with
  Python's whitespace set, spelled out in the prompt);
- no leading `IS NULL` guard; put a reused subexpression in the first WHEN;
- line- and character-level logic belongs in a Java UDF with plain loops;
- avoid `->` lambdas (Spark will not serve them);
- an ASCII fast path, but only when the Python makes five or more `re`
  calls per row. The first wording had no threshold, and the backend built
  an `instr`/`lower` fast path around `diagnosis_from_findings`'s two simple
  patterns, taking it from 2.2x to 1.5x; with the threshold it writes the
  plain `regexp_extract` shape again (2.3x-2.7x across runs).

A Java trap was added too: a `java.util.regex` lookbehind over a character
class steps back one UTF-16 unit (see Fixed).

Before and after, same backend: the `naive` and `AI, new prompt` columns
above. The backend now picks a Java line loop for the two verdict
functions, `btrim` for the strip, and for `normalize_entity_text` a Java UDF
that runs each lead-in regex only when its keyword occurs in the
lowercased text (0.8x to 6.3x).

The new rewrites agree with python on all 311 hand-built adversarial inputs
(`tests/fhi_adversarial.py`), including the supplementary-plane cases. The scrubber is still slower than CPython's
`re`; nothing yet stops a verified-but-slower rewrite from being served.

### Added (2026-11-11)

- `ai_udf_transpile/regress.py`: a static, report-only guess at whether a
  rewrite will be slower than the Python, from the two texts alone
  (`ok` / `at-risk` / `likely-regression` / `not-served`). It counts regex
  calls in the Python (loops over literal pattern tuples multiply) and regex
  evaluations in the rewrite (WHEN/THEN copies counted separately), and
  flags regex introduced where the Python used C string methods, a
  regex-dominated body with spelled-out unicode classes or lookarounds, a
  leading null guard in front of repeated work, and lambdas.
  `bench_fhi_udfs.py` prints the guess beside every measured ratio. On the
  13 pinned FHI rewrites every `likely-regression` measured slower and every
  `ok` measured faster; none of the 48 documented examples in
  `docs/EXAMPLES_TRANSPILED.md` is flagged as a likely regression. One machine, one corpus: treat
  `at-risk` as "measure before serving".
- `tests/fhi_adversarial.py`: hand-built inputs aimed at where a rewrite and
  Python part ways (unicode whitespace and line breaks, non-ASCII digits and
  case partners, supplementary-plane characters, two verdict words on a
  line). The gate generates strings of at most 16 characters and cannot hold
  most of them.

### Fixed (2026-11-11)

- **Java rewrites with the same class name ran each other's code.** Every
  jar a session registers shares one classloader, so two different rewrites
  declaring `ai_udf.FhiDeidentifyText` (retry attempts, a re-verify after
  the UDF changed, two functions with the same name) all ran whichever was
  loaded first, in verification as well as serving. `compile_java` now
  compiles under the declared name plus a hash of the source
  (`javac.unique_class_name`) and returns that name; the catalog stores it,
  and the serve path registers what it compiled. Rows stored before this
  keep their jar and name. Found because the bench's pinned naive scrubber
  measured exactly as fast as the AI's.
- **A verified rewrite Spark will not serve was reported as transpiled.**
  Spark 4.3 drops a transpiled expression that contains a
  higher-order-function lambda and plans the Python UDF instead, silently;
  `udf.transpiled` stays truthy. `bench_fhi_udfs.py` and `bench_catalog.py`
  check the physical plan before timing and report such a row as Python.
- **Supplementary-plane characters broke `\b` emulation.** A
  `java.util.regex` lookbehind over a class without supplementary characters
  reads one UTF-16 unit. `(?<![\p{L}\p{N}_])` after U+1D400 sees a lone
  surrogate, so the tuned `parse_verdict` flipped verdicts, and the
  scrubber's faithful pattern set left `SSN 123-45-678𝟗` (U+1D7D7)
  unredacted. Both tuned rewrites now use `[...]{1,2}`. The naive exhibits
  keep the bug verbatim, pinned in `tests/test_fhi_udfs.py`. Known, not
  fixed: 622 CJK Extension I letters (U+2EBF0..U+2EE5D) are word characters
  to Python 3.13 (Unicode 15.1) and unassigned to JDK 21 (Unicode 15.0), so
  boundaries next to them follow the JVM.
- **Forbidden-API scan gaps.** SQL `try_reflect(...)` (reflect with the
  exception swallowed, present in Spark 4.3) passed the `reflect` ban; Java
  `System.getenv`/`getProperty`, `java.nio.file`, `java.nio.channels`,
  `javax.net`, `ClassLoader` and the `getDeclared*` reflection spellings
  passed the `java.io`/`java.net` ban. It is still a denylist.
- `bench_fhi_udfs.py`: a 4g driver heap (the cached letter frame OOMed the
  1g default), a catalog wait scoped to this session's Spark version, a
  `string_gate` of `cached` when a rewrite was reused rather than verified;
  `bench_graph_aggregate.py` routes kind-labeled rows to the AI arms;
  `dump_results.py` keeps the catalog bench's Comet number when the FHI CSV
  takes over a function's line.
