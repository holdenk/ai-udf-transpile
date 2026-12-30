# AI UDF transpile

Partial, non-blocking Python UDF transpilation for Apache Spark. Spark's
built-in Catalyst transpiler covers simple functions; this plugin asks an
agent (CoCo / Pi / Claude / Codex / Cursor; a deterministic fake backend
stands in for tests only) to rewrite the rest into Catalyst SQL or a Java UDF,
then Hypothesis-checks the rewrite against the original Python before it is served.
Two more targets are previews, off by default and not ready for real use:
a native Rust UDF run by DataFusion Comet ([Rust target](#rust-target-comet-native-udfs-preview-not-ready))
and a CUDA kernel inside a Java UDF under Spark RAPIDS
([GPU kernel target](#gpu-kernel-target-spark-rapids)).

Queries never wait on the agent. A miss inserts a `pending` catalog row and
Spark keeps the interpreted Python UDF. A background worker (inline driver
thread by default, or `python -m ai_udf_transpile.worker`) fills the cache.

Targets **classic Spark 4.3+**: the 4.3 release, `branch-4.x`, or master
(the `AbstractTranspiler` hook first shipped in 4.3.0). Connect is not
supported. This is experimental.

**Requires ANSI mode** (`spark.sql.ansi.enabled=true`, Spark 4's default).
Every rewrite is written and verified against ANSI semantics, where integer
overflow, invalid casts and divide-by-zero raise; with ANSI off Spark returns
`NULL` or wraps instead, so a verified rewrite would no longer match the Python
UDF it replaces. The plugin refuses to run without it:

- `enable()` and `register_impl()` raise `AnsiModeRequired` (a
  `RuntimeError`) and leave the session untouched.
- `python -m ai_udf_transpile.worker` and `python -m ai_udf_transpile.prefill`
  exit with status 2 if the session they get has ANSI off.
- A session that turns ANSI off after `enable()` keeps its Python UDFs: the
  hook declines, the inline worker stops claiming rows (they stay `pending`,
  with no retry spent), and verification fails closed.

## Don't use this code (yet)

A working experiment, not a dependency:

- **The hook itself is brand new.** First released in Spark 4.3.0;
  `branch-4.x` and master carry fixes and wider static coverage. Spark's
  ANSI path skips array-return UDFs before the `ai` transpiler ever runs
  (SPARK-55206).
- **Verification is value-equality, not proof.** Hypothesis samples inputs
  and compares outputs at a tolerance; a wrong-but-lucky rewrite can pass.
  The vacuous-pass traps (python raises on every example, SQL returns
  anything) are closed, but "verified" means "matched every sampled input",
  not "faithful". Generated strings are the weakest evidence: random text
  rarely looks like the date, JSON, or number a column really holds. So
  UDFs with string inputs are refused (the Python UDF runs) unless
  `spark.sql.experimental.aiUdfTranspile.partyOnStrings` is on; then they
  are verified on random text, built-in adversarial strings (`1_000`,
  `nan`, `ß`, ...), and, with [real-row sampling](#real-row-sampling)
  (off by default), rows your job actually saw. When those rows are JSON
  or query strings, Hypothesis draws more documents with the same keys.
  What is generated, how rows are judged, and how the gate itself is
  tested: [docs/PROPERTY_TESTING.md](docs/PROPERTY_TESTING.md). And for
  service-calling UDFs the gate is only as
  strong as the verification env: with the service unreachable, a
  NULL-guarded function (return None on NULL, call the service otherwise)
  supplies the one successful python eval the vacuous-pass guard needs,
  and every service-calling row is a python-raise + sql-value allowance --
  so a hallucinated rewrite of `kms_encrypt` verifies in an env without
  AWS credentials. Verification cannot refute a service it cannot reach;
  do not serve rewrites of service-calling UDFs from such an env, or set
  `requireApproval=network` so a person signs them off first (see
  [Manual approval](#manual-approval)).
- **Generated code runs in your driver.** The rewrite is SQL you execute
  and, for java UDFs, javac output loaded into the session. The CLI
  backends write into a sandbox directory — that is a work dir, not a
  security boundary. Same trust hole in the shared write-back table:
  anyone who can append to it runs SQL and Java in every reader's driver.
- **The Rust target is not ready.** It landed on 2026-11-12 on top of a
  Comet API that is itself experimental upstream, and has only run on local
  masters, never on a cluster. It is also the one place this plugin is not
  fail-open: a Rust rewrite runs only inside Comet's native execution, so a
  query whose operator Comet does not take fails instead of falling back to
  Python -- including any query that puts a Rust-served UDF beside a
  still-interpreted Python UDF. Off by default; leave it off for anything you
  care about, and read [Rust target](#rust-target-comet-native-udfs-preview-not-ready)
  before turning it on.
- **The GPU kernel target has never met a GPU.** `gpu_kernel` (CUDA behind
  a Spark RAPIDS `RapidsUDF`, off by default) is built and tested up to the
  point where a kernel would execute; see
  [GPU kernel target](#gpu-kernel-target-spark-rapids).
- **Benchmarks are honest but narrow.** Single node, one AI backend, five
  functions, min of 3. The graph below is that run, not a promise about
  your cluster.
- **Fail-open everywhere (except Rust and ANSI).** A misconfigured catalog or
  unreachable backend never breaks UDF definition — which also means
  misconfiguration is silent. The exception at setup: `enable()` raises on a
  session with ANSI mode off (see above).

## Install

```bash
pip install -e ".[dev]"
export SPARK_HOME=/path/to/spark-4.3+     # a 4.3 release, or a package-only build of branch-4.x / master
export PYTHONPATH="$SPARK_HOME/python:$(ls $SPARK_HOME/python/lib/py4j-*-src.zip | head -n1)"
```

`examples/setup_spark.sh` fetches either flavor and writes those exports
for you: a release is the Apache binary tarball (sha512-checked, cached
under `~/.cache/ai_udf_transpile/spark`), a git ref is a shallow clone built
the way CI builds it, and only rebuilt when the ref moves:

```bash
examples/setup_spark.sh --spark 4.3 --write-env-file .spark-env && source .spark-env
```

```bash
examples/setup_spark.sh --spark branch-4.x --write-env-file .spark-env && source .spark-env
```

CI still builds Spark from a pinned `apache/spark` master SHA
(`SPARK_REF` in `.github/workflows/ci.yml`) with `-DskipTests`, not
`branch-4.x`: see the Rust target's Arrow caveat below.

## Usage

```python
from pyspark.sql import SparkSession
from ai_udf_transpile import enable, register_impl

spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.ansi.enabled", "true")  # required: enable() raises without it
spark.conf.set("spark.sql.execution.pythonUDF.arrow.enabled", "false")  # see below
enable(spark, backend="coco")  # or pi / claude / codex / cursor / auto

from pyspark.sql.functions import udf
from pyspark.sql.types import LongType


def plus_one(x: int) -> int:
    return x + 1


f = udf(plus_one, LongType())  # first call: Python path; worker may fill cache
```

Spark 4.3 turns `spark.sql.execution.pythonUDF.arrow.enabled` on by default.
With pandas and pyarrow installed, a plain `udf()` is then an Arrow UDF,
which Spark never offers to transpilers. Turn it off as above, or pass
`udf(..., useArrow=False)` to the UDFs to transpile. `enable()` only warns,
because the setting changes type coercion for every UDF in the session.

A UDF whose behaviour depends on more than its source and simple constants
stays in Python: bound methods, functions that rebind a name outside themselves
(`global`, `nonlocal`), and captures other than literals, tuples of literals and stdlib modules (an enum
member or a NumPy scalar is not a literal).

Types must be known: every public parameter needs a recognized annotation
(`int` / `float` / `str` / `bool` / `bytes` / `datetime`, or `list[...]` /
`dict[...]` for array/map inputs) and `udf(..., returnType)` must be an
atomic Spark type. `numeric`, `bool`, and `binary` inputs engage by
default. `string` inputs engage only with
`spark.sql.experimental.aiUdfTranspile.partyOnStrings=true` (off by
default). `timestamp`, `map`, and `array` inputs engage only when
`spark.sql.experimental.aiUdfTranspile.inputCategories` opts in. Untyped
UDFs are ignored by this plugin (Spark's built-in `catalyst` transpiler
may still try them).

Human-provided rewrite (skips the agent):

```python
register_impl(
    spark,
    plus_one,
    kind="catalyst",
    catalyst_sql="_udf_param_0 + 1",
    return_type=LongType(),
)
```

Standalone worker when `inlineWorker` is false:

```bash
python -m ai_udf_transpile.worker --sqlite-path /tmp/ai_udf_transpile.sqlite --backend coco
```

`@udf` / `@udf(LongType())` / `@F.udf("bigint")` decorated functions are
keyed without the decorator line (only when it resolves to PySpark's own
`udf`), so they cache exactly like `udf(plus_one, LongType())`.

## Pre-filling the catalog from scripts

`python -m ai_udf_transpile.prefill` is the one-off version of the worker:
point it at job scripts (or a directory of them) and it extracts every UDF
from the source, keys it the way the runtime hook will, and runs it through
the same backend → Hypothesis → reconstruction path, writing to the same
SQLite catalog and (optionally) the shared Iceberg write-back table. Files
are parsed, never imported.

```bash
python -m ai_udf_transpile.prefill jobs/ \
    --sqlite-path /tmp/ai_udf_transpile.sqlite --backend coco \
    --writeback-table polaris.db.ai_udf_writeback --writeback-format iceberg \
    --conf spark.sql.catalog.polaris=org.apache.iceberg.spark.SparkCatalog \
    --conf spark.sql.catalog.polaris.type=rest \
    --conf spark.sql.catalog.polaris.uri=https://polaris.example.com/api/catalog

python -m ai_udf_transpile.prefill jobs/ --dry-run   # list what it would key; no Spark
```

It recognizes `@udf(...)` defs, `udf(fn, returnType)` / `F.udf(f=fn, ...)`
calls, and `spark.udf.register("name", fn, returnType)`, with the same
gates as the runtime (annotated params, atomic return type,
`inputCategories`, `partyOnStrings` for string inputs). Anything whose runtime key it cannot prove statically
is skipped with a reason (`-v` lists them): lambdas, functions imported
from another module, closures over locals, non-literal or non-stdlib
captures, names rebound at module level, Arrow or nondeterministic UDFs.

Two levels of "already done":

- **Files**: a `prefill_files` table in the same SQLite file tracks path +
  SHA-256 (+ Spark version + extractor version). A file whose bytes match
  a completed scan is not re-read, and identical content under another
  path is not re-processed. A file only counts as complete once every UDF
  in it has settled (verified, or failed for a non-transient reason), so
  a run interrupted by a rate limit picks up where it stopped. `--rescan`
  ignores the tracker.
- **UDFs**: each key goes through `catalog.lookup` first, so a verified row
  (local, or in the write-back table) is a hit and costs no backend call;
  failed rows honor `failCooldownSeconds` / `maxRetries` like everywhere else.

Staged successes are flushed to the write-back table at the end of the run
regardless of `writebackThreshold`. `--queue-only` just inserts pending rows
for a standalone worker to drain. Keys include the Spark version and the
`ast.unparse` canonical source, so pre-fill with the same Spark build and
Python minor version the jobs run on.

## Backends: the six paths

Three deterministic static paths, no AI anywhere, then the AI paths:

| path | what it is | where |
|---|---|---|
| built-in static | Spark's own AST transpiler (`pyTranspilers=catalyst`) | Spark itself |
| bytecode → SQL | the supported bytecode subset lowered to Catalyst SQL | `backend=bytecode` |
| bytecode eval | the same subset, interpreted inside a Java UDF (`BytecodeEval`) | `backends/bytecode_eval.py` (bench/experimental; not served by the plugin) |

The bytecode backend is held to the same standard of correctness as the
built-in transpiler: `tests/test_static_parity.py` runs both against
Python over a corpus of the shared subset (arithmetic, comparisons,
and/or/not, branches, chained compares, string concat) with NULLs and
negatives in the grid. The parity suite also caught and fixed Python
truthiness: SQL `NOT NULL` is NULL but `not None` is `True`, so jump
conditions and `not` operands are emitted with explicit truthiness SQL.

`ai_udf_transpile.backends.bytecode_eval.emit_java_eval(func)` emits a
self-contained Java UDF source for a function's bytecode: opcode pairs as
data plus a fixed Java interpreter pasted in as a nested class
(`javac.compile_java` turns it into the jar). Integral math is Java
long, `%` is Python's floor remainder, `==`/`!=` are Python equality
(null-safe, long-vs-double exact past 2^53).

The main show is AI transpile. What the model sees is
`spark.sql.experimental.aiUdfTranspile.aiRepresentation`:
`source` (default; `udf.py`, the AST path), `bytecode` (CPython `dis`
output instead of the source), or `source+bytecode` (both). The fake
backend declines in `bytecode` mode because it recognizes fixtures by
source — an honest stand-in for "the model only has the bytecode".

## Backend fallback chain (ensemble)

`backend=ensemble` is a fallback chain: each configured sub-backend gets the
UDF until one produces a rewrite; a decline or a transient error (auth, rate
limit, crash) falls through to the next, and later sub-backends never run
once one answers. Default chain `coco,claude` -- CoCo answers, Claude picks
up the rows CoCo cannot. Configure it with
`spark.sql.experimental.aiUdfTranspile.ensembleBackends`:

```python
spark.conf.set("spark.sql.experimental.aiUdfTranspile.ensembleBackends", "claude,codex")
enable(spark, backend="ensemble")
```

The winner's model is stamped `<sub-backend>/<model>`, so catalog rows and
`docs/EXAMPLES_TRANSPILED.md` say which sub-backend actually served the
rewrite. All sub-backends declined => a decline (24h cooldown, as before);
no candidate and any sub-backend errored => a retryable error, so a dead
CLI does not become a decline or a permanently cached failure.

**Choose best by benchmark.** `ai_udf_transpile.benchmark.choose_best`
runs each candidate SQL on a sample DataFrame and returns the fastest
(rows/sec, min of N rounds, noop sink):

```python
from ai_udf_transpile.benchmark import choose_best

best = choose_best(spark, candidates, input_df, cols=["x"], rounds=3)
# best.backend, best.model, best.sql, best.rows_per_second
```

**Per-model success rates.** `ai_udf_transpile.model_stats.collect_stats`
queries the catalog for per-(backend, model) success/failed/pending counts
so you can see which models to prioritize:

```python
from ai_udf_transpile.model_stats import collect_stats, format_stats_table

# SQLite catalog only -- this reaches into the cache table directly.
stats = collect_stats(catalog)
print(format_stats_table(stats))
# backend      model                     succ  fail other total   rate
# --------------------------------------------------------------------
# claude       claude-sonnet                3     1     0     4 75.0%
# codex        codex-1                      2     2     0     4 50.0%
```

`examples/demo_multi_model.py` runs a set of UDFs through every available
backend, shows agreement/divergence, the success-rate table, and picks the
fastest rewrite by benchmark. One backend by default; `--all` for every
AI CLI on PATH.

## Rust target: Comet native UDFs (preview, not ready)

> **Not ready for real use.** This target landed on 2026-11-12, on top of a
> Comet API that is itself experimental upstream. It has been run on local
> masters and in CI, never on a real cluster, and serving it on one needs a
> shared mount (below). Unlike every other target it is not fail-open: a plan
> Comet does not take fails the query. Expect breaking changes, and keep it
> off for anything you care about. The SQL and Java targets are the supported
> path; everything below is for people who want to try the preview.

[Apache DataFusion Comet](https://datafusion.apache.org/comet/) 1.2+ can load
a scalar UDF written in Rust from a shared library and run it inside its
native pipeline, on Arrow arrays, with no JVM or Python hop per row
([Custom Rust UDFs](https://datafusion.apache.org/comet/user-guide/latest/rust_udfs.html);
experimental upstream). With the `rust` target on, a UDF that has no SQL form
is rewritten to Rust instead of a Java UDF:

```python
spark = (
    SparkSession.builder.config("spark.jars", comet_jar)
    .config("spark.plugins", "org.apache.spark.CometPlugin")
    .config("spark.comet.enabled", "true")
    .config("spark.comet.shuffle.enabled", "false")  # or Comet's shuffle manager
    .config("spark.memory.offHeap.enabled", "true")
    .config("spark.memory.offHeap.size", "2g")
    .config("spark.sql.ansi.enabled", "true")
    .config("spark.sql.execution.pythonUDF.arrow.enabled", "false")
    .getOrCreate()
)
enable(spark, backend="claude")
spark.conf.set("spark.sql.experimental.aiUdfTranspile.targets", "catalyst,java_udf,rust")
```

SQL is still the first choice (Comet runs Catalyst expressions natively
anyway, and SQL survives a fallback to Spark); Rust is second, Java third.

**A rewrite is one row function, not a Comet UDF.** The model writes

```rust
pub fn udf(n: Option<i64>) -> Result<Option<i64>, String> {
    // i128: 3n + 1 can leave i64 on the way to a result that fits.
    let mut n = match n {
        Some(v) if v >= 1 => v as i128,
        _ => return Ok(None),
    };
    let mut steps: i64 = 0;
    while n != 1 {
        n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
        steps += 1;
    }
    Ok(Some(steps))
}
```

with the exact signature dictated by the UDF's declared types (`None` is
NULL, `Err` fails the query like a Python raise). `ai_udf_transpile/rustc.py`
generates the Arrow glue around it — downcasts, the row loop, the output
builder, the exported name — so a model never touches the arrow-rs API and a
wrong type is a compile error rather than a truncation. The glue is compiled
with `#[forbid(unsafe_code)]` on the model's module and overflow checks on
(Python ints do not wrap: an overflow is a query error, never a wrong value).
The same differential gate as the other targets then runs the built library
through Comet on Hypothesis inputs before anything is served.
`register_impl(spark, f, kind="rust", impl_source=...)` takes a hand-written
row function through the same path.

**What it needs.**

- `cargo` on the driver (`rust.cargo`), and network access to crates.io for
  the first build.
- The `comet-udf-sdk` of the Comet you run — its ABI is experimental and
  checked when the library loads. Resolved from `rust.cometSdk` (a Comet
  checkout, the crate directory, or a TOML inline table), else `$COMET_HOME`
  (what `examples/setup_comet.sh` exports), else the jar's own release tag or
  commit fetched from GitHub by cargo.
- Libraries are built into a content-addressed cache (`rust.buildDir`,
  default `~/.cache/ai_udf_transpile/rust`). The first build against an SDK
  compiles arrow (about two minutes); each UDF after that takes about a
  second. Only source is stored in the catalog — a `.so` is platform- and
  SDK-specific — so a row from the shared write-back table is built locally,
  in the background, and served from the next definition on.

All under `spark.sql.experimental.aiUdfTranspile.`:

| conf | default | |
|---|---|---|
| `targets` | `catalyst,java_udf` | rewrite kinds a backend may answer with; add `rust` to opt in. One kind pins it: the backend is asked for, and the worker accepts, only that kind (how the bench fills each arm) |
| `rust.cometSdk` | empty | Comet checkout, SDK crate directory, or TOML inline table; empty = `$COMET_HOME`, else the jar's tag/commit |
| `rust.buildDir` | `~/.cache/ai_udf_transpile/rust` | build and library cache. A local SDK is keyed by the bytes of the files in its crate, except `target/` and hidden (`.`) files and directories; after changing any input its build reads that this leaves out (those, files outside the crate, environment variables), clear this directory |
| `rust.cargo` | `cargo` | the cargo binary |
| `rust.buildTimeoutSeconds` | `900` | per cargo invocation |
| `rust.sharedBuildDir` | `false` | `true` = `rust.buildDir` is the same path on every executor; serve on non-local masters |
| `verifyQueryTimeoutSeconds` | `300` | each verification query is cancelled after this; a Java/Rust candidate that never terminates fails verification (its task thread keeps a core busy in local mode) |

**The one place this plugin is not fail-open.** Spark cannot evaluate a Comet
native UDF. Where Comet does not take the operator holding the call, the
query fails with `CometUdfNotEvaluatedException` instead of falling back to
Python. That is why the target is opt-in, and why a Rust rewrite is only
requested, verified and served while Comet is live in the session. It does
not make it safe on every plan. A served Rust UDF fails:

- **beside an interpreted Python UDF** — in the same `select`, or reading
  one's output. Spark evaluates Python UDFs in their own node under the
  projection, and Comet does not take a projection above it. "One UDF
  rewritten, another still pending or declined" is this plugin's normal
  state, so this is the common case, not a corner: turn the target on for
  pipelines whose UDFs are all rewritten, not for a mixed one;
- over a DataFrame built from local rows or an RDD (`createDataFrame`), unless
  `spark.comet.convert.rdd.enabled=true`;
- over `spark.range`, unless `spark.comet.exec.range.enabled=true` (or
  `spark.comet.convert.range.enabled=true`);
- over a `.cache()`d DataFrame, unless `spark.comet.exec.inMemoryCache.enabled=true`
  (or `spark.comet.convert.inMemoryCache.enabled=true`);
- over `VALUES` / local relations (the optimizer evaluates those eagerly),
  in a filter on partition columns, and as the sort key of a global sort
  (`orderBy(f(x))`; select it as a column and sort on that instead);
- in any operator Comet declines for another reason (an unsupported
  expression beside the call, a source Comet does not scan natively).

Parquet scans, and the projections and filters above them, are the plans it
is for. Check `EXPLAIN` for `CometProject` before trusting a pipeline to it.
An upstream fix would be a native UDF call that carries a Spark-evaluable
fallback; until then this target trades the plugin's safety for speed.

**Other limits.**

- Spark builds that ship `arrow-c-data` (`branch-4.x` as of 2026-11) break it
  with the Comet we pin: Spark's unshaded `org.apache.arrow.c` classes shadow
  the ones Comet's native UDF path calls with its shaded allocator, and every
  Rust UDF fails with `NoSuchMethodError` on `ArrowArrayStream.allocateNew`.
  The SQL and Java targets are unaffected. Use the CI-pinned master build, or
  a Comet built against that Spark.
- Atomic inputs and outputs only: `bigint`, `int`, `smallint`, `tinyint`,
  `double`, `float`, `boolean`, `string`, `binary`. No arrays, maps,
  timestamps or decimals yet.
- `local` masters only, unless `rust.sharedBuildDir=true` promises that
  `rust.buildDir` is the same path on every executor. Comet registers the
  library by absolute path and does not distribute it, and `--files` /
  `spark.files` / `SparkContext.addFile` do not help on their own: they land
  in a per-executor temp directory, not at the driver's path (upstream:
  "The library must already be present on every executor, at the same
  absolute path given to `register`"). Comet also accepts a bare library
  name resolved through `LD_LIBRARY_PATH`, but this plugin builds libraries
  at runtime and the loader path is fixed when the executor starts, so that
  is no route either. On a cluster,
  point `rust.buildDir` at a mount every node sees at the same path (NFS,
  EFS, a shared volume in Kubernetes) and set `rust.sharedBuildDir=true`.
  Without that the guard simply never offers Rust there; nothing breaks.
  *Future:* most clusters have HDFS, not NFS. Comet resolves the path on
  each executor, so shipping the `.so` with `addFile` and registering a
  relative `./lib….so` path may work without a shared mount
  ([#16](https://github.com/holdenk/ai-udf-transpile/issues/16)).
- A session that cannot run a cached Rust row (no Comet, `rust` not in its
  targets, a non-local master) looks it up again under a `+no-rust` twin
  key, which the worker fills with a SQL or Java rewrite only. Until that
  twin is verified the UDF runs as interpreted Python there.
- Generated native code runs in the driver and every executor. The source
  scan (no `unsafe`, `extern`, `std::fs`/`process`/`net`/`env`/`io`,
  `include!`, `#[path]`, ...) and the `unsafe` lint are a denylist, not a
  sandbox — the Java target's caveat, with native code's blast radius.
- No recursion: a stack overflow aborts the process (the driver, in local
  mode) instead of failing the query. The check is by name, so any mention
  of a function inside something it can reach from itself is refused, a
  same-named local included. Trait impls, `dyn`, `std::any`, and types,
  statics and consts that hold a function are refused too, since they can
  call a function without naming it, and so are recursive types (dropping a
  long `Option<Box<Node>>` chain recurses in std's drop glue). An adversarial pass (bypasses
  confirmed by compiling them with rustc and overflowing the stack) shaped
  the current rules, and its cases are tests in
  `tests/test_rust_target.py`. That catches accidental recursion; it is not
  a proof against a rewrite written to evade it.
- Functions must be pure: Comet plans every native UDF as immutable.

`examples/demo_rust_udf.py` runs the whole path on three loop-shaped UDFs and
prints the rewrite the model wrote, the plan, and the throughput against the
interpreted UDF. One run of it (4 cores, `local[*]`, 2M rows from a native
range, noop sink, min of 3; Spark 4.3.0, Comet 1.2.0, `backend=claude`) —
a data point, not a promise:

| UDF | served as | python rows/s | rewrite rows/s | speedup |
|---|---|---|---|---|
| `collatz_steps` | rust | 324,418 | 6,655,398 | 20.5x |
| `is_prime` | rust | 767,327 | 12,894,005 | 16.8x |
| `longest_digit_run` | catalyst (the model found a regexp form) | — | — | — |

## GPU kernel target (Spark RAPIDS)

Under Spark RAPIDS a Catalyst rewrite already runs on the GPU. A Java UDF
does not: RAPIDS keeps that projection on the CPU (or, with
`spark.rapids.sql.rowBasedUDF.enabled`, calls it row by row inside the GPU
plan) unless the UDF class also implements `com.nvidia.spark.RapidsUDF`,
whose `evaluateColumnar(int numRows, ColumnVector... args)` RAPIDS calls
from `GpuProject` with cudf columns. That is the documented way to put your
own GPU code in a RAPIDS plan: a UDF, not a plan node.

`gpu_kernel` uses it. The model writes the Java UDF as before (`OUT.java`)
and, next to it, the same function as one CUDA device function (`OUT.cu`):

```cpp
__device__ inline void udf(int32_t* out, int64_t x) {
  uint64_t v = static_cast<uint64_t>(x) & 0xFFFFFFFFull;
  int32_t n = 0;
  while (v) { n += static_cast<int32_t>(v & 1); v >>= 1; }
  *out = n;
}
```

The plugin generates a second class around the two: `call` delegates to the
Java UDF, `evaluateColumnar` hands the CUDA source to libcudf's JIT
(`ColumnView.transform`). Nothing native is built here; libcudf compiles the
kernel on the executor the first time it runs.

```python
spark.conf.set("spark.sql.experimental.aiUdfTranspile.gpuKernel", "true")  # default false
enable(spark, backend="coco")
```

The kernel is offered to the model only when the conf is on, the session has
`spark.plugins=com.nvidia.spark.SQLPlugin`, and the signature fits (below).
A human can register one with
`register_impl(..., kind="gpu_kernel", impl_source=java, impl_class=..., impl_entry=cuda)`.

**Two legs.** The Java class is verified first, exactly as a `java_udf`.
The wrapper is then registered in a sibling session (`newSession`, so no
conf on the user's session moves), the physical plan is checked for
`gpu_<name>(` -- how RAPIDS prints a `RapidsUDF` expression; a CPU fallback
or a row UDF inside a GPU plan prints differently -- and Hypothesis runs
again through that plan. The row is stored as `gpu_kernel` only if all of
that passes. No RAPIDS, conf off, unsupported signature, a kernel that does
not compile, a CPU plan, or a mismatch: the kernel is dropped with a warning
and the row is the plain `java_udf`. A `gpu_kernel` row read by a session
without RAPIDS serves its Java class.

**What fits today.** cudf's Java `transform` is one column in, INT32 out,
NULL in gives NULL out. So: exactly one fixed-width parameter
(`boolean`/`tinyint`/`smallint`/`int`/`bigint`/`float`/`double`), a return
of `int`, `bigint`, or `boolean` (the INT32 is widened or cast, so a
`bigint` result has to fit in 32 bits -- `x + 1` does not qualify, a
popcount does), and no kernel that returns NULL for a real input or a value
for NULL. libcudf's C++ `cudf::transform` already takes many columns, any
fixed-width or string output, and null-aware kernels; the Java binding
(`ColumnViewJni.cpp`) hardcodes the narrow case. Widening that binding
upstream is the unlock, and `rapids.stock_abi` is the one place here that
would change.

**Not run on hardware.** No GPU was available where this was written.
Covered without one: the wrapper compiles with `-Xlint:all -Werror` against
the cudf 26.10.0 Java sources and `RapidsUDF`
(`AI_UDF_TRANSPILE_TEST_RAPIDS_CLASSPATH` runs that test), and on a CPU
session with stub RAPIDS classes the build, merged jar, sibling session,
registration, row path, plan probe, both verification legs, catalog row,
and serving all run for real. Not covered: the kernel executing, libcudf's
JIT accepting the source, and RAPIDS planning the wrapper onto the GPU.
`tests/test_gpu_kernel_spark.py::test_on_gpu_kernel_is_verified_and_served`
is that acceptance test; it skips unless the session runs RAPIDS:

```bash
AI_UDF_TRANSPILE_TEST_GPU_JAR=/path/to/rapids-4-spark.jar pytest tests/test_gpu_kernel_spark.py -k on_gpu
```

Getting there needs a RAPIDS build with a shim for a Spark that has the
transpiler hook (4.3+). As of RAPIDS 26.12-SNAPSHOT the shims stop at 4.2.0
plus a `5.0.0-SNAPSHOT` one, so today that means Spark master with RAPIDS
built from source.

**Trust.** A kernel is native code on your GPU. The scan in
`rapids.kernel_error` pins the one accepted shape (one function, exact
parameter types, no preprocessor, the output only ever written as `*out`)
and is a tripwire, not a sandbox.

## Demos & benchmarks

```bash
examples/run_demos.sh           # quickstart + full demo ($AI_UDF_TRANSPILE_BACKEND, else auto)
examples/run_demos.sh --bench   # + local micro benchmarks
examples/run_demos.sh --live    # + every CLI backend on PATH (cortex/pi/agent/claude/codex)
examples/regen_examples_doc.sh  # every example twice on the AI chain (CoCo, Claude fallback), one cache, then docs/EXAMPLES_TRANSPILED.md
examples/run_demos.sh --bench --transpilation-timing-csv bench_transpilation_timing.csv
examples/run_demos.sh --bench --rust-accel
examples/run_demos.sh --bench-bytecode   # static (AST) vs bytecode->SQL vs Java bytecode eval vs python
examples/run_demos.sh --bench-tpcds     # TPC-DS-inspired UDF patterns vs vanilla SQL
examples/run_demos.sh --bench-fhi       # real pipeline text UDFs (regex, PII scrub) vs their rewrites
examples/setup_comet.sh --write-env-file .comet-env && source .comet-env
python examples/demo_rust_udf.py        # rust target: loop-shaped UDFs rewritten to Rust, run natively by Comet
```

The runner wires up `SPARK_HOME` (default `~/spark`), the py4j zip, and a
matching `PYSPARK_PYTHON` itself. `examples/demo_quickstart.py` is the
60-second version (one Catalyst rewrite, one Java UDF); `examples/demo.py`
is the full tour including the adversarial pack. `examples/demo_transpile_inspect.py`
shows what each UDF was transpiled to (the actual SQL/Java), how many
worker attempts it took, and a multi-agent comparison where several
candidate rewrites for the same UDF are run through Hypothesis to show
which ship and which get rejected. `examples/demo_multi_model.py` runs
UDFs through every available AI backend, shows agreement/divergence across
models, the per-model success-rate table, and picks the fastest rewrite by
benchmark.

`examples/bench_micro.py` times one set of plain Python functions on every
path over 10M cached rows (noop sink, min of 3, plan-checked): regular
Python; transpiled static (Spark's built-in `catalyst` transpiler, which
converts only simple operations like `plus_one`; everything else declines
and gets no static number); and the AI rewrite of the *same* function as
Catalyst SQL, as a Java UDF, and (under Comet) as a Rust UDF. Each AI kind
is filled separately: its own catalog, with the `targets` conf pinned to that
one kind, so the backend is asked only for SQL, then only for Java, then only
for Rust. `--targets all` (the default) runs `catalyst,java_udf`, plus `rust`
when the Comet preset is live; `--targets java_udf` (or any list) runs just
those. A kind the backend cannot produce for a function leaves that arm empty
with the reason printed; the run still finishes and writes its CSVs, then
exits 1 unless `--allow-missing-arms`. The per-kind catalogs sit beside
`$AI_UDF_TRANSPILE_SQLITE` (`<stem>.micro-<kind>.sqlite`), so a rerun is all
cache hits, and never inside the shared examples catalog.

Its CSV is one row per function with per-arm rows/sec, speedup vs regular,
and `transpile_succeeded` booleans for static and each AI kind. A second
transpilation timing CSV (auto-written when `--csv` is set, or explicit via
`--transpilation-timing-csv`) captures the one-time fill cost per kind and
plain-vs-AI UDF lookup/definition costs. `--rust-accel` runs the same bench
with rust acceleration Spark configs enabled (default preset: Comet; add
`--rust-accel-conf key=value` for local overrides), which is what adds the
Rust arm. `bench_catalog.py` times every cached rust row in its Comet session —
the only place one can run — and `run_demos.sh` runs `demo_rust_udf.py`
whenever a Comet jar is configured, so the regenerated
`docs/EXAMPLES_TRANSPILED.md` carries rust rewrites and their numbers. For the Comet preset, set
`AI_UDF_TRANSPILE_COMET_JAR` (or `COMET_JAR`) so the plugin jar is on Spark's
classpath; a missing jar is an error, not silent plain-Spark output.
`examples/setup_comet.sh` can clone/build Comet from source and emit the exports
for your current Spark checkout. Comet's `make release` compiles for the build
machine's own CPU (`-Ctarget-cpu=native`); pass `--target-cpu x86-64-v2` (as CI
does) for a build you cache or copy to other machines, or the JVM can die with
`SIGILL` inside `libcomet.so` on a CPU missing one of those instructions. With `--all-benches`, plain and Comet micro
runs write separate `bench.csv` / `bench_comet.csv` files and separate graphs,
so Comet measurements are never mislabeled as plain Spark.

`examples/bench_tpcds_udfs.py` benchmarks UDF patterns extracted from real
TPC-DS queries (substring comparison from q19, safe ratio from q34, sales
deviation from q53/q89, date-range from q10) plus sample UDFs from
apache/spark's own `test_udf.py` and common real-world patterns (discount,
percentage change, C→F, URL decode).  Three arms per pattern: interpreted
Python UDF, vanilla SQL, and transpiled SQL.  The point: a Python UDF doing
TPC-DS-like work is 5-10x slower than native SQL, and transpilation closes
that gap for the patterns whose faithful rewrite IS the vanilla SQL. The
python-semantics rewrites (spark_substr's clamped slice, spark_str's
'None', spark_eq's NULL-safe `=`) carry guards the naive vanilla expression
lacks, and three UDFBench date parsers are declined outright — no faithful
SQL exists for int() over a free-form prefix.

`examples/bench_fhi_udfs.py` benchmarks UDFs nobody wrote for this plugin:
seven scalar text UDFs from Fight Health Insurance's training-data pipeline
(verdict parsing, entity cleanup, the findings regex extractors, the regex
PII scrubber), ported self-contained into
`ai_udf_transpile/backends/fhi_udfs.py`. Every one is regex or a line loop
over free text, and it is where "verified" and "faster" came apart: all
seven got a rewrite that passed the gate on the first attempt, and five of
those were slower than the interpreted Python (0.3x-0.9x, at 100k rows and
at 50M alike), while a sixth was never served because its SQL used a
lambda. A rewrite faithful to `str.strip()`, `splitlines()` and Python's
unicode `\s`/`\d`/`\b` spells them out as `java.util.regex` classes and
lookarounds, and each regex evaluation costs about as much as the Python
round trip the rewrite saves.

The bench keeps both kinds of rewrite on purpose: per function, the AI's
first verified rewrite (`naive`, the regression exhibit) and a hand-tuned
faithful one (`tuned`), timed next to Python and, with `--ai`, whatever the
backend serves today; each over a nullable and a provably non-null column,
with `ai_udf_transpile.regress`'s static guess printed beside every ratio.
After the prompt gained a section on speed, six of the seven AI rewrites
beat Python. The numbers, what changed and why are in
[CHANGELOG.md](CHANGELOG.md).

```bash
examples/run_demos.sh --bench-fhi                       # or: python examples/bench_fhi_udfs.py
python examples/bench_fhi_udfs.py --ai --only fhi_deidentify_text
```

The perf graphs are generated from that CSV by a CLI tool
(`examples/bench_graph.py`, matplotlib — no AI in the loop, ever). One
command writes the linear chart and a log-scale sibling
(`docs/bench_perf_log.png`):

![throughput by function and arm, linear scale](docs/bench_perf.png)

![throughput by function and arm, log scale](docs/bench_perf_log.png)

Regenerate them the same way the committed PNGs were made — a 10M-row,
min-of-3 local run against a Spark checkout with the transpiler surface
(here `upstream/branch-4.x`; master works too):

```bash
examples/run_demos.sh --bench --csv bench_micro.csv   # or: python examples/bench_micro.py --csv bench_micro.csv
python examples/bench_graph.py bench_micro.csv docs/bench_perf.png
```

To compare the released 4.3 against the tip of `branch-4.x` (where static
coverage moves first), pass `--spark` to `run_demos.sh`. It runs
`setup_spark.sh` first, and each run gets its own directory: the aggregate
graph rolls up one directory, `--graph-dir` keeps the per-bench PNGs out of
`docs/`, and a `spark.txt` beside the CSVs records the release, or the ref
and SHA, that produced them. Catalog rows are keyed on `spark.version`, so
the two runs can share one `AI_UDF_TRANSPILE_SQLITE` without serving each
other's rewrites.

```bash
examples/run_demos.sh --spark 4.3 --all-benches --csv questionable_benchmark_results/spark-4.3/micro.csv --graph-dir questionable_benchmark_results/spark-4.3
```

```bash
examples/run_demos.sh --spark branch-4.x --all-benches --csv questionable_benchmark_results/branch-4.x/micro.csv --graph-dir questionable_benchmark_results/branch-4.x
```

A released Spark has no `pom.xml`; `setup_comet.sh` reads the version and
Scala binary from its `jars/spark-core_*.jar` instead, so `--rust-accel`
works against either flavor.

The static-path benches get the same graphs — `bench_graph.py` sniffs the
CSV schema, so the `bench_bytecode_vs_static.py` table (python, built-in
static, bytecode→SQL, Java bytecode eval) plots straight into
`docs/bench_bytecode.png` + `_log`:

![static bytecode paths, throughput by function and arm, linear scale](docs/bench_bytecode.png)

![static bytecode paths, throughput by function and arm, log scale](docs/bench_bytecode_log.png)

```bash
python examples/bench_bytecode_vs_static.py --csv bench_bytecode_vs_static.csv
python examples/bench_graph.py bench_bytecode_vs_static.csv docs/bench_bytecode.png
```

`examples/bench_catalog.py` benchmarks every cached UDF on every executable
rewrite arm: built-in static, bytecode→SQL, bytecode Java eval, and the cached
AI Catalyst/Java result (plus Comet when configured). Later benchmark CSVs are
merged per arm, so deeper micro/TPC-DS runs do not discard the other paths.

`examples/bench_graph_aggregate.py` rolls every benchmark CSV in a
directory into one per-path speedup chart (medians marked, fallback rows
excluded as declines), and `examples/dump_results.py` writes a markdown
dump of what every transpiler did to every UDF the examples put in the
cache — conversions and declines side by side, with the backend and model
that made each AI row. `examples/regen_examples_doc.sh` fills that cache
from the AI chain (every example, twice: miss, then hit; CoCo answers,
Claude picks up what CoCo cannot), runs all benchmarks, and attaches every
transpiled arm's rate in [docs/EXAMPLES_TRANSPILED.md](docs/EXAMPLES_TRANSPILED.md).
(Its Comet speedups divide by Python timed on a non-Parquet frame; a new run
times both on the same Parquet frame, so the two are not comparable.)
The examples and benchmarks refuse the fake backend; raw runs live
under `questionable_benchmark_results/`.

`examples/regen_targets_doc.sh` writes the same document with every UDF's
SQL, Java and Rust rewrites side by side. Like the micro bench it asks for
each kind separately: `examples/fill_targets.py --target KIND` (or
`--target all`, each kind in its own process; Rust only with a Comet jar)
copies every UDF source into a per-kind catalog with `targets` pinned to that
kind, so one kind can be accepted while another is rejected, with the reason.

`backend=auto` picks the first available backend from
`spark.sql.experimental.aiUdfTranspile.autoBackendPriority`
(default: `coco,pi,claude,codex,cursor`). Override binaries with
`spark.sql.experimental.aiUdfTranspile.binary.<name>` and models with
`spark.sql.experimental.aiUdfTranspile.model.<name>`, where `<name>` is one of
`coco`, `pi`, `claude`, `codex`, or `cursor`.

## Catalog

Default catalog is **SQLite** (real `UPDATE` CAS; claims, cooldowns, and
samples stay local by design). The shared path is **write-back to an
Iceberg table served by Apache Polaris or any other Iceberg REST
catalog**: configure that catalog in Spark, set
`spark.sql.experimental.aiUdfTranspile.writebackTable` to the
fully-qualified table (e.g. `polaris.db.ai_udf_writeback`) plus
`writebackFormat=iceberg` (Iceberg runtime on the classpath; `parquet`
works where no catalog is available) and optional `writebackThreshold`,
default 32. Verified successes stage in SQLite, then append to the shared
table once the threshold accumulates. Lookups fall through to the table,
so a fresh process (new SQLite file) is served verified rewrites without
running a backend. Write-back is append-only (reads dedupe by latest
`updated_at`), carries successes only, and is fail-open: a misconfigured
or unreachable catalog never breaks UDFs. `catalog=delta` (Delta Lake
on the classpath) still exists but is no longer the shared story.
Trust caveat: a served row is served as-is (no re-verification), so anyone
who can append to that table can run SQL and Java in every reader's driver.

Failed rewrites cool down for 24h (`failCooldownSeconds`) and stop retrying
after `maxRetries` (default 3). Transient `BackendError` failures (CLI crashes,
timeouts, rate limits) instead retry immediately during that initial burst and
become eligible again after each cooldown; they are never cached permanently.

Two counters per row say what the tries were. `attempt_count` is how many
times a worker claimed the row (it is what `maxRetries` checks).
`verification_retries` is how many of those got an AI rewrite back that
verification rejected (Hypothesis, the static checks, or the reconstruction
smoke test); declines, backend errors, a rewrite that does not compile and a
human payload failing re-verification are not counted. Both show
in `approve --list`, the UI row page and `/api/rows`, and in
`docs/EXAMPLES_TRANSPILED.md` (the next regeneration; the checked-in copy
predates the second counter). `verification_retries` is local to the
catalog that ran the worker (the shared write-back table carries successes
only) and restarts with the budget when annotations change.

## Real-row sampling

Off by default. Hypothesis is weakest on string, map, timestamp and array
inputs: random text rarely looks like the JSON, date or code a column
really holds, so a wrong rewrite can "match" because both sides raise or
return NULL on every generated value. Sampling feeds real rows to
verification instead:

```python
spark.conf.set("spark.sql.experimental.aiUdfTranspile.sampling", "true")
spark.conf.set("spark.sql.experimental.aiUdfTranspile.maxSamples", "8")  # per UDF, per executor process
```

With it on, a cache miss on a UDF with a string, map, timestamp or array
input wraps the UDF's function before PySpark pickles it. The first
`maxSamples` calls per executor process with at least one non-NULL
argument are written to the SQLite catalog's `samples` table (newest 64
per UDF kept). The UDF's results are unchanged and a failed write is
ignored. The worker then runs every stored row as an explicit Hypothesis
example, and the approval CLI shows a few of them to the reviewer.

Why it is opt-in:

- **It copies production values into the catalog file.** Arguments are
  stored as JSON in plain SQLite, readable by anyone who can read the
  file, and shown by `python -m ai_udf_transpile.approve`. Do not turn it
  on for columns holding secrets or personal data unless the catalog file
  is protected like the data.
- **SQLite catalog only.** `catalog=delta` never samples.
- **By default it only works where executors can write the catalog path**
  (local mode, or a shared filesystem); on a cluster with a driver-local
  path it silently records nothing. It adds a function wrapper and a few
  SQLite writes on the first calls in each executor process.

### Cluster-safe transport (opt-in)

```python
spark.conf.set("spark.sql.experimental.aiUdfTranspile.sampling.accumulator", "true")
```

Rows go to the driver in a Spark accumulator and the driver writes the
SQLite file, so a driver-local path works on YARN, Kubernetes and
standalone. Classic PySpark only (Spark Connect has no Python
accumulators). The wrapper needs only pyspark on the executors, accepts
keyword arguments, and stops after a per-process quota of `maxSamples`
distinct rows or `maxSamples * 50` calls (about 130 ns/row afterwards).

It is opt-in because rows ride task completion: a job that stops early
(`show()`, `limit()`, `take()`, `first()`) kills the Python worker before it
reports, so that run samples nothing; the next full run does. The default
transport has no such gap in local mode.

Sampling captures rows from the first run after the cache miss, which is
also when the rewrite is queued. With the inline worker, verification can
start before any rows land; run the UDF once more (or use a standalone
worker) if you want the first verification to see them.

## Annotating string formats

When every sampled value of a string parameter is a JSON object or a
`k=v&k=v` query string, verification draws that parameter in the same
format. With no samples (or samples of one odd shape), name the format
yourself in the SQLite catalog:

```
python -m ai_udf_transpile.annotate --sqlite-path /tmp/ai_udf_transpile.sqlite list
python -m ai_udf_transpile.annotate --sqlite-path ... set 3fa2c1 0 json    # key prefix, parameter index, json|query
python -m ai_udf_transpile.annotate --sqlite-path ... clear 3fa2c1 0
```

An annotation wins over detection and applies the next time the UDF is
verified; it does not requeue a rewrite that is already served. SQLite and
write-back catalogs store these string-format annotations; `catalog=delta` refuses them.

## Manual approval

Hypothesis is weakest exactly where UDFs get interesting: string columns
that secretly hold dates or JSON, nested struct/map/array values, and UDFs
that call a service the verifier cannot reach. For those you can require a
person to sign off before a rewrite is served:

```python
spark.conf.set("spark.sql.experimental.aiUdfTranspile.requireApproval", "hard")
```

| value | gates |
|---|---|
| `none` (default) | nothing |
| `all` | every AI rewrite |
| `string`, `struct`, `map`, `array`, `binary`, `timestamp` | rewrites whose input or return type contains that type (comma-separate several) |
| `network` | UDFs whose source imports or calls a network client (`boto3`, `requests`, `socket`, `urllib`, `httpx`, DB/Kafka clients, ...; a denylist in `ai_udf_transpile/approval.py`) |
| `hard` | `string,struct,map,array,network` |

A gated rewrite still goes through every automated check (Hypothesis,
reconstruction smoke test); passing them parks it in `awaiting_approval`
instead of `success`, so Spark keeps running the Python UDF and nothing is
written back. Review the queue with:

```bash
python -m ai_udf_transpile.approve --sqlite-path /tmp/ai_udf_transpile.sqlite          # interactive
python -m ai_udf_transpile.approve --sqlite-path ... --browse   # interactive, read-only
python -m ai_udf_transpile.approve --sqlite-path ... --list
python -m ai_udf_transpile.approve --sqlite-path ... --approve 3fa2c1 --reviewer alice  # key prefixes ok
python -m ai_udf_transpile.approve --sqlite-path ... --reject 3fa2c1 --reason "drops the tz"
```

The interactive loop shows each UDF's Python source, the SQL or Java
rewrite, the backend/model, which flags it tripped, and a few of the real
input rows it was checked against, then prompts `[y/n/skip]`: `y`
approves, `n` rejects (with an optional reason), `skip` or Enter leaves it
for later, `q` stops. When a rewrite with string, map, timestamp or
array inputs has no sampled rows, the script says so in a banner at the
start and a `!! NO REAL INPUT ROWS SAMPLED` note on that row: it was
checked only on built-in and generated values. Rows are sampled only when a
UDF has no catalog row yet, so to check it against real ones: reject it,
delete its row from the catalog, turn on
[real-row sampling](#real-row-sampling) and run the UDF again. `--browse` is
the same view without the decisions: page through with Enter/`n`, `p`, a row number, or `q`, and nothing in the catalog
changes. The reviewer (`--reviewer`, else `$AI_UDF_TRANSPILE_REVIEWER`, else
`$USER`) and time are recorded with the decision (and, for `--scope code`,
on the row as `reviewed_by`, `reviewed_at`; see
[Approve the tests](#approve-the-tests-not-the-code)).
Approve serves it; reject fails it with the reason (candidate kept), and it
goes back to the backend after the normal cooldown, bounded by
`maxRetries`. Any new payload for a key clears its review.

The policy is checked when a rewrite is served, too: turn `requireApproval`
on and existing unreviewed successes it covers are parked on their next
lookup. With a write-back table, an unreviewed shared row is not served to
a reader that requires approval; it is copied locally as
`awaiting_approval`, and approving it re-publishes it with the sign-off.
Human rewrites (`register_impl`) and the deterministic `bytecode` backend
are never gated. The CLI talks to the SQLite catalog; for `catalog=delta`,
use `catalog.awaiting_approval()`, `catalog.approve(key, reviewer, expected_digest=...)`, and
`catalog.reject(key, reviewer, reason, expected_digest=...)`, or `ai_udf_transpile.approve.review(catalog, reviewer=...)`.

Approving and rejecting are pinned to what the reviewer saw. `--list` and the
interactive view print a `digest` of the UDF and rewrite and the `tests` digest
(the default `--scope tests` takes the `tests` one, `--scope code` the
`digest` one), and the interactive loop pins them for you. The library calls
`approve` and `reject` require the payload digest (a missing or empty
`expected_digest` raises); `--approve`/`--reject` without `--digest` pin the
row the CLI resolves. In scripts:

```bash
# CLI: the 16 characters --list prints; refused if the row changed since
python -m ai_udf_transpile.approve --sqlite-path ... --approve 3fa2c1 --digest <tests>
python -m ai_udf_transpile.approve --sqlite-path ... --reject 3fa2c1 --scope code --digest <digest> --reason "drops the tz"
```

```python
# Python, code scope: the full SHA-256, computed from the row you reviewed (not the CLI prefix)
from ai_udf_transpile.catalog import payload_digest

digest = payload_digest(row)  # row from catalog.awaiting_approval()
catalog.approve(row.udf_key, "alice", expected_digest=digest)
catalog.reject(row.udf_key, "alice", "drops the tz", expected_digest=digest)
```

Code scope refuses (returns `False` / exits 1) a row whose payload changed
after you read it, e.g. a worker re-writing it. Tests scope refuses when the
tests changed, not when the rewrite did: any rewrite that passes approved tests
is served, which is the point. (The interactive loop pins both.) An empty
`--digest` is an error, not "no digest".

### Approve the tests, not the code

By default (`--scope tests`) an approval says "these tests are sufficient
for this UDF in this project": any rewrite that passes them is served without
another review, so the backend can keep iterating. `--scope code` is the
exact-payload sign-off described above. Decisions are append-only records of
who, what, why, and which tests (`test_digest`), per project
(`spark.sql.experimental.aiUdfTranspile.project`, `--project`, or
`$AI_UDF_TRANSPILE_PROJECT`; default `default`). The same code approved in
another project shows up as a signal, never as an approval. The newest
decision in the current project wins, so a reject revokes a served row at its
next lookup.

Annotations tell Hypothesis what a string input really holds -- JSON with
fields present always or sometimes, a date pattern, a number, an enum -- plus
example rows that always run:

```bash
python -m ai_udf_transpile.approve --sqlite-path ... --annotate 3fa2c1 annotations.json
```

Changing them changes the test digest and sends parked rows back through
verification. A reviewer annotation wins over a format set with
`ai_udf_transpile.annotate` or learned from samples (above); those two are
evidence like the samples themselves, so they are not part of the test digest.
A parked row is served at its next lookup once the current project's newest
decision approves its current tests, however that decision arrived (review
file, shared store, another process). To check one project's annotations, approvals, and verified
rewrites in next to the code:

```bash
python -m ai_udf_transpile.export --sqlite-path ... --project etl --output ai_udf_review.json
```

and point `spark.sql.experimental.aiUdfTranspile.reviewFiles` (comma-separated)
at it; `enable()` imports it, and imported rewrites are still verified before
they are served.

A Django review UI (catalog browser, annotate, approve tests, export) lives in
[`ui/`](ui/) as its own package:

```bash
pip install -e ui
cd ui
export AI_UDF_UI_DEBUG=1 AI_UDF_TRANSPILE_SQLITE=/tmp/ai_udf_transpile.sqlite
python manage.py migrate && python manage.py createsuperuser && python manage.py runserver
```

Reviewers are the `reviewers` group. Design, the gate rule, and what is not
done: [BASIC_UI.md](BASIC_UI.md).

## Tests

```bash
pytest -m "not spark" tests/   # no JVM
SPARK_HOME=/path/to/spark-4.3+ pytest tests/   # plus classic SparkSession tests
ruff check . && ruff format --check . && mypy   # lint, format, types (config in pyproject.toml)
```

The Spark tests need Spark 4.3+: a release, or a package-only build of
`branch-4.x` / master (`./build/mvn -DskipTests -Phadoop-3 package -pl sql/core,assembly -am`;
`examples/setup_spark.sh` does either). `mypy` checks the package and the
examples with untyped defs disallowed; the fixture UDFs in `backends/fake.py`
and `backends/fhi_udfs.py` are exempt from the return-type checks, because
their source and annotations are what the catalog keys and Spark read.
`tests/conftest.py` puts `$SPARK_HOME/python` and py4j on `sys.path` and pins
`PYSPARK_PYTHON` to the running interpreter so workers match the driver.

The rust target's JVM-free half (`tests/test_rust_target.py`) builds real
libraries when `cargo` and a Comet checkout are available; running them
needs Comet (`tests/test_rust_udf_comet.py`). Both skip cleanly otherwise:

```bash
export COMET_HOME=/path/to/datafusion-comet            # the checkout the jar was built from
export AI_UDF_TRANSPILE_TEST_COMET_JAR=/path/to/comet-spark-spark4.x_2.13-<version>.jar
pytest tests/test_rust_target.py tests/test_rust_udf_comet.py
```

The verifier is tested too: `tests/test_property_inputs.py` (no JVM)
property-tests its input generators, and `tests/test_property_mutants.py`
checks that each correct rewrite verifies and each plausible wrong one is
rejected by a deterministic example. See
[docs/PROPERTY_TESTING.md](docs/PROPERTY_TESTING.md#how-we-test-the-tester).

CI's pytest uses `backend=fake` with a handful of annotated fixtures
(`plus_one`, `is_none_branch`, `both_positive`, `greet`). Live
CoCo/Cursor/Claude CLIs are not invoked in default GHA, so neither are the
benchmarks.

## References

Prior art, upstream Spark tickets, and the papers this experiment leans
on — Numba, PyPy, Cython, Truffle, and the AST-vs-bytecode question — are
in [REFERENCES.md](REFERENCES.md).
