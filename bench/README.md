# bench/: arm-by-arm benchmark harness

Measures what the transpiler is worth, one UDF at a time: how many Python UDFs each arm can
rewrite (coverage), how much faster the rewrite runs than the Python or Arrow UDF it replaces,
where it is slower, and what the rewrite cost once. It complements the single-script benchmarks in
[`examples/`](../examples) with config-driven runs, a shared timing method and one machine-readable
output format.

## Arms

| Arm | What runs |
| --- | --- |
| `python` | The untouched Python UDF (transpilation off). Baseline for speedups. |
| `arrow` | The same function as an Arrow-optimized UDF (`useArrow=True`). |
| `static` | Spark's built-in Catalyst transpiler only (`pyTranspilers=catalyst`). |
| `bytecode_sql` | The plugin's deterministic bytecode backend, served as Catalyst SQL. |
| `bytecode_eval_java` | The bytecode evaluator emitted as a Java UDF. |
| `ai_sql`, `ai_java` | An AI-written rewrite (Catalyst SQL / Java UDF) **replayed from a catalog**. |
| `ai_rust` | Reserved; recorded as `not_implemented`. |

AI arms never call a model during a run. They read a catalog of already verified rewrites
(`ai.catalog_dir`, one `<kind>.sqlite` per target kind, built with `aibench.fill`), so a run is
repeatable and its cost does not depend on a model service.

UDF types (`run.udf_types`): `plain` (row-at-a-time), `arrow` (Arrow-batched) and `pandas`
(scalar pandas UDF, only for functions that are element-wise on a Series). AI arms skip `pandas`.
Non-plain arms are keyed `<arm>@<type>`.

## Metrics

- **Coverage**: per arm, how many functions were rewritten (`prep` rows with status `ok`) versus
  `declined`, `plan_mismatch` or `error`.
- **Speedup**: net rows/s of an arm over `python` and over `arrow` for the same function and UDF type.
- **Slower than Python**: rewrites whose speedup is below 1. `tools/breakeven.py` flags them.
- **One-time cost**: wall time of the fill that produced the rewrite (`fill-<kind>.jsonl`), plus the
  per-arm `prep_s`, `fill_s` and `lookup_s` of the run.
- **Time payback**: `tools/breakeven.py` turns the fill time and the per-row saving into the number of
  rows, and the Python run time, after which the rewrite has paid for itself.

## Timing method

1. Phase 1 (setup): session start, seeded data generation, cache and materialize. Not timed per arm;
   recorded once as a `setup` row.
2. Phase 2 (prep): UDF definition, catalog lookup or fill, plan build and **plan check**. The executed
   plan must contain the expected node (`BatchEvalPython` / `ArrowEvalPython` for untranspiled UDFs, no
   `EvalPython` for a rewrite); otherwise the arm is `plan_mismatch` and is not timed.
3. Phase 3: `run.warmup` untimed passes over every arm.
4. Phase 4: `run.repeats` timed passes. Each is one `noop` write of the cached input (plus a GC
   before it), arms interleaved round-robin so drift hits all arms alike.

A `baseline` arm (select the first input column) is timed the same way. **Net** seconds are
`raw - median(baseline)` per function; rows/s and speedups use the median net, so scan and write overhead
is not credited to an arm. An arm whose median net is not above zero gets no rate. Executor run and CPU time come from Spark's status store. A run is only
trustworthy if `python -m aibench.verify out/<run>/results.jsonl` passes (every expected cell
present, plans ok, spread reported).

## Run it locally

Needs CPython 3.13 (the bytecode backend declines other versions) and a Spark 4.3+ binary release
(`examples/setup_spark.sh` fetches one). From the repo root:

    python3.13 -m venv .venv-313
    .venv-313/bin/pip install -e . pyarrow "pandas<3" numpy hypothesis matplotlib
    export SPARK_HOME=/path/to/spark-4.3.0-bin-hadoop3
    cd bench
    ../.venv-313/bin/python -m aibench run -c configs/smoke.toml [--set data.rows=2000000]
    ../.venv-313/bin/python -m aibench summarize out/smoke-plus_one/results.jsonl [--plot out.png]

`--set section.key=value` overrides any config key (values are TOML: `--set spark.master="local[4]"`,
`--set run.functions='["plus_one","zfill3"]'`, `--set run.warmup=1`). Defaults and all keys are in
`aibench/config.py`; the config hash is stored with every row. `spark.home` defaults to `$SPARK_HOME`.
The plugin is taken from the repo this directory lives in (`plugin.path`), not from `site-packages`.
If the JVM dies with `UnknownHostException` for your own hostname, point `HOSTALIASES` at a file
containing `<hostname> localhost`.

Configs (`configs/`):

| Config | Purpose |
| --- | --- |
| `smoke.toml` | One function, four non-AI arms, 1M rows, `local[2]`. |
| `micro5-noai.toml` | Five micro functions, all non-AI arms, `local[8]` (set `N` with `--set spark.master`). |
| `micro5-ai-replay.toml` | The same functions with `ai_sql` / `ai_java` replayed from a catalog. |
| `ai-input-target.toml` | AI input x target on the subset in `corpora/e2-subset.txt`. |
| `catalog-coverage.toml` | Every corpus UDF the data generator can feed. |
| `standalone-noai.toml` | Standalone master, separate executor JVMs. |

Functions come from `aibench/functions.py` (the micro set) or the plugin's fixture module
(`@corpus`, or `@file:<path>` with one name per line).

## Replay AI rewrites from a catalog

Filling is the only step that calls a model, and it uses the plugin's own backends (the CLI of the
chosen backend must be installed and logged in):

    ../.venv-313/bin/python -m aibench.fill --repr source --kind catalyst --model <model-id> \
        [--only plus_one zfill3] [--limit 5]
    ../.venv-313/bin/python -m aibench.fill --repr source --kind java_udf  --model <model-id>

This writes `catalogs/source/catalyst.sqlite`, `java_udf.sqlite` and `fill-<kind>.jsonl` (resumable:
settled rows are skipped). Then replay with `-c configs/micro5-ai-replay.toml`. A catalog is keyed
by Spark version; `tools/rekey_catalog.py SRC DST <version>` copies one to another version label
(the copy is marked) for builds such as a `5.0.0-SNAPSHOT` branch. Break-even:

    ../.venv-313/bin/python tools/breakeven.py out/breakeven catalogs out/micro5-ai-replay/results.jsonl

Pass runs that timed the `python` and AI arms together; a fill is paired only with rates measured against
its own `ai.catalog_dir`, per UDF type, and runs under `--min-rows` (default 5M) are ignored as coverage-only.
`aibench.fill --backend` takes `claude`, `codex`, `cursor`, `coco` or `pi` and sets that backend's model/binary conf.

## Standalone mode

`spark.master = "standalone"` runs against `spark.master_url` with `executors` x `executor_cores`
and `executor_memory`. The harness checks that the executors are separate JVMs (distinct parent pids,
none the driver) and aborts otherwise. `scripts/run_standalone.sh configs/standalone-noai.toml`
starts a single-machine master and worker sized from the config, runs it and stops them.
Compare it with a local run by running `aibench summarize` on each `results.jsonl`.

## Other Spark builds and containers

- `scripts/build_spark.sh <ref|pr:N> <name>` builds a Spark distribution from a branch, tag, commit or
  pull request. If the build's `_transpile_from_ast` takes `series_semantics` and the plugin's does not,
  set `--set ai.fork_adapter=true` (see `arms.fork_adapter`); otherwise every UDF silently stays Python.
- `docker/Dockerfile` is the official Apache Spark image plus Python 3.13 and the dependencies.

## Output

`out/<run.name>/results.jsonl`, one JSON object per line, all carrying `env` (host, CPU, cores,
Spark version and release, plugin and framework commits, Python, Java, config hash and the full
config). `kind` says what a row is:

- `setup`: `session_s`, `data_s`, `setup_s`, `prep_total_s`, `partitions` (one-time costs).
- `prep`: per `function` x `arm`: `status` (`ok`, `declined`, `plan_mismatch`, `error`,
  `runtime_error`, `timeout` (`run.timeout_s` exceeded), `skipped`, `not_implemented`), `plan_ok`, `plan_note`, `udf_type`, `prep_s`,
  `fill_s`, `lookup_s`.
- `timed`: per repeat: `seconds` (raw), `baseline_median_s`, `net_seconds` (signed: below zero when a
  repeat beat the baseline), `executor_run_s`, `executor_cpu_s`.

`python -m aibench.status add <run> <state>` keeps a small `out/STATUS.md` table when you run many
configs.

## What is deliberately not here

No result files and no AI catalogs: both depend on the model, the Spark build and the machine, so
generate them yourself. `ai_rust` is not wired.
