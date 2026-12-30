# bench/: sample results

A summary of one set of runs made with this harness. Raw result files and AI catalogs are not
included (see [README.md](README.md)). Treat the numbers as indicative: single runs, one machine.

## How to read this

**Goal.** Spark Python UDFs are slow. Can an AI agent rewrite them into native Catalyst SQL or
Java UDFs after Spark's built-in rules have handled the simple ones?
- Coverage: how many UDFs can each arm rewrite?
- Speed: how much faster is the rewrite than the Python UDF and than the Arrow UDF?
- Payback: after how many rows does the one-time rewrite time pay for itself?
- Scale: do the speedups hold at larger sizes and outside local mode?

**Arms** (names as in the README).
- `python`: untouched Python UDF, the baseline.
- `arrow`: the same function as an Arrow-optimized UDF. Second baseline.
- `static`: Spark's built-in Catalyst transpiler (rules on the Python source, "rules-AST").
- `bytecode_sql`: the plugin's rules run on the UDF bytecode, served as Catalyst SQL.
- `bytecode_eval_java`: the bytecode evaluator emitted as a Java UDF.
- `ai_sql`, `ai_java`: AI-written rewrite as Catalyst SQL or a Java UDF, replayed from a catalog.
- Non-plain UDF types are written `<arm>@<type>`, for example `static@arrow`.

**Two Spark builds.**
- Spark 4.3.0 release: transpiles plain Python UDFs only.
- "Prototype": a Spark build with the open upstream change apache/spark PR #59724, which also
  transpiles Arrow and pandas UDFs (source: holdenk/spark@bff33f95864).

**Environment.**
- One dedicated 32-core x86_64 node, Python 3.13, Java 21.
- Spark `local[8]` unless noted. Also `local[2]`, `local[16]`, and one standalone check
  (4 executors x 6 cores).
- Plugin: commit e834d35e3ca50eda8a5ecc94ef16fefaa03937d8 of this repo.
- AI rewrites: Claude Sonnet 5.5 (Haiku 5.5 in one comparison). Generated once, then replayed
  from a catalog. No model is called during a timed run.
- 10M rows unless stated. 3 warmups, 5 timed repeats.

**Timing method.** Setup is excluded. Each query's no-UDF baseline is subtracted ("net").
Speedup = net rows/s versus the same UDF type's Python run (or versus Arrow where stated).
The TPC-DS and regex sections come from the `examples/` scripts instead: they time the raw `noop`
write (best of the repeats) with no baseline subtracted, so their speedups are raw, not net.

**Noise.** `~` marks a noise-sensitive cell: its net time is below the query baseline. This hits
almost every rewritten `plus_one` cell and every cell in the 100k and 1M-row runs. Per-cell
spread (max-min over median) ranges 0.001-1.231 over all runs, and many cells exceed 0.15.
These runs dropped repeats at or below the baseline before taking medians, which understates fast
rewrites; the harness now keeps them, so do not compare `~` cells with a new run.

## Headline findings

- Rules coverage is narrow, AI coverage is wide. On 58 runnable catalog UDFs (100k rows),
  rules-AST rewrote 10 on 4.3.0 and 17 on the prototype. AI SQL rewrote 48, AI Java 49,
  any AI 52 of 58. Rules plus AI also 52 of 58.
- Where rules apply they win big (10M rows): 6-26x versus plain Python on 4.3.0
  (rules-AST 6.3-24.4x, rules-bytecode 6.6-26.2x). The `plus_one` ratios are `~`.
- Arrow with no rewrite is a modest gain: 1.3-1.9x versus plain Python (`edit_distance` 1.0x).
- Arrow UDFs are not transpiled on 4.3.0. On the prototype, `static@arrow` is 9.2-22.8x versus
  Python and 4.7-9.7x versus Arrow.
- AI versus Arrow on the prototype (SQL / Java, 10M rows): `plus_one` 5.6x / 8.3x (`~`),
  `edit_distance` 14.0x / 18.8x, `zfill3` 3.5x / 4.5x, `backwards` 2.8x / 2.0x.
  The AI declines only `always_decline`, as designed.
- Speed does not always carry to scale. For regex-heavy text UDFs at 50M rows, 10 of 12 naive
  rewrites are slower than Python (0.3-0.8x). Tuned rewrites win up to 10.4x, with 2 of 12
  still at 0.8x. At 100k rows the naive ones looked faster (up to 2.1x).
- Outside local mode (standalone, 4 executors, 10M rows) speedups hold and mostly grow.
  The Python UDF did not scale with the extra executors, so part of the gain is a flat baseline.
- Time payback: median AI fill 7.0 s. Break-even is not reported: see "Time payback".
- Haiku 5.5 matched Sonnet 5.5 on SQL coverage (12/15 each). Java: 14 versus 13 of 15.

## Results by run group

### Micro functions, 5 functions, 10M rows (`micro5-noai.toml`)
4.3.0 with plain UDFs, and the prototype with plain, Arrow and pandas UDFs.
Speedup versus Python.

| Function | Python Mrows/s | Arrow | rules-AST | rules-bytecode | bytecode-eval Java |
|---|---|---|---|---|---|
| plus_one | 19.6 | 1.4x | 28.5x ~ | 21.0x ~ | 5.1x |
| backwards | 11.5 | 1.8x | declined | declined | declined |
| zfill3 | 11.2 | 1.9x | declined | declined | declined |
| edit_distance | 0.87 | 1.0x | declined | declined | declined |
| always_decline | 10.6 | 1.3x | declined | declined | declined |

Prototype, `plus_one`:
- Arrow 2.2x versus plain, pandas 3.3x.
- `static` 22.9x (10.2x versus Arrow) ~.
- `static@arrow` 18.1x (8.1x versus Arrow) ~. `static@pandas` 23.8x ~.
- bytecode-eval Java 7.6x (3.4x versus Arrow).
- Other functions: Arrow 1.0-1.8x, rules decline.

Cells: 90/90 with 12 declines (4.3.0), 100/100 with 23 declines (prototype).

### Rules variants, 5 more functions, 10M rows
Speedup versus plain Python. Last column is versus Arrow in brackets.

| Function | rules-AST (4.3.0) | rules-bytecode (4.3.0) | bytecode-eval Java (4.3.0) | rules-AST (prototype) | `static@arrow` (prototype) |
|---|---|---|---|---|---|
| both_positive | 21.7x ~ | 25.7x ~ | 2.4x | 20.5x ~ | 19.8x (8.7x) ~ |
| greet | 6.3x | 6.6x | 3.7x | 8.1x | 9.2x (4.7x) |
| is_none_branch | declined | 21.9x ~ | 6.3x | 26.0x ~ | 22.8x (9.7x) ~ |
| mod_bucket | 18.6x ~ | 11.3x ~ | 4.7x | 14.9x ~ | 15.9x (8.1x) ~ |
| plus_one | 24.4x ~ | 26.2x ~ | 9.9x | 20.1x ~ | 21.0x (9.0x) ~ |

- Prototype rules-AST covers `is_none_branch`, which 4.3.0 rules-AST declines.
- Arrow with no rewrite: 1.3-1.5x on 4.3.0, 1.9-2.3x versus plain on the prototype run.
- Cells: 145/145 (4.3.0, 11 declines), 180/180 (prototype, 13 declines).
- Highest spreads: 0.37 (4.3.0), 0.56 (prototype).

### Arrow floor: uniform versus realistic data, 100k versus 10M rows (4.3.0)
Arrow no-rewrite speedup versus plain Python. Rules-AST on `plus_one` for reference.
All four runs complete: 85/85 cells, 18 declines.

| Config | Arrow vs Python (range) | edit_distance Arrow | plus_one rules-AST | plus_one rules-bytecode |
|---|---|---|---|---|
| uniform, 100k | 1.2-2.6x | 1.2x | 13.9x ~ | 15.9x ~ |
| realistic, 100k | 1.0-3.2x | 1.0x | 20.4x ~ | 19.8x ~ |
| uniform, 10M | 1.3-1.9x | 1.0x | 34.5x ~ | 22.7x ~ |
| realistic, 10M | 1.0-1.9x | 1.0x | 20.0x ~ | 32.0x ~ |

- Realistic data makes `edit_distance` 2.8x slower in absolute terms at 10M
  (32.7 s versus 11.6 s for Python).
- The 100k Arrow ratios are `~`-prone (net 0.02-0.06 s).

### Parallelism: `local[2]`, `local[8]`, `local[16]`, 10M rows
Python in Mrows/s, other rows are ratios versus Python.

| Metric | local[2] | local[8] | local[16] |
|---|---|---|---|
| plus_one Python Mrows/s | 6.39 | 19.57 | 22.74 |
| edit_distance Python Mrows/s | 0.23 | 0.87 | 1.55 |
| plus_one Arrow vs Python | 1.6x | 1.4x | 1.3x |
| plus_one rules-AST vs Python | 26.5x ~ | 28.5x ~ | 26.0x ~ |
| plus_one rules-bytecode vs Python | 24.9x ~ | 21.0x ~ | 24.7x ~ |

Python and Arrow UDFs scale with cores. The rules speedup stays about 25-28x.
The `local[2]` and `local[16]` runs are 85/85 cells each.

### AI fills (Sonnet 5.5)
188 model calls: 64 per target for source input, 15 per target for bytecode and for
source+bytecode input. "Not eligible" means no catalog row.

| AI input | Target | Calls | Accepted | Failed | Not eligible |
|---|---|---|---|---|---|
| source | SQL (Catalyst) | 64 | 52 / 74 | 12 | 10 |
| source | Java | 64 | 53 / 74 | 11 | 10 |
| bytecode | SQL | 15 | 12 / 15 | 3 | 0 |
| bytecode | Java | 15 | 14 / 15 | 1 | 0 |
| source+bytecode | SQL | 15 | 12 / 15 | 3 | 0 |
| source+bytecode | Java | 15 | 14 / 15 | 1 | 0 |
| Total | | 188 | 157 / 208 | | 20 |

### AI micro, 5 functions, 10M rows (`micro5-ai-replay.toml`)
4.3.0 plain UDFs, and the prototype with plain and Arrow UDFs. Speedup versus Python.
Arrow columns have the speedup versus Arrow in brackets.

| Function | `ai_sql` (4.3.0) | `ai_java` (4.3.0) | `ai_sql@arrow` (prototype) | `ai_java@arrow` (prototype) |
|---|---|---|---|---|
| plus_one | 35.5x ~ | 16.7x ~ | 13.3x (5.6x) ~ | 19.8x (8.3x) ~ |
| backwards | 6.4x | 5.6x | 5.2x (2.8x) | 3.7x (2.0x) |
| zfill3 | 8.0x | 10.0x ~ | 6.7x (3.5x) | 8.5x (4.5x) |
| edit_distance | 13.8x | 19.5x | 14.7x (14.0x) | 19.8x (18.8x) |
| always_decline | declined | declined | declined | declined |

Cells: 90/90 (2 declines) and 155/155 (4 declines). `plus_one` spreads 0.19-0.40.

### AI input x target, 15 UDFs, 1M rows, 4.3.0 (`ai-input-target.toml`)
Cells at 1M rows are `~`-prone (net 0.007-0.1 s). Use them for coverage, not speed.
Geomean speedup versus Python over accepted UDFs.

| AI input | SQL accepted | SQL geomean | Java accepted | Java geomean |
|---|---|---|---|---|
| source | 12 / 15 | 10.5x | 13 / 15 | 10.7x |
| bytecode | 12 / 15 | 10.3x | 14 / 15 | 11.2x |
| source+bytecode | 12 / 15 | 11.4x | 14 / 15 | 11.1x |

- SQL declined: `always_decline`, `collatz_steps`, `title_case`.
- Java declined: `always_decline` (and `both_positive` for source input).
- Slower than Python: none. Runs have 275, 280 and 280 cells, all complete.

### Catalog coverage waterfall, 100k rows (`catalog-coverage.toml`)
Run on 4.3.0 and the prototype. The run list holds 66 UDF ids. Speedups at 100k rows are all
`~`, so use this for coverage only.

| Step | 4.3.0 | Prototype |
|---|---|---|
| UDF ids in run | 66 | 66 |
| Skipped (no data generator) | 8 | 8 |
| Python runtime error (inside the 58) | 8 | 8 |
| Runnable (66 - 8 skipped) | 58 | 58 |
| Rules-AST accepted (plain) | 10 | 17 |
| Rules-AST accepted (Arrow) | n/a | 17 |
| AI SQL accepted | 48 | 48 |
| AI Java accepted | 49 | 49 |
| Any AI accepted | 52 | 52 |
| Rules or AI | 52 | 52 |
| Not covered | 6 | 6 |

- Median speedup versus Python (accepted, `~`): rules-AST 22.8x (10 UDFs) on 4.3.0,
  AI SQL 20.4x (45), AI Java 17.9x (46).
- Prototype plain medians: AI SQL 9.1x, AI Java 10.6x, rules-AST 4.9x.
- Slower than Python: 0, but at 100k rows.
- Cells: 717/717 (83 declines) and 1278/1278 (152 declines). Spread up to 1.23 on the prototype.

### Time payback
Break-even is the number of rows after which the one-time fill wall time is won back by the
faster run: fill time / (1 / Python rate - 1 / rewrite rate). It is time-based only. Computed
with `tools/breakeven.py`, source input.

| Target | Fills | Accepted | Median fill |
|---|---|---|---|
| SQL | 74 | 52 | 6.2 s |
| Java | 74 | 53 | 7.4 s |
| All inputs and targets | 208 | 157 | 7.0 s |

No break-even or speedup is reported here. The earlier figures mixed in 100k-row timings, which
are coverage-only (net times below baseline), and joined rates by function and arm rather than
by catalog. `tools/breakeven.py` now ignores timings under
`--min-rows` (default 5M) and matches each fill to the rate measured against that catalog, per UDF
type. Re-run it on 10M-row replay runs to get numbers.

### TPC-DS patterns, 5M rows, 4.3.0 (`examples/bench_tpcds_udfs.py`)
32 functions, run through the plugin.
- 27 transpiled, 5 declined or fell back: `spark_str`, `common_round2`, `udfb_extractclass`,
  `udfb_extractid`, `udfb_converttoeuro`.
- Transpiled speedup versus Python: 1.2-14.6x, median 5.6x.
- 3 of 27 are below 2x (`udfb_extractyear`, `udfb_extractmonth`, `udfb_extractday`, 1.2-1.5x).
- Without the plugin ("vanilla" column): 1.1-12.7x, median 3.2x.
- Best: `common_discount_price` 14.6x, `tpcds_day_sales` 13.7x, `common_is_adult` 13.1x,
  `spark_as_double` 12.6x.

### Regex text UDFs, 100k versus 50M rows, 4.3.0 (`examples/bench_fhi_udfs.py`)
6 functions, each nullable and non-null. Row counts per function are scaled down for heavy
regexes (25k / 10k at the 100k run, 12.5M / 5M at the 50M run).

| Arm | 100k rows: range, slower than Python | 50M rows: range, slower than Python |
|---|---|---|
| naive rewrite | 0.4-2.1x, 3 of 12 | 0.3-2.7x, 10 of 12 |
| tuned rewrite | 0.8-4.2x, 1 of 12 | 0.8-10.4x, 2 of 12 |
| not served (naive) | 2 (`fhi_parse_verdict`, lambda) | 2 |

Tuned worst case at 50M: `fhi_deidentify_text`, 0.8x. The 0.3x naive minimum at 50M was recorded
without its function name.

### Haiku 5.5 versus Sonnet 5.5 (15 UDFs, source input, 1M rows)
Each model made 30 fills. All speeds `~`. 280/280 cells, 4 declines.

| Model | SQL accepted | SQL geomean | Java accepted | Java geomean |
|---|---|---|---|---|
| Sonnet 5.5 | 12 / 15 | 10.5x | 13 / 15 | 10.7x |
| Haiku 5.5 | 12 / 15 | 11.4x | 14 / 15 | 9.8x |

Coverage is the same for SQL and within one UDF for Java. Speed differences are within noise.

### Standalone versus local (`standalone-noai.toml` for the plain-UDF part)
Standalone master, 4 executors x 6 cores, 10M rows, same node. Both runs complete
(60/60 and 95/95 cells). Single pass each.

Plain UDFs, Spark 4.3.0, net Mrows/s:

| Function | Arm | local[8] | standalone | vs Python, local -> standalone |
|---|---|---|---|---|
| plus_one | `python` | 19.6 | 19.9 | 1.0x -> 1.0x |
| plus_one | `static` | 557.7 | 659.6 | 28.5x -> 33.1x ~ |
| plus_one | `bytecode_sql` | 410.4 | 862.4 | 21.0x -> 43.2x ~ |
| edit_distance | `python` | 0.9 | 1.4 | 1.0x -> 1.0x |

Other functions are declined by the rules in both modes.

Arrow UDFs on the prototype, speedup versus Arrow with no rewrite:

| Function | Arm | local[8] | standalone |
|---|---|---|---|
| plus_one | `static` | 7.8x ~ | 14.0x ~ |
| plus_one | `ai_sql` / `ai_java` | 5.6x / 8.3x ~ | 12.5x / 9.7x ~ |
| backwards | `ai_sql` / `ai_java` | 2.8x / 2.0x | 4.0x / 4.2x |
| zfill3 | `ai_sql` / `ai_java` | 3.5x / 4.5x | 4.8x / 5.1x |
| edit_distance | `ai_sql` / `ai_java` | 14.0x / 18.8x | 15.2x / 19.7x |

The speedups hold outside local mode and mostly grow. The Python UDF did not scale with the
extra executors, so part of the larger ratio is the flat baseline.

## Limitations and open issues

- Noise: spread is high in places (up to 0.56 on the prototype micro runs, 1.23 on the
  prototype catalog run). Many `plus_one` cells are `~`.
- Single run per cell (5 repeats each). There is no cross-run variance estimate.
- Small-data cells (1M and 100k rows) are net-below-baseline for nearly all rewrites. Use them
  for coverage only.
- Contamination risk: the catalog and test UDFs are public-style code, so a model may have seen
  similar functions. Coverage numbers may be optimistic.
- The prototype does not call the plugin hook (signature change). Prototype AI rows use a
  benchmark-side adapter (`ai.fork_adapter`), labeled in the results.
- Prototype `bytecode_sql` catalog miss: on the prototype build it declines every function,
  including `plus_one`, which works on 4.3.0. The cause is not investigated, so prototype
  rules-bytecode numbers are absent.
- 8 catalog UDFs hit Python runtime errors, identical on both builds. They are inside the 58
  but have no Python timing, so no speedup. For 7 of them the generated data does not match the
  UDF input format (`ValueError` / `IndexError`: `udfb_converttoeuro`, `udfb_extractclass`, `udfb_extractday`,
  `udfb_extractid`, `udfb_extractmonth`, `udfb_extractyear`, `widget_name`). `kms_encrypt`
  needs a dependency that was not installed. A further 8 ids are skipped for lack of a data
  generator.
- Regex-heavy rewrites can be slower than Python at scale (see the regex section).
- Not run: a Spark master build, a Comet / Rust arm, and a multi-node standalone cluster.
