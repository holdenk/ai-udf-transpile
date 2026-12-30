# Property testing: how a rewrite earns "verified"

Every AI rewrite (Catalyst SQL, Java UDF, Rust UDF) goes through a
differential property test before it is served: the original Python UDF and
the rewrite run on the same inputs, and every result must agree. The
property is

> for every input the declared column types can hold, the rewrite returns
> what the Python UDF returns (or the Python UDF raises).

[Hypothesis](https://hypothesis.readthedocs.io/) generates the inputs. The
code is `hypothesis_check` in
[`ai_udf_transpile/verify.py`](../ai_udf_transpile/verify.py); the built-in
example tables live in
[`ai_udf_transpile/sampling.py`](../ai_udf_transpile/sampling.py).

This is evidence, not proof. Read
[the README's caveats](../README.md#dont-use-this-code-yet) before you
lean on it.

## The pipeline

1. **Static rejection** (`rejected_rewrite`). Before anything runs: SQL
   that calls `reflect` / `java_method` (or `IDENTIFIER(..)`, which can name
   them), Java that names a denylisted API
   (`Runtime`, `ProcessBuilder`, reflection, class loaders, `java.io`,
   `java.net`, ...), and Rust that reaches `std::fs` / `process` / `net` /
   `env`, `unsafe`, FFI, or compile-time includes are refused outright.
   These are denylists, not a sandbox.
2. **Load the Python side** in a sandbox namespace (stdlib allowlist plus
   the defining module's imports and captured values). A `NameError` /
   `ImportError` here fails verification: the gate cannot test what it
   cannot run.
3. **Build the inputs** (next section) and run the Python UDF on each, on
   a copy, so a UDF that sorts or clears its list does not change what the
   rewrite sees. All the Python calls together get
   `verifyQueryTimeoutSeconds`; past it verification fails. One long C call
   (`sum(range(n))`) is interrupted only when it returns.
4. **Run the rewrite** on the same rows in a real `SparkSession`, about 100
   rows per Spark job (`SQL_BATCH_ROWS`), cast to the declared return type
   as serving casts it. A batch that throws (one ANSI
   divide-by-zero fails the whole job) is retried row by row so the
   failing row is identified. Each query is cancelled after
   `verifyQueryTimeoutSeconds` (a Java/Rust loop that never ends).
5. **Judge each row** (below).
6. **Reconstruction checks.** Verification binds the params as plain
   columns, which hides one difference from production: Spark's
   placeholder substitution does not reach inside lambda bodies. So a SQL
   rewrite whose `lambda` captures a `_udf_param_N` is refused
   (`sql_reconstruction_error`), and the rewrite is then pushed through
   the real `TranspiledPythonUDF` path on an empty DataFrame
   (`smoke_test_reconstruction`). Until both pass, the row stays
   provisional and no other query is served it.
   Verification binds a `bigint` / `double` param as exactly that type, but
   a served call can bind a narrower column (`int`, `smallint`, `float`):
   `_udf_param_0 + 1` would overflow at `int` max and `x * x` would compute
   in float32. So both verification and serving cast those placeholders to
   `BIGINT` / `DOUBLE` (`verify.pin_param_types`), and a Java rewrite's
   arguments get the same casts. An `int` parameter called on a `double` or
   `decimal` column is not truncated: a value with a fraction fails the
   query. Declare the parameter `float` if the column has fractions.
7. Optionally, **manual approval** for the input types the generator is
   weakest on (see [Manual approval](../README.md#manual-approval)).

## Where the inputs come from

Three sources, in this order:

| source | what | when |
|---|---|---|
| real samples | up to `maxSamples` argument tuples per executor process, captured from the interpreted Python UDF on a cache miss (64 stored per key) | always, if any were captured |
| built-in examples | hand-picked values per type, one param at a time (others `NULL`), then a diagonal cross product across params, plus one row with every param `NULL` | always |
| random draws | `maxExamples` Hypothesis draws per type (default 20; 5 on GitHub Actions; `AI_UDF_TRANSPILE_MAX_EXAMPLES` overrides) | always |

Samples and built-ins run as Hypothesis `@example`s, so they run on every
verification regardless of `maxExamples`. Explicit examples are capped at
160 per check.

### Built-in examples per type

| type | built-ins | what they catch |
|---|---|---|
| `bigint` | 0, ±1, ±3, ±7, int32 edges and ±1 past them, 2^40, 2^53−1 / 2^53 / 2^53+1 | truncating vs flooring division/modulo; int32 casts; int/float precision past 2^53 |
| `int` / `smallint` / `tinyint` | the `bigint` list filtered to the type's range, plus the type's own min and max | ANSI overflow at the input type's edge (`int + 1`, `tinyint * tinyint`, `-smallint_min`) |
| `decimal(p,s)` | 0, ±1, ±0.5, ±2.5, ±0.01 where exactly representable at scale `s`, plus ±max | HALF_UP vs HALF_EVEN rounding, floor vs round, scale loss, precision overflow |
| `double` / `float` | 0, ±1, NaN, 0.5, ±2.5, 3.5, ±inf, −0.0, 0.1, 1e16, 1e37, 2^53, 2^24+1, 5e−324 (rounded to float32 for a `float` column) | NaN ordering and equality (Spark: `NaN > 0`, `NaN = NaN`), `greatest`/`least` with NaN, sign of zero, DECIMAL literals (`3 * 0.1`), float32 arithmetic, banker's rounding, out-of-range results (1e37 → `bigint`) |
| `boolean` | `True`, `False` | three-valued logic: `NULL AND FALSE` is `FALSE` in SQL, `None` in Python |
| `string` | `""`, `" "`, numbers, `nan`, `inf`, JSON fragments, a timestamp, `é`, `ß`, `a.b`, `1_000`, `-5`, `2147483648`, tab/newline/NBSP padding, a code point past U+FFFF, `ΟΔΟΣ`, `İ` | unescaped regex in `split`, ASCII-only case mapping, `int()` vs `CAST`, `zfill` vs `lpad`, missing `isnan` guards, `strip()` vs `trim()`, UTF-16 length/index in Java, per-char lowering (final sigma), `lower()` growing a string |
| `timestamp` | `NULL`, epoch, 1960 (negative epoch), 2038-01-19 03:14:07, a leap day | sign of pre-1970 epochs, 32-bit rollover |
| `array<string>` | `[]`, `[""]`, `["0"]`, `["a","b"]`, LAC-style codes | empty and singleton membership |
| `array<array<string>>` | empties at both levels, duplicates across inners, a `NULL` element | `array_distinct` / `explode`-style rewrites of `flatten` |
| `map<string,string>` | values that are JSON, Python literals, both, or neither | `to_json` vs `str()`, `json.loads` vs `ast.literal_eval` |

### Random draws per type

Integers draw from the full range of the declared column type; decimals
draw an unscaled integer and shift it by the scale, so every value is
exactly representable at `(p, s)`; doubles draw finite float64 values
(float32 for a `float` column, which is all the column can hold) or one of
the double built-ins, so NaN and ±inf come up in random draws as well;
strings draw up to 16 assigned, non-surrogate code points; timestamps are
naive, 1900–2100. Every type also draws `None`.

A string parameter whose samples are JSON or query strings draws documents
of that format instead ([`structured.py`](../ai_udf_transpile/structured.py)).
The gate reads the keys and per-key value types off the samples. A JSON draw
takes each value from an observed type about half the time and from any JSON
value otherwise (null, boolean, number, text, list, nested object). Half the
JSON draws keep every top-level known key, so a parser that indexes them
does not just raise `KeyError` and the row is compared. A nested object in
those draws keeps its own keys only when its value takes the observed
object type; otherwise it may be any JSON value, `{}` included. The other
half make each known key present or missing and sometimes add an unknown
key. A query draw mixes known, `x`-prefixed and random keys, repeats keys,
and leaves values empty. Most draws are documents; plain random text and
`NULL` are mixed in. The selector picks a document four times in six and
text or `NULL` once each (it is explicit because `st.one_of` drops repeated
branches). Hypothesis's own search still shapes the actual mix: `NULL` is
a single value, so it is tried once, as the simplest draw. These are the inputs
that tell `get_json_object` or a regex from the Python parser. Callers can
name a format per parameter (`string_formats={index: "json"}`, stored in the
catalog by `python -m ai_udf_transpile.annotate`), which works
without samples and generates documents with random keys.

**Every input must fit its column.** A value the column cannot hold is not
an input the UDF will ever see, and `createDataFrame` refuses it. The gate
used to hand `int`/`smallint`/`tinyint` columns int64 values and build
`decimal` columns as `bigint`, so a *correct* rewrite of any of those UDFs
was rejected as "sql raised". `tests/test_property_inputs.py` now pins
this as a property of the generators. A sampled `int` for a `double` /
`float` parameter is widened, as serving does; any other sample that does
not fit the declared type (1.5 for an `int`) still fails verification,
since the UDF is called on values its annotation does not describe.

### String inputs need `partyOnStrings`

Generated strings are the weakest evidence the gate has. A `string`
parameter may hold a date, JSON, or a number, and random text says little
about a parser: Python raises, the SQL returns `NULL`, and under the policy
below that counts as agreement. So with
`spark.sql.experimental.aiUdfTranspile.partyOnStrings` off (the default) a
UDF with a `string` input is not transpiled at all: the hook declines it,
`prefill` skips it, and the Python UDF runs. The return type does not
matter; `list[str]` and `dict[str, str]` inputs are the `array` and `map`
categories, gated by `inputCategories` instead.

With the flag on, every string rewrite is verified on random text and
`NULL`, the built-in adversarial strings (`1_000`, `nan`, `ß`, ...), and
any real samples. The worker and `register_impl` verify a string row that
way even in a session with the flag off (a row another session queued in a
shared catalog), since only a session with the flag on serves it. Random
text does catch rewrites that disagree on arbitrary text (a wrong
`reverse`, `regexp_extract` returning `''` where Python returns `None`).

When every sampled value of a string parameter is a JSON object or a
`k=v&k=v` query string, the gate draws that parameter mostly in the same
format (`structuredStrings`, on by default), so the parser gets valid
input.

`spark.sql.experimental.aiUdfTranspile.minStringEvidence` (default 0 = off)
fails verification when a string parameter was
compared on fewer than this many rows, where a row counts only if Python
returned a value, the rewrite returned a value, and that parameter was not
`NULL`.

## Judging a row

| Python | rewrite | verdict |
|---|---|---|
| value | equal value (within `tolerance` for numbers) | agree |
| value | different value | **mismatch** |
| value | raises | **reject** ("sql raised") |
| raises | anything | allowed (Spark's own transpiler policy) |
| `NameError` / `ImportError` | — | **reject** (sandbox could not run it) |
| value that does not fit the declared return type, or a string/binary of 2 GiB or more (PySpark cannot send it back) | anything | skipped (a real Python UDF fails there too) |

- NaN agrees with NaN (in lists and maps too); Python's `nan == nan` is
  False, but two NaN results are the same answer.
- Python's result is compared as the return column stores it: rounded to
  float32 for `float`, and to the declared scale (HALF_UP) for `decimal`.
- `tolerance` (`spark.sql.experimental.aiUdfTranspile.tolerance`,
  default 0) is an absolute numeric distance. It never applies to strings,
  booleans, lists, or timestamps. A cached rewrite is served only to a
  reader whose tolerance is at least the one it was verified at.
- The rewrite's result is compared after the cast to the return type, so
  a value that cast would overflow on is "sql raised".
- **No vacuous passes.** If Python raised on *every* example (say a
  `boto3` UDF with no credentials), "Python raises → anything goes" would
  pass any rewrite, so verification fails closed.

## How we test the tester

The gate is itself tested, at three levels:

- **Generators** (`tests/test_property_inputs.py`, no JVM). Hypothesis
  property tests of the input strategies: every draw and built-in fits
  its column (integer ranges, decimal precision and scale up to
  `decimal(38,18)`), the edges are present, and `_representable` matches
  the type ranges. These found that `st.decimals` and unary minus round in
  Python's default 28-digit context and produce `-1E20` for
  `decimal(38,18)`, which is why decimals are drawn as scaled integers.
- **Mutation testing** (`tests/test_property_mutants.py`, Spark). For each
  UDF, the correct rewrite must verify and every mutant — a plausible wrong
  rewrite (truncating division, swapped `coalesce` args, SQL three-valued
  `AND`, narrow-int overflow, HALF_UP vs HALF_EVEN, `floor` for `round`,
  dropped decimal scale, and the bug classes filed against Spark's own
  transpiler: NaN ordering, NaN and `None` equality, `greatest` with NaN,
  float32 arithmetic, a DECIMAL `0.1` literal, a hoisted `AND` guard that
  raises `REMAINDER_BY_ZERO`, `trim` for `strip`, `repeat` past
  `CAST_OVERFLOW`) — must be rejected with the expected reason.
  Mutants run with `max_examples=1`, so the kill must come from a
  deterministic built-in example, never a lucky random draw.
- **Adversarial and differential cases** (`tests/test_hypothesis_gate.py`,
  `tests/test_adversarial.py`, `tests/test_sampling.py`, plus the
  per-feature files such as `test_map_inputs.py`, `test_flatlist.py`,
  `test_timestamp_to_epoch.py`, `test_kms_encrypt.py`). Rewrites that look
  right and are not (Python's floored `%` vs `pmod`, `round` vs `bround`,
  `lower` vs `casefold`, `split` on an unescaped `.`, `int("1_000")`), the
  null/raise policy, tolerance, Java UDFs, and a wrong key that passes on
  random strings but is caught by one real sampled row.

When you add a built-in example or a strategy, add the mutant it is meant
to kill to `CASES` in `tests/test_property_mutants.py`. If no mutant needs
it, it is probably not pulling its weight.

## Known blind spots

- **Sampled, not exhaustive.** A rewrite wrong only on inputs no sample,
  built-in, or draw reaches will pass.
- **Strings** are only as good as the real samples and the built-ins:
  random text rarely hits a parser's valid inputs, which is why string
  inputs need `partyOnStrings`. Only JSON objects and query strings are
  learned from samples; dates, CSV, XML and the like draw only random text,
  the built-ins and the samples themselves. Generated documents follow the
  sampled keys, so a rewrite wrong only on keys no sample shows (or on a
  format with no sample at all) is not reached.
- **Python raises → anything goes.** A UDF that raises on most inputs gives
  the gate little to compare; set `minStringEvidence` to fail a string UDF
  whose inputs mostly make Python raise. Service-calling UDFs in an environment
  that cannot reach the service are the extreme case; gate them with
  `requireApproval=network`.
- **Query shape.** The gate evaluates a rewrite in a projection over a
  local relation. Spark can evaluate the same expression differently in a
  filter, a join condition, or another codegen path: an `AND` guard that
  raises in a projection (subexpression elimination hoists the divide) is
  fine in a `WHERE`. The prompt asks for nested `CASE WHEN` guards so the
  shape does not matter.
- **Raise parity.** Python raising allows any result, so a rewrite that
  returns a value where Python raises passes (Spark's own transpiler policy).
- **Explicit examples are capped at 160**, so for UDFs with many parameters
  the cross product is truncated (it is enumerated diagonally, so every
  parameter's values still appear early).
- **Nested types** beyond `array<string>`, `array<array<string>>` and
  `map<string,string>` are not generated; structs are not supported.
