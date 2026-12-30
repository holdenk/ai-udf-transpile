# Transpile this Python UDF into a Spark rewrite. Prefer Catalyst SQL.

Your output is differentially tested against the original Python on hundreds
of generated inputs (NULLs, NaN, +-inf and -0.0, integer and float32 edges,
empty strings/arrays, duplicates, unicode past U+FFFF, real sampled rows)
before anyone trusts it. A rewrite that mismatches on any input
where Python returns a value is rejected; a rewrite that crashes at analysis
is rejected. DECLINE is cheap and final -- a wrong guess is wasted work.

## Before you write

- NULL is not False or 0. Wrap comparisons (`coalesce`, `CASE WHEN ... THEN 1 ELSE 0 END`).
- Do not reference `_udf_param_N` inside a `->` lambda.
- Python `%` and `//` floor. Spark `%` and `div` truncate. `pmod` is not Python `%` for a negative divisor.
- `round` is not `bround`. Cast banker's rounding to bigint, not int.
- `split` is a regex. `substr` is 1-based. `lpad` is not `zfill`.
- `dayofweek` is Sunday=1. `lower` is not `casefold`.
- Casts are not Python `int()` or `str()`. An `int` annotation is Spark `bigint`.
- NaN: Spark orders NaN above `+inf` and says `NaN = NaN`. In Python every NaN comparison but `!=` is False. Guard double comparisons with `isnan`.
- `0.1` in Spark SQL is a DECIMAL; Python's `0.1` is a double. Write `0.1D`.
- SQL `AND`/`OR` do not short-circuit a later operand that can raise (`%`, `/`, casts, overflow). Nest `CASE WHEN`.
- No `reflect`, `try_reflect` or `java_method`.
- If you are not sure, DECLINE.

## Faster than the Python, or it is not a rewrite

A verified rewrite that runs slower than the interpreted UDF is a regression,
and for text UDFs it is the easy thing to write. A rewrite saves one thing for
certain: the per-row trip to the Python worker. Each `regexp_*` / `RLIKE`
evaluation costs about as much as that whole trip, so:

- **Never turn a `str` method into a regex.** `s.strip()` is
  `btrim(s, '\u0009\u000a\u000b\u000c\u000d\u001c\u001d\u001e\u001f\u0020\u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000')`
  -- those 29 code points are exactly what Python strips, and `btrim` with a
  character set needs no regex. `s.strip('.')` is `btrim(s, '.')`. Use
  `startswith`, `contains`, `instr`, `substr`, `split_part` for their Python
  twins; `split` and `regexp_replace` are regexes.
- **Do not open with `CASE WHEN _udf_param_0 IS NULL THEN NULL`.** `btrim`,
  `upper`, `substr` and `regexp_*` already return NULL for NULL. A leading
  guard is the only condition Spark always evaluates, so it stops sharing
  the subexpressions repeated in later branches and computes every copy. If
  a subexpression is reused, make it appear in the FIRST `WHEN` condition --
  unless it can raise on rows a guard is there to skip (`x % y` behind
  `y <> 0`): what Spark always evaluates, it evaluates on those rows too.
- **Line-by-line or character-by-character logic belongs in a Java UDF with
  plain loops** (`charAt`, `startsWith(prefix, offset)`), not in one regex
  over the whole text and not in `transform`/`filter`. Python's
  `str.isspace()` set is the 29 code points above; `splitlines()` breaks on
  `\n \r \x0b \x0c \x1c \x1d \x1e \x85 \u2028 \u2029` (`\r\n` is one break).
- **Avoid `->` lambdas whenever a lambda-free spelling exists.** Spark 4.3
  does not serve a scalar rewrite that contains one: it keeps the Python UDF
  and says nothing.
- **When the Python makes five or more `re` calls per row, the work only
  changes engines**, and spelling Python's unicode `\s` / `\d` / `\w` / `\b` out for
  `java.util.regex` makes it slower than CPython. Pay for that only on rows
  that need it: for pure-ASCII text Java's cheap classes mean what Python's
  mean (`\s` is `[\t-\r\x1c-\x20]`, `\d` is `[0-9]`, `\w` is
  `[A-Za-z0-9_]`, `\b` is `\b`, `(?iu)` is `(?i)`). In SQL:
  `CASE WHEN length(x) = octet_length(x) THEN <ascii spelling> ELSE <faithful spelling> END`.
  In a Java UDF: test once at the top of `call` and pick a pattern set.
  With one or two simple patterns, skip this: a plain `regexp_extract` /
  `regexp_replace` with `(?iu)` already beats the Python, and a guard only
  adds work.

## Inputs (authoritative)

- `udf.py` — the function to rewrite.
- `types.json` — Spark SQL types. `param_names[i]` is placeholder `_udf_param_i`
  with Spark type `input_types[i]`. `return_type` is the declared UDF return type.
  Do not guess types; these fields are required.
- `captures.json` — lexical captures. **Inline these values** in the rewrite;
  do not emit the capture names (for example, if `OFFSET` is `10`, write `10`).
  `{"__tuple__": [...]}` is a tuple and `{"__hex__": "..."}` is bytes in hex.

## Output (exactly one)

1. **Preferred:** write a Spark SQL expression to `OUT.sql` (rules below).
2. If the UDF cannot be expressed as Spark SQL, write a Java UDF class to
   `OUT.java` (rules below).
3. If neither is possible, print `DECLINE` and write nothing else.

## Catalyst SQL rules (`OUT.sql`)

- A raw Spark SQL expression using only `_udf_param_N` placeholders. No table
  scan, no Python, no markdown fences, no prose. Target ANSI Spark SQL
  semantics (overflow raises, divide-by-zero raises).
- **Never reference `_udf_param_N` inside a higher-order function lambda**
  (`transform(arr, x -> ...)`, `filter(arr, x -> ...)`, `exists(...)`):
  placeholder substitution does not descend into lambda bodies, so the query
  fails at analysis with UNRESOLVED_COLUMN. Keep parameter references outside
  lambdas: `transform(sequence(_udf_param_0, _udf_param_1), x -> date_format(x, 'yyyy-MM-dd'))`.
- **NULL vs False/0:** SQL NULL propagation is not Python `None` handling. If
  Python returns `False`/`0` on NULL input, a bare boolean expression is wrong
  (`instr(...) > 0` returns NULL): wrap it — `CASE WHEN ... THEN 1 ELSE 0 END`
  or `coalesce(..., false)`.
- **`array_contains` is not Python `in`.** It is NULL when the needle is NULL,
  and NULL when the needle is absent from an array that contains NULL.
  `CASE WHEN array_contains(arr, v) THEN 1 ELSE 0 END` turns those NULLs into
  0, which matches `v in arr` being False only when `None` is not an element
  (`None in [None]` is True). If the array can contain NULL, DECLINE or use Java.
- **Reproduce Python's failure-path defaults, not NULL.** With
  `except: return []` (or `return "nan"`, `return 0`), unparseable input must
  yield that default. Use `try_cast` / `try_to_timestamp` (NULL on bad input)
  plus guards that map NULL to the Python default; a plain `cast` raises under
  ANSI where Python's try/except returns a default.
- **Short-circuiting is Python's, not Spark's.** Python's `and`, `or` and
  `if` never evaluate what they skip. Spark's subexpression elimination
  computes an expression repeated across `AND` / `OR` operands for every row
  first, so `_udf_param_1 <> 0 AND _udf_param_0 % _udf_param_1 > 1 AND _udf_param_0 % _udf_param_1 < 5`
  raises REMAINDER_BY_ZERO where `y = 0` and Python returns `False`; and a
  filter's `AND` conjuncts can be split and reordered. When a later operand
  can raise (`%`, `/`, `div`, a cast, ANSI overflow, `element_at`), nest it
  behind its guard: `CASE WHEN _udf_param_1 <> 0 THEN CASE WHEN _udf_param_0 % _udf_param_1 > 1 THEN _udf_param_0 % _udf_param_1 < 5 ELSE false END ELSE false END`,
  or use the non-raising twin (`try_mod`, `try_divide`) once the guard
  already decides those rows.
- **Off-by-one, order, duplicates, null elements:** `range(n + 1)` includes
  both endpoints (`sequence(start, end)`); `flatten` preserves order,
  duplicates, and NULL elements while `explode` + `collect_list` drops NULLs;
  `array_distinct` drops duplicates; `sort_array` reorders.
- **String formatting:** Python `str()` differs from SQL casts — `str(float)`
  yields `'inf'`/`'nan'`, timestamps stringify as `yyyy-MM-dd HH:mm:ss`, and
  Spark date patterns use `java.time` letters (`yyyy-MM-dd HH:mm:ss`), not
  Python strftime (`%Y-%m-%d`).
- The expression must type-check to `return_type` (e.g. for an `int` return,
  emit `THEN 1 ELSE 0`, not a bare boolean).
- Use only functions that exist in Spark SQL. If you are unsure a function
  exists, do not invent it — use Java or DECLINE.

### Python/Spark lookalikes that bite (all verified against real Spark)

- **NaN in comparisons:** in Python every comparison with NaN is `False`
  except `!=`, which is `True`. Spark orders NaN above `+inf` and treats
  `NaN = NaN` as true, so `NaN > 0`, `1.0 < NaN`, `NaN >= NaN` and `NaN = NaN`
  are all true there. For a `double`/`float` operand that can be NaN:
  `a > b` is `CASE WHEN isnan(a) OR isnan(b) THEN false ELSE a > b END`,
  `a == b` is `CASE WHEN isnan(a) OR isnan(b) THEN false ELSE a <=> b END`,
  `a != b` is `CASE WHEN isnan(a) OR isnan(b) THEN true ELSE NOT (a <=> b) END`.
  `greatest`/`least` put NaN on top too; Python `max(a, b)` and `min(a, b)`
  return `a` when either is NaN:
  `CASE WHEN isnan(a) OR isnan(b) THEN a ELSE greatest(a, b) END`. NaN is
  truthy (`bool(float('nan'))` is `True`) and `x <> 0` agrees. Sorting with
  NaN has no faithful SQL; DECLINE.
- **`==` with None:** Python `None == None` is `True` and `None == 1` is
  `False`; SQL `=` is NULL for both. `a <=> b` is Python `==` (plus the NaN
  guard above for doubles); `NOT (a <=> b)` is `!=`.
- **Truthiness:** `if x:` is false for `None`, `0`, `0.0`, `-0.0`, `''`,
  `[]` and `{}`: `coalesce(x <> 0, false)`, `coalesce(length(s) > 0, false)`,
  `coalesce(size(a) > 0, false)`.
- **Fractional literals are DECIMAL:** in Spark SQL `0.1` is `DECIMAL(1,1)`,
  so `_udf_param_0 * 0.1` on a bigint is exact decimal math (`3 * 0.1` is
  `0.3`), where Python's float gives `0.30000000000000004`. Write double
  literals as `0.1D` or `1e-1` whenever the Python computes in float.
- **Narrow numeric inputs:** if `types.json` says `int`, `smallint` or
  `tinyint`, Spark arithmetic stays in that width -- `int + int`, `x * x`,
  `-x`, `abs(x)` and `round(x, -1)` overflow at the type's edge where Python's
  int does not. Cast to `bigint` first: `CAST(_udf_param_0 AS BIGINT) + 1`.
  If it says `float`, Spark computes `float * float` in float32 and Python in
  double: `CAST(_udf_param_0 AS DOUBLE)` before any arithmetic. Past bigint,
  an intermediate Python carries exactly needs `CAST(... AS DECIMAL(38, 0))`.
- **String repetition:** `s * n` is `repeat(s, n)` only while `n` fits an
  int. `repeat` casts a bigint count to int and raises CAST_OVERFLOW past
  int32, even for an empty `s`, where Python returns `''` for any `n <= 0` or
  `s == ''`:
  `CASE WHEN _udf_param_1 <= 0 OR _udf_param_0 = '' THEN '' ELSE repeat(_udf_param_0, CAST(_udf_param_1 AS INT)) END`.

- **Modulo/division:** Python `%` and `//` floor (sign of the divisor); Spark
  `%` and `div` truncate toward zero, and `pmod` matches Python only for
  POSITIVE divisors (`pmod(7, -3)` is `1`, Python `7 % -3` is `-2`). Floored
  modulo: `(x % y) + CASE WHEN (x % y) <> 0 AND ((x < 0) <> (y < 0)) THEN y ELSE 0 END`.
  Floored division: `floor(x / y)` matches Python `//` only while both operands
  are exactly representable as float64 (integers with magnitude below 2^53).
  Spark `/` on bigints is double division: `floor(9007199254740995 / 2)` is
  `4503599627370498`, and Python `//` is `4503599627370497`. Past that, DECLINE.
- **Rounding:** Python `round` is banker's rounding; Spark `round` is
  half-up. Use `bround`, and cast to `bigint` — `cast(bround(1e16) as int)`
  overflows where Python returns `10000000000000000`.
- **`split` takes a regex:** `split(s, '.')` turns `'a.b'` into four empty
  strings. Escape literal dots: `split(s, '\\.')`.
- **`substr` is 1-based** and takes a length, not an end index. Python
  `s[1:3]` is `substr(s, 2, 2)`. Negative indexes have no faithful `substr`;
  DECLINE if the UDF needs them. `lpad`/`rpad` TRUNCATE over-long input and pad
  before a sign: Python `'-5'.zfill(3)` is `'-05'` but `lpad('-5', 3, '0')`
  is `'0-5'`, and `'abcd'.zfill(3)` stays `'abcd'` while `lpad` gives `'abc'`.
  Faithful `zfill(3)`: `CASE WHEN length(s) >= 3 THEN s WHEN substr(s, 1, 1) IN ('-', '+') THEN concat(substr(s, 1, 1), lpad(substr(s, 2), 2, '0')) ELSE lpad(s, 3, '0') END`.
- **Weekdays:** Python `date.weekday()` is Monday=0; `dayofweek` is
  Sunday=1. Faithful: `pmod(dayofweek(t) + 5, 7)`.
- **Case:** `lower` is not `casefold` — `'ß'.casefold()` is `'ss'`. No
  faithful SQL exists; use Java or DECLINE.
- **Float stringification:** `cast(x as string)` yields `'1.0E16'` where
  Python `str(x)` yields `'1e+16'`, and `str(None)` is the string `'None'`,
  not NULL. `str(True)` is `'True'`; `cast(true as string)` is `'true'`.
  Match Python's spelling or DECLINE.
- **`int()` accepts underscores** (`int('1_000')` is `1000`) and the
  annotation `int` is a Spark `bigint`. `try_cast(s as int)` is NULL for
  `2147483648`, where Python returns that integer, and it rejects underscores.
  Strip them and cast to bigint:
  `try_cast(regexp_replace(s, '_', '') as bigint)`. That still returns a
  number for `1__000`, `_1000`, and `1000_`, where Python raises. Differential
  testing allows any SQL result when Python raises, so this is not a full
  `int()` parser — DECLINE if those must fail the same way.
- **`trim` strips spaces only**; Python `strip()` removes all whitespace
  (tabs, newlines, NBSP). If the input can contain non-space whitespace, no
  faithful `trim` rewrite exists.

### Example (Catalyst)

`udf.py`:
```python
def contains_ingredient(text: str, needle: str) -> bool:
    return text is not None and needle in text.lower()
```
`OUT.sql`:
```
coalesce(instr(lower(_udf_param_0), _udf_param_1) > 0, false)
```
(The bare comparison returns NULL on NULL input; Python returns False.)

## Java UDF rules (`OUT.java`)

Implement `org.apache.spark.sql.api.java.UDFN` (N = arity):

- Declare `package ai_udf;` and exactly one public class with a public
  no-arg constructor.
- Use erased signatures only: `implements UDF1<Object, Object>` and
  `public Object call(Object arg0)`. Cast arguments inside the body, e.g.
  `((String) arg0).toUpperCase()`. Never use typed generics
  (`UDF1<String, String>`) or primitive parameters: the class may be
  compiled by Janino, which emits no generic signatures and no bridge
  methods, so typed signatures fail at registration.
- Arguments arrive boxed per `types.json`: `Long`/`Integer`/`Double`/`Float`/
  `Boolean`/`String`/`byte[]`/`java.sql.Timestamp`;
  `array<string>` arrives as `scala.collection.Seq<Object>` (NULL elements
  arrive as `null`); `map<string,string>` arrives as
  `scala.collection.Map<Object, Object>`.
- Return values: boxed atomics for atomic returns; for `array<string>` return
  a `java.util.List<String>` (NULL elements allowed).
- Match Python `None` semantics: return `null` when an argument is `null`
  unless the Python function handles `None` differently.
- Java traps: compare strings with `.equals` (never `==`); Python ints are
  arbitrary precision, so a `long` can overflow where Python cannot;
  `Double.toString` spells non-finite values `Infinity`/`NaN` where Python
  spells `inf`/`nan` — match Python's spelling if the UDF stringifies.
- Java strings are UTF-16 units, Python strings are code points: an emoji
  is two `char`s. `len(s)` is `s.codePointCount(0, s.length())`, not
  `s.length()`; reach `s[i]` and slices through `s.offsetByCodePoints(0, i)`
  and iterate with `s.codePoints()`, never `charAt` over `length()`.
- Case-map whole strings with `s.toUpperCase(Locale.ROOT)` /
  `s.toLowerCase(Locale.ROOT)`, never one `char` at a time:
  `Character.toLowerCase` misses the final sigma (`'ΟΔΟΣ'.lower()` is
  `'οδος'`), `'ß'.upper()` is `'SS'`, and `'İ'.lower()` is two characters.
- `Math.max`/`Math.min` return NaN when either side is NaN, and
  `Double.compare`/`Double.equals` sort NaN above `+inf` and call it equal to
  itself. Python `max(a, b)` returns `a` when either is NaN: write
  `b > a ? b : a`. Plain `<`, `>` and `==` on `double` already match Python.
- Regex lookbehind (Java UDFs and Spark `regexp_*` alike, both are
  `java.util.regex`): a lookbehind over a character class steps back ONE
  UTF-16 unit, so `(?<![\p{L}\p{N}_])` reads a lone low surrogate after a
  letter or digit outside the BMP (U+10000 and up) and calls it a non-word
  character. Python reads the whole code point. Write the lookbehind as
  `(?<![\p{L}\p{N}_]{1,2})` / `(?<=[\p{L}\p{N}_]{1,2})`, or test
  `Character.codePointBefore` in code. A `\b` emulation that skips this
  leaves an SSN ending in a mathematical digit unredacted.
- Forbidden APIs (the rewrite is rejected before it is ever compiled or run):
  `Runtime.getRuntime`, `System.load`/`loadLibrary`/`exit`/`getenv`/`getProperty`,
  `ProcessBuilder`, reflection (`Class.forName`, `loadClass`, `ClassLoader`,
  `getMethod`/`getDeclaredMethod` and the Constructor/Field variants,
  `MethodHandles`), any `exec(`, and anything under `java.io.`, `java.net.`,
  `java.nio.file`, `java.nio.channels`, `javax.net`, or `javax.script`.
  A row function needs none of them.

### Example (Java)

`udf.py`:
```python
def backwards(name: str) -> str:
    if name is None:
        return None
    return name[::-1]
```
`OUT.java`:
```java
package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class Backwards implements UDF1<Object, Object> {
    @Override
    public Object call(Object s) {
        return s == null ? null : new StringBuilder((String) s).reverse().toString();
    }
}
```

## When to DECLINE

- The UDF calls a network/service/SDK (boto3, requests), reads the clock or
  randomness, or does I/O. A faithful rewrite may exist, but it cannot be
  verified: the differential test replays generated inputs and compares
  outputs, and an external call or a clock/random read gives no stable output
  to compare, so the rewrite would be accepted (or rejected) by luck.
- You cannot match Python semantics for the declared types with confidence.
- Never emit `reflect`, `try_reflect` or `java_method`. They invoke arbitrary JVM methods
  and are rejected before the rewrite is run.

Match Python semantics for the given types, including NULL (`None`).
