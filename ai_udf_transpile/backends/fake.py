# SPDX-License-Identifier: Apache-2.0
"""Deterministic backend for CI: exact canonical source → TranspileResult."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path

from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.keys import canonical_source_from_func, canonical_source_text
from ai_udf_transpile.targets import (
    KIND_CATALYST,
    KIND_GPU_KERNEL,
    KIND_JAVA_UDF,
    KIND_RUST,
    TranspileJob,
    TranspileResult,
)


def plus_one(x: int) -> int:
    return x + 1


def is_none_branch(x: int) -> int:
    if x is None:
        return -1
    return x


def both_positive(x: int, y: int) -> bool:
    return x > 0 and y > 0


def greet(name: str) -> str:
    return "hi " + name


def upper_useragent(useragent: str) -> str:
    return useragent.upper()


def contains_ingredient(text: str, needle: str) -> bool:
    # Rewritten from a contributed UDF (recipe/ingredient): None -> False.
    return text is not None and needle in text.lower()


def timestamp_to_epoch(ts: datetime) -> str:
    # Scalar modernization of the pandas_udf t.dt.strftime("%s").apply(str):
    # on NaT the pandas version yields NaN and .apply(str) makes it 'nan'.
    return "nan" if ts is None else ts.strftime("%s")


def backwards(name: str) -> str:
    if name is None:
        return None
    return name[::-1]


def widget_name(doc: str) -> str:
    import json

    if doc is None:
        return None
    return json.loads(doc).get("widget")


def scatter_to_seconds(start_text: str, dur_text: str) -> list[str]:
    import datetime

    out = []
    try:
        start_text = str(start_text)
        secs = int(float(dur_text))
        if len(start_text) < 19:
            return out
        start_text = start_text[:19]
        parsed = datetime.datetime.strptime(start_text, "%Y-%m-%d %H:%M:%S")
        for i in range(0, secs + 1):
            stamp = (parsed + datetime.timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            out.append(stamp)
        return out
    except Exception:
        return out


# The BSP/EBR fixtures below are rewrites of contributed telecom UDFs. The
# pasted original of BSPIn was `old_lac in lac_lst_bsp & new_lac in
# lac_lst_mid`, which parses as `old_lac in (lac_lst_bsp & new_lac) in
# lac_lst_mid` (& binds tighter than `in`, and comparisons chain) and raises
# TypeError (list & str) on EVERY row; `and` was the intent.
# Nulls: None in list is False (-> 0); x in None raises (sql may return).


def BSPIn(prev_lac: str, cur_lac: str, bsp_lacs: list[str], mid_lacs: list[str]) -> int:
    return 1 if prev_lac in bsp_lacs and cur_lac in mid_lacs else 0


def EBRIn(prev_lac: str, cur_lac: str, ebr_lacs: list[str], mid_lacs: list[str]) -> int:
    return 1 if prev_lac in ebr_lacs and cur_lac in mid_lacs else 0


def BSPOut(prev_lac: str, cur_lac: str, bsp_lacs: list[str], mid_lacs: list[str]) -> int:
    return 1 if prev_lac in mid_lacs and cur_lac in bsp_lacs else 0


def EBROut(prev_lac: str, cur_lac: str, ebr_lacs: list[str], mid_lacs: list[str]) -> int:
    return 1 if prev_lac in mid_lacs and cur_lac in ebr_lacs else 0


def flatlist(groups: list[list[str]]) -> list[str]:
    # Rewritten from a contributed UDF (`def flatlist(s): fl = [item for
    # sublist in s for item in sublist]; return fl`, registered as
    # ArrayType(StringType())). flatten() is faithful: it preserves order,
    # duplicates, and null elements; a null outer or inner array raises
    # TypeError in python, where verification allows any sql result.
    return [item for sub in groups for item in sub]


def mod_bucket(value: int, modulus: int) -> int:
    # python `%` floors (the result takes the divisor's sign); Spark `%`
    # truncates toward zero, and pmod only matches for positive divisors.
    return value % modulus


def round_half(x: float) -> int:
    # python round is banker's rounding (round(2.5) == 2, round(3.5) == 4);
    # Spark round is half-up -- bround is the banker's one.
    return round(x)


def weekday_of(t: datetime) -> int:
    # python weekday(): Monday=0; Spark dayofweek: Sunday=1.
    return t.weekday()


def split_dot(s: str) -> list[str]:
    # Spark's split takes a REGEX: an unescaped '.' matches every character.
    return s.split(".")


def zfill3(s: str) -> str:
    # python zfill never truncates and pads after a +/- sign; lpad truncates
    # and pads before the sign.
    return s.zfill(3)


def edit_distance(a: str, b: str) -> int:
    # The algorithmic arm: a quadratic DP per row in interpreted python, one
    # native Catalyst builtin once transpiled. -1 on NULL, like a SQL citizen.
    if a is None or b is None:
        return -1
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[len(b)]


def kms_encrypt(text: str, key_id: str) -> str:
    # The canonical untranspilable UDF: an AWS KMS Encrypt call per row.
    # There is no Catalyst equivalent -- the ciphertext comes from the
    # service and is non-deterministic (the same plaintext encrypts
    # differently every call), so any backend SQL "rewrite" is a
    # hallucination. In an environment without boto3/credentials the python
    # side raises on every example, which is the vacuous-pass trap: "python
    # raise + sql value allowed" would accept ANY rewrite, so verification
    # requires at least one successful python evaluation and fails closed.
    # (A module-level client would be marginally faster but is a closure
    # capture the keyer cannot fingerprint; per-call construction also keeps
    # this UDF self-contained for executors.)
    import base64

    import boto3

    if text is None:
        return None
    client = boto3.client("kms", region_name="us-west-2")
    resp = client.encrypt(KeyId=key_id, Plaintext=text.encode("utf-8"))
    return base64.b64encode(resp["CiphertextBlob"]).decode("utf-8")


def always_decline(x: int) -> int:
    import os

    return len(os.getcwd())


# --- AI-only examples: string ops, numpy, math, regex, datetime ---
# Every function below uses method calls (.title, .strip, .replace, ...),
# imports (re, math, numpy), or module-level functions that neither the
# static transpiler (no rules for them) nor the bytecode backend
# (LOAD_ATTR / IMPORT_NAME / CALL are unsupported) can handle. Only the
# AI backend maps them to Catalyst SQL.


# String method calls -> SQL string functions.


def title_case(s: str) -> str:
    return s.title()


def trim_whitespace(s: str) -> str:
    return s.strip()


def snake_case(s: str) -> str:
    return s.replace(" ", "_")


def pad_left5(s: str) -> str:
    # rjust never truncates; lpad does -- guard with a length check.
    return s.rjust(5, "0")


def lower_useragent(ua: str) -> str:
    return ua.lower()


# Regex (re module) -> SQL regex functions.


def clean_phone(s: str) -> str:
    import re

    return re.sub(r"[^0-9]", "", s)


def extract_domain(url: str) -> str:
    import re

    m = re.search(r"://([^/]+)", url)
    return m.group(1) if m else ""


def is_email(s: str) -> bool:
    import re

    return bool(re.match(r"^[^@]+@[^@]+\.[^@]+$", s))


def count_vowels(s: str) -> int:
    import re

    return len(re.findall(r"[aeiouAEIOU]", s))


# numpy -> SQL math functions.


def np_sqrt(x: float) -> float:
    import numpy as np

    return float(np.sqrt(x))


def np_log(x: float) -> float:
    import numpy as np

    return float(np.log(x))


def np_clip(x: float, lo: float, hi: float) -> float:
    import numpy as np

    return float(np.clip(x, lo, hi))


def np_exp(x: float) -> float:
    import numpy as np

    return float(np.exp(x))


# math module -> SQL math functions.


def math_floor(x: float) -> int:
    import math

    return math.floor(x)


def math_ceil(x: float) -> int:
    import math

    return math.ceil(x)


def math_log10(x: float) -> float:
    import math

    return math.log10(x)


# datetime method calls -> SQL date functions.


def to_iso_date(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%d")


# --- Sample UDFs from the wild ---
# Sources referenced in comments; each has a faithful Catalyst rewrite.


# From apache/spark python/pyspark/sql/tests/test_udf.py test_udf_with_decorator:
# add_one, to_upper, to_lower, trunc, as_double.  The None guards in the
# originals map to SQL's implicit NULL propagation.


def spark_add_one(x: int) -> int:
    # Source: test_udf.py:719 add_one -- None guard then +1.
    if x is not None:
        return x + 1


def spark_to_upper(x: str) -> str:
    # Source: test_udf.py:729 to_upper -- None guard then .upper().
    if x is not None:
        return x.upper()


def spark_to_lower(x: str) -> str:
    # Source: test_udf.py:734 to_lower -- None guard then .lower().
    if x is not None:
        return x.lower()


def spark_trunc(x: float) -> int:
    # Source: test_udf.py:741 trunc -- int(x) truncates toward zero.
    return int(x)


def spark_as_double(x: int) -> float:
    # Source: test_udf.py:747 as_double -- float(x) cast.
    return float(x)


# From TPC-DS modified queries (sql/core/src/test/resources/tpcds-modifiedQueries):
# Patterns extracted from the WHERE clauses of real benchmark queries.


def tpcds_zip5_mismatch(a: str, b: str) -> bool:
    # Source: q19 substr(ca_zip, 1, 5) <> substr(s_zip, 1, 5).
    if a is None or b is None:
        return None
    return a[:5] != b[:5]


def tpcds_safe_ratio(num: float, denom: float) -> float:
    # Source: q34 case when hd_vehicle_count > 0 then hd_dep_count /
    # hd_vehicle_count else null end.
    if num is None or denom is None or denom <= 0:
        return None
    return num / denom


def tpcds_sales_deviation(actual: float, avg: float) -> float:
    # Source: q53/q89 case when avg > 0 then abs(sum_sales - avg) / avg
    # else null end.
    if actual is None or avg is None or avg <= 0:
        return None
    return abs(actual - avg) / avg


def tpcds_in_quarter(moy: int, start_moy: int, span: int) -> bool:
    # Source: q10 d_moy between 4 and 4+3.
    if moy is None or start_moy is None or span is None:
        return None
    return start_moy <= moy <= start_moy + span


# Common real-world UDF patterns.


def common_discount_price(price: float, pct: float) -> float:
    # price * (1 - pct/100) -- the "apply discount" UDF.
    return price * (1 - pct / 100.0)


def common_pct_change(old: float, new: float) -> float:
    # (new - old) / old * 100 -- None on zero old (division guard).
    if old is None or new is None or old == 0:
        return None
    return (new - old) / old * 100.0


def common_c2f(c: float) -> float:
    # Celsius to Fahrenheit.
    return c * 9.0 / 5.0 + 32.0


def common_url_decode(s: str) -> str:
    # Minimal URL decode: %20 -> space.
    if s is None:
        return None
    return s.replace("%20", " ")


# More from apache/spark test_udf.py (lambdas promoted to defs).


def spark_add_two(x: int) -> float:
    # Source: test_udf.py:726 add_two -- None guard, +2, cast to double.
    if x is not None:
        return float(x + 2)


def spark_substr(x: str, start: int, end: int) -> str:
    # Source: test_udf.py:739 substr -- Python slice [start:end] is 0-indexed
    # with exclusive end; SQL substr(s, pos, len) is 1-indexed.
    if x is not None:
        return x[start:end]


def spark_strlen(s: str) -> int:
    # Source: test_udf.py:113 strlen -- len(string) -> SQL length().
    return len(s)


def spark_len_plus(s: str, n: int) -> int:
    # Source: test_udf.py:97 twoArgs -- len(x) + y.
    return len(s) + n


def spark_str(x: int) -> str:
    # Source: test_udf.py:282 -- str(a) -> cast as string.
    return str(x)


def spark_eq(a: int, b: int) -> bool:
    # Source: test_udf.py:257 -- a == b -> SQL =.
    return a == b


# More from TPC-DS modified queries.


def tpcds_day_sales(day_name: str, sales_price: float) -> float:
    # Source: q43/q59 case when d_day_name = 'Sunday' then ss_sales_price
    # else null end.
    if day_name == "Sunday":
        return sales_price


def tpcds_below_threshold(revenue: float, avg: float) -> bool:
    # Source: q65 sc.revenue <= 0.1 * sb.ave (with avg > 0 guard).
    if avg is None or avg <= 0:
        return None
    return revenue <= 0.1 * avg


def tpcds_trunc30(s: str) -> str:
    # Source: q79 substr(s_city, 1, 30) -- truncate to 30 chars.
    if s is None:
        return None
    return s[:30]


# More common real-world patterns.


def common_full_name(first: str, last: str) -> str:
    # first || ' ' || last -- NULL propagates in SQL || just like Python guard.
    if first is None or last is None:
        return None
    return first + " " + last


def common_round2(x: float) -> float:
    # Round to 2 decimal places.
    return round(x, 2)


def common_is_adult(age: int) -> bool:
    # age >= 18
    return age >= 18


# From UDFBench (VLDB 2025 Best Benchmark Paper, Foufoulas et al.)
# https://github.com/athenarc/UDFBench -- 24 scalar UDFs from a real-world
# OpenAIRE publication analytics schema.  We include the transpilable ones.


def udfb_extractyear(s: str) -> int:
    # U12: extract year from YYYY-MM-DD date string.
    return int(s[: s.find("-")])


def udfb_extractmonth(s: str) -> int:
    # U10: extract month from YYYY-MM-DD date string.
    return int(s[s.find("-") + 1 : s.rfind("-")])


def udfb_extractday(s: str) -> int:
    # U7: extract day from YYYY-MM-DD date string.
    return int(s[s.rfind("-") + 1 :])


def udfb_extractfunder(s: str) -> str:
    # U8: extract funder from funder::class::projectid.
    return s.split("::")[0]


def udfb_extractclass(s: str) -> str:
    # U5: extract class from funder::class::projectid.
    return s.split("::")[1]


def udfb_extractid(s: str) -> str:
    # U9: extract project ID from funder::class::projectid.
    return s.split("::")[2]


def udfb_converttoeuro(amount: float, currency: str) -> float:
    # U4: convert currency to euro via lookup table.
    rates = {"EUR": 1.0, "USD": 1.09, "GBP": 0.85, "CHF": 0.98}
    return amount / rates[currency]


def collatz_steps(n: int) -> int:
    # A data-dependent loop: no Spark SQL form, the case Rust (or Java) is for.
    if n is None or n < 1:
        return None
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


# gpu_kernel fixture: a loop SQL cannot express, one fixed-width input, and a
# result that always fits the INT32 cudf's Java transform produces.
def low_bits_set(x: int) -> int:
    return bin(x & 0xFFFFFFFF).count("1")


def _result(sql: str) -> TranspileResult:
    return TranspileResult(kind=KIND_CATALYST, sql=sql)


# Row functions for the Comet native UDF target (rustc.py generates the
# Arrow glue). `None + 1` raises in Python; the differential check allows
# any result there, and NULL is what the SQL fixture for plus_one gives.
PLUS_ONE_RS = """pub fn udf(x: Option<i64>) -> Result<Option<i64>, String> {
    match x {
        Some(v) => v.checked_add(1).map(Some).ok_or_else(|| "bigint overflow".to_string()),
        None => Ok(None),
    }
}
"""

BACKWARDS_RS = """pub fn udf(name: Option<&str>) -> Result<Option<String>, String> {
    Ok(name.map(|s| s.chars().rev().collect()))
}
"""

COLLATZ_STEPS_RS = """pub fn udf(n: Option<i64>) -> Result<Option<i64>, String> {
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
"""


BACKWARDS_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class Backwards implements UDF1<Object, Object> {
    @Override
    public Object call(Object s) {
        return s == null ? null : new StringBuilder((String) s).reverse().toString();
    }
}
"""

LOW_BITS_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class LowBits implements UDF1<Object, Object> {
    @Override
    public Object call(Object x) {
        // python raises on None: a null here is "python raise + sql value", allowed.
        if (x == null) return null;
        return (long) Long.bitCount(((Long) x) & 0xFFFFFFFFL);
    }
}
"""

LOW_BITS_CUDA = """// popcount of the low 32 bits
__device__ inline void udf(int32_t* out, int64_t x) {
  uint64_t v = static_cast<uint64_t>(x) & 0xFFFFFFFFull;
  int32_t n = 0;
  while (v) { n += static_cast<int32_t>(v & 1); v >>= 1; }
  *out = n;
}
"""

PLUS_ONE_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class PlusOne implements UDF1<Object, Object> {
    @Override
    public Object call(Object x) {
        // python raises on None: a null here is "python raise + sql value", allowed.
        // longValue()+1 wraps at 2^63-1: out-of-contract (the interpreted UDF
        // errors on output conversion there), so verification never samples it.
        return x == null ? null : ((Number) x).longValue() + 1L;
    }
}
"""

# zfill(3): pad with '0' AFTER a leading sign, never truncate, total width 3.
# Width and sign are decided in CODE POINTS: python len() counts code points
# while String.length() counts UTF-16 units, so an astral char must be width 1.
ZFILL3_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class Zfill3 implements UDF1<Object, Object> {
    @Override
    public Object call(Object v) {
        // python raises on None: a null here is "python raise + sql value", allowed.
        if (v == null) {
            return null;
        }
        String s = (String) v;
        int n = s.codePointCount(0, s.length());
        if (n >= 3) {
            return s;
        }
        // "" has no sign ("".zfill(3) == "000"), so the sign needs a guard.
        int sign = n > 0 ? s.codePointAt(0) : -1;
        String body = s;
        int width = 3;
        if (sign == '-' || sign == '+') {
            body = s.substring(Character.charCount(sign));
            width = 2;
        }
        StringBuilder b = new StringBuilder();
        if (sign == '-' || sign == '+') {
            b.appendCodePoint(sign);
        }
        int bodyN = body.codePointCount(0, body.length());
        for (int i = bodyN; i < width; i++) {
            b.append('0');
        }
        b.append(body);
        return b.toString();
    }
}
"""

# Levenshtein over CODE POINTS: python len()/slicing counts code points while
# String.length()/charAt count UTF-16 units, and a surrogate-pair compare would
# disagree with python on astral characters.
EDIT_DISTANCE_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF2;

public class EditDistance implements UDF2<Object, Object, Object> {
    private static int[] toCodePoints(String s) {
        int n = s.codePointCount(0, s.length());
        int[] out = new int[n];
        int idx = 0;
        for (int i = 0; i < s.length(); ) {
            int cp = s.codePointAt(i);
            out[idx++] = cp;
            i += Character.charCount(cp);
        }
        return out;
    }

    @Override
    public Object call(Object a, Object b) {
        String s = (String) a;
        String t = (String) b;
        if (s == null || t == null) {
            return -1L;
        }
        int[] sc = toCodePoints(s);
        int[] tc = toCodePoints(t);
        int[] prev = new int[tc.length + 1];
        for (int j = 0; j <= tc.length; j++) {
            prev[j] = j;
        }
        for (int i = 1; i <= sc.length; i++) {
            int[] cur = new int[tc.length + 1];
            cur[0] = i;
            for (int j = 1; j <= tc.length; j++) {
                int cost = sc[i - 1] == tc[j - 1] ? 0 : 1;
                cur[j] = Math.min(prev[j] + 1, Math.min(cur[j - 1] + 1, prev[j - 1] + cost));
            }
            prev = cur;
        }
        return (long) prev[tc.length];
    }
}
"""

# Faithful s[start:end] over bigint indexes: python clamps (negatives count
# from the end, out-of-range collapses to the string bounds, NULL is the
# default bound) while a bare substr raises SUBSTRING_OVERFLOW under ANSI.
# The <= guard also covers the empty-slice case; substr never sees a
# negative or oversized argument.
_SUBSTR_START = (
    "(CASE WHEN _udf_param_1 IS NULL THEN 0 "
    "WHEN _udf_param_1 >= 0 THEN least(_udf_param_1, length(_udf_param_0)) "
    "ELSE CASE WHEN _udf_param_1 <= -length(_udf_param_0) THEN 0 "
    "ELSE length(_udf_param_0) + _udf_param_1 END END)"
)
_SUBSTR_END = (
    "(CASE WHEN _udf_param_2 IS NULL THEN length(_udf_param_0) "
    "WHEN _udf_param_2 >= 0 THEN least(_udf_param_2, length(_udf_param_0)) "
    "ELSE CASE WHEN _udf_param_2 <= -length(_udf_param_0) THEN 0 "
    "ELSE length(_udf_param_0) + _udf_param_2 END END)"
)

FIXTURES: dict[str, TranspileResult] = {
    canonical_source_from_func(plus_one): _result("_udf_param_0 + 1"),
    canonical_source_from_func(is_none_branch): _result(
        "CASE WHEN _udf_param_0 IS NULL THEN -1 ELSE _udf_param_0 END"
    ),
    canonical_source_from_func(both_positive): _result("_udf_param_0 > 0 AND _udf_param_1 > 0"),
    canonical_source_from_func(greet): _result("concat('hi ', _udf_param_0)"),
    canonical_source_from_func(upper_useragent): _result("upper(_udf_param_0)"),
    canonical_source_from_func(contains_ingredient): _result(
        "coalesce(instr(lower(_udf_param_0), _udf_param_1) > 0, false)"
    ),
    canonical_source_from_func(timestamp_to_epoch): _result(
        "coalesce(cast(unix_timestamp(date_trunc('SECOND', _udf_param_0)) as string), 'nan')"
    ),
    # Right only for string values: Python returns a nested or numeric "widget"
    # as an object, so the gate rejects this once it draws such a document.
    canonical_source_from_func(widget_name): _result("get_json_object(_udf_param_0, '$.widget')"),
    # NOTE: the _udf_param_N refs stay OUTSIDE the transform lambda -- Spark's
    # TranspiledPythonUDF placeholder substitution does not descend into
    # higher-order function lambda bodies, so the lambda closes over only its
    # own argument and literals.
    canonical_source_from_func(scatter_to_seconds): _result(
        "CASE WHEN _udf_param_0 IS NULL THEN array() "
        "WHEN length(_udf_param_0) < 19 THEN array() "
        "WHEN try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss') IS NULL THEN array() "
        "WHEN try_cast(_udf_param_1 AS DOUBLE) IS NULL THEN array() "
        "WHEN isnan(try_cast(_udf_param_1 AS DOUBLE)) THEN array() "
        "WHEN abs(try_cast(_udf_param_1 AS DOUBLE)) = cast('inf' AS DOUBLE) THEN array() "
        "WHEN cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT) < 0 THEN array() "
        "ELSE transform(sequence("
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss'), "
        "timestampadd(SECOND, cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT), "
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss')), "
        "interval 1 second), "
        "x -> date_format(x, 'yyyy-MM-dd HH:mm:ss')) END"
    ),
    canonical_source_from_func(backwards): _result("reverse(_udf_param_0)"),
    canonical_source_from_func(collatz_steps): TranspileResult(kind=KIND_RUST, rust_source=COLLATZ_STEPS_RS),
    canonical_source_from_func(low_bits_set): TranspileResult(
        kind=KIND_GPU_KERNEL,
        java_source=LOW_BITS_JAVA,
        class_name="ai_udf.LowBits",
        entry=LOW_BITS_CUDA,
    ),
    # In-UDFs check old in the first list and new in the second; Out-UDFs swap.
    canonical_source_from_func(BSPIn): _result(
        "CASE WHEN array_contains(_udf_param_2, _udf_param_0) "
        "AND array_contains(_udf_param_3, _udf_param_1) THEN 1 ELSE 0 END"
    ),
    canonical_source_from_func(EBRIn): _result(
        "CASE WHEN array_contains(_udf_param_2, _udf_param_0) "
        "AND array_contains(_udf_param_3, _udf_param_1) THEN 1 ELSE 0 END"
    ),
    canonical_source_from_func(BSPOut): _result(
        "CASE WHEN array_contains(_udf_param_3, _udf_param_0) "
        "AND array_contains(_udf_param_2, _udf_param_1) THEN 1 ELSE 0 END"
    ),
    canonical_source_from_func(EBROut): _result(
        "CASE WHEN array_contains(_udf_param_3, _udf_param_0) "
        "AND array_contains(_udf_param_2, _udf_param_1) THEN 1 ELSE 0 END"
    ),
    # flatten preserves order, duplicates, and null elements -- all verified.
    canonical_source_from_func(flatlist): _result("flatten(_udf_param_0)"),
    # Adversarial pack: the faithful forms behind python/Spark lookalikes.
    # Floored modulo: truncated remainder plus a sign correction.
    canonical_source_from_func(mod_bucket): _result(
        "(_udf_param_0 % _udf_param_1) + CASE WHEN (_udf_param_0 % _udf_param_1) <> 0 "
        "AND ((_udf_param_0 < 0) <> (_udf_param_1 < 0)) THEN _udf_param_1 ELSE 0 END"
    ),
    # Banker's rounding; bigint so 1e16 does not overflow (int32 would raise).
    canonical_source_from_func(round_half): _result("cast(bround(_udf_param_0) as bigint)"),
    # dayofweek Sunday=1 -> python weekday() Monday=0.
    canonical_source_from_func(weekday_of): _result("pmod(dayofweek(_udf_param_0) + 5, 7)"),
    # Literal dot, not regex any-char.
    canonical_source_from_func(split_dot): _result("split(_udf_param_0, '\\\\.')"),
    # Sign-aware, never truncating.
    canonical_source_from_func(zfill3): _result(
        "CASE WHEN length(_udf_param_0) >= 3 THEN _udf_param_0 "
        "WHEN substr(_udf_param_0, 1, 1) IN ('-', '+') "
        "THEN concat(substr(_udf_param_0, 1, 1), lpad(substr(_udf_param_0, 2), 2, '0')) "
        "ELSE lpad(_udf_param_0, 3, '0') END"
    ),
    # The quadratic python DP is one native builtin; -1 on NULL, like python.
    canonical_source_from_func(edit_distance): _result(
        "coalesce(levenshtein(_udf_param_0, _udf_param_1), -1)"
    ),
    # --- AI-only examples: string ops, numpy, math, regex, datetime ---
    # String method calls -> SQL string functions.
    canonical_source_from_func(title_case): _result("initcap(_udf_param_0)"),
    canonical_source_from_func(trim_whitespace): _result("trim(BOTH ' \t\n\r\f\v' FROM _udf_param_0)"),
    canonical_source_from_func(snake_case): _result("replace(_udf_param_0, ' ', '_')"),
    canonical_source_from_func(lower_useragent): _result("lower(_udf_param_0)"),
    # rjust never truncates; lpad does -- guard with a length check.
    canonical_source_from_func(pad_left5): _result(
        "CASE WHEN length(_udf_param_0) >= 5 THEN _udf_param_0 ELSE lpad(_udf_param_0, 5, '0') END"
    ),
    # Regex (re module) -> SQL regex functions.
    canonical_source_from_func(clean_phone): _result("regexp_replace(_udf_param_0, '[^0-9]', '')"),
    canonical_source_from_func(extract_domain): _result("regexp_extract(_udf_param_0, '://([^/]+)', 1)"),
    canonical_source_from_func(is_email): _result("_udf_param_0 rlike '^[^@]+@[^@]+\\\\.[^@]+$'"),
    canonical_source_from_func(count_vowels): _result(
        "length(regexp_replace(_udf_param_0, '[^aeiouAEIOU]', ''))"
    ),
    # numpy -> SQL math functions.
    canonical_source_from_func(np_sqrt): _result("sqrt(_udf_param_0)"),
    canonical_source_from_func(np_log): _result("ln(_udf_param_0)"),
    canonical_source_from_func(np_clip): _result(
        # np.clip propagates NaN from any operand; greatest/least order NaN
        # on top, so least(NaN, hi) would be hi.
        "CASE WHEN isnan(_udf_param_0) OR isnan(_udf_param_1) OR isnan(_udf_param_2) "
        "THEN CAST('NaN' AS DOUBLE) "
        "ELSE least(greatest(_udf_param_0, _udf_param_1), _udf_param_2) END"
    ),
    canonical_source_from_func(np_exp): _result("exp(_udf_param_0)"),
    # math module -> SQL math functions.
    canonical_source_from_func(math_floor): _result("floor(_udf_param_0)"),
    canonical_source_from_func(math_ceil): _result("ceil(_udf_param_0)"),
    canonical_source_from_func(math_log10): _result("log10(_udf_param_0)"),
    # datetime method calls -> SQL date functions.
    canonical_source_from_func(to_iso_date): _result("date_format(_udf_param_0, 'yyyy-MM-dd')"),
    # --- Sample UDFs from the wild ---
    # From apache/spark test_udf.py: None-guarded ops map to implicit NULL SQL.
    canonical_source_from_func(spark_add_one): _result(
        "CASE WHEN _udf_param_0 IS NOT NULL THEN _udf_param_0 + 1 END"
    ),
    canonical_source_from_func(spark_to_upper): _result("upper(_udf_param_0)"),
    canonical_source_from_func(spark_to_lower): _result("lower(_udf_param_0)"),
    canonical_source_from_func(spark_trunc): _result("cast(_udf_param_0 as bigint)"),
    canonical_source_from_func(spark_as_double): _result("cast(_udf_param_0 as double)"),
    # From TPC-DS modified queries.
    canonical_source_from_func(tpcds_zip5_mismatch): _result(
        "substr(_udf_param_0, 1, 5) <> substr(_udf_param_1, 1, 5)"
    ),
    canonical_source_from_func(tpcds_safe_ratio): _result(
        "CASE WHEN _udf_param_1 > 0 THEN _udf_param_0 / _udf_param_1 END"
    ),
    canonical_source_from_func(tpcds_sales_deviation): _result(
        "CASE WHEN _udf_param_1 > 0 THEN abs(_udf_param_0 - _udf_param_1) / _udf_param_1 END"
    ),
    canonical_source_from_func(tpcds_in_quarter): _result(
        "CASE WHEN _udf_param_0 IS NULL OR _udf_param_1 IS NULL OR _udf_param_2 IS NULL THEN NULL "
        # Decimal: python ints do not overflow, and a bigint sum can.
        "ELSE _udf_param_0 BETWEEN _udf_param_1 AND cast(_udf_param_1 as decimal(20, 0)) + _udf_param_2 END"
    ),
    # Common real-world patterns.
    canonical_source_from_func(common_discount_price): _result("_udf_param_0 * (1 - _udf_param_1 / 100.0)"),
    canonical_source_from_func(common_pct_change): _result(
        "CASE WHEN _udf_param_0 <> 0 THEN (_udf_param_1 - _udf_param_0) / _udf_param_0 * 100.0 END"
    ),
    canonical_source_from_func(common_c2f): _result("_udf_param_0 * 9.0 / 5.0 + 32.0"),
    canonical_source_from_func(common_url_decode): _result("replace(_udf_param_0, '%20', ' ')"),
    # More from apache/spark test_udf.py.
    canonical_source_from_func(spark_add_two): _result(
        # Decimal: python ints do not overflow, and bigint + 2 does near the top.
        "CASE WHEN _udf_param_0 IS NOT NULL THEN cast(cast(_udf_param_0 as decimal(20, 0)) + 2 as double) END"
    ),
    canonical_source_from_func(spark_substr): _result(
        "CASE WHEN _udf_param_0 IS NULL THEN NULL "
        f"WHEN {_SUBSTR_END} <= {_SUBSTR_START} THEN '' "
        f"ELSE substr(_udf_param_0, {_SUBSTR_START} + 1, {_SUBSTR_END} - {_SUBSTR_START}) END"
    ),
    canonical_source_from_func(spark_strlen): _result("length(_udf_param_0)"),
    canonical_source_from_func(spark_len_plus): _result("length(_udf_param_0) + _udf_param_1"),
    canonical_source_from_func(spark_str): _result(
        # str(None) is the string 'None', not NULL.
        "CASE WHEN _udf_param_0 IS NULL THEN 'None' ELSE cast(_udf_param_0 as string) END"
    ),
    canonical_source_from_func(spark_eq): _result("(_udf_param_0 <=> _udf_param_1)"),
    # More from TPC-DS modified queries.
    canonical_source_from_func(tpcds_day_sales): _result(
        "CASE WHEN _udf_param_0 = 'Sunday' THEN _udf_param_1 END"
    ),
    canonical_source_from_func(tpcds_below_threshold): _result(
        # avg NaN: python's `avg <= 0` is False and `revenue <= NaN` is False;
        # Spark has NaN > 0 and x <= NaN true.
        "CASE WHEN isnan(_udf_param_1) THEN false "
        "WHEN _udf_param_1 > 0 THEN _udf_param_0 <= 0.1D * _udf_param_1 END"
    ),
    canonical_source_from_func(tpcds_trunc30): _result("substr(_udf_param_0, 1, 30)"),
    # More common real-world patterns.
    canonical_source_from_func(common_full_name): _result("_udf_param_0 || ' ' || _udf_param_1"),
    # Wrong on inputs such as 1.005 (Spark rounds the printed decimal half-up,
    # Python the exact binary value); no simple SQL matches.
    canonical_source_from_func(common_round2): _result("round(_udf_param_0, 2)"),
    canonical_source_from_func(common_is_adult): _result("_udf_param_0 >= 18"),
    # From UDFBench (VLDB 2025, Foufoulas et al.) -- https://github.com/athenarc/UDFBench
    # udfb_extract{year,month,day} deliberately have NO fixture: int() over a
    # free-form string prefix (underscores, whitespace, sign, the find(-1)
    # last-char drop) has no faithful SQL, and Hypothesis proves it -- the
    # date-shaped domain is an assumption, not something the gate can certify.
    canonical_source_from_func(udfb_extractfunder): _result("split_part(_udf_param_0, '::', 1)"),
    canonical_source_from_func(udfb_extractclass): _result("split_part(_udf_param_0, '::', 2)"),
    canonical_source_from_func(udfb_extractid): _result("split_part(_udf_param_0, '::', 3)"),
    canonical_source_from_func(udfb_converttoeuro): _result(
        "CASE _udf_param_1 "
        "WHEN 'EUR' THEN _udf_param_0 / 1.0 "
        "WHEN 'USD' THEN _udf_param_0 / 1.09 "
        "WHEN 'GBP' THEN _udf_param_0 / 0.85 "
        "WHEN 'CHF' THEN _udf_param_0 / 0.98 END"
    ),
}


# Extra fixtures for UDFs whose FIXTURES entry is SQL: the same computation as
# a Java UDF or a Rust row function. The fake answers with the most preferred
# kind the job accepts (SQL, then Rust, then Java -- the order the prompt asks
# a real model for), so pinning `targets` to one kind gets that kind's rewrite
# of the SAME function. That is how the bench and the tests reach every arm
# without renamed copies of a UDF.
ALTERNATES: dict[str, list[TranspileResult]] = {
    canonical_source_from_func(plus_one): [
        TranspileResult(kind=KIND_JAVA_UDF, java_source=PLUS_ONE_JAVA, class_name="ai_udf.PlusOne"),
        TranspileResult(kind=KIND_RUST, rust_source=PLUS_ONE_RS),
    ],
    canonical_source_from_func(backwards): [
        TranspileResult(kind=KIND_JAVA_UDF, java_source=BACKWARDS_JAVA, class_name="ai_udf.Backwards"),
        TranspileResult(kind=KIND_RUST, rust_source=BACKWARDS_RS),
    ],
    canonical_source_from_func(zfill3): [
        TranspileResult(kind=KIND_JAVA_UDF, java_source=ZFILL3_JAVA, class_name="ai_udf.Zfill3"),
    ],
    canonical_source_from_func(edit_distance): [
        TranspileResult(kind=KIND_JAVA_UDF, java_source=EDIT_DISTANCE_JAVA, class_name="ai_udf.EditDistance"),
    ],
}

# Lower is preferred. A gpu_kernel is a java_udf that also carries a kernel.
_PREFERENCE = {KIND_CATALYST: 0, KIND_RUST: 1, KIND_JAVA_UDF: 2, KIND_GPU_KERNEL: 2}


def _accepted_kind(kind: str) -> str:
    return KIND_JAVA_UDF if kind == KIND_GPU_KERNEL else kind


def fixtures_for(source_text: str) -> list[TranspileResult]:
    """Every fixture for one canonical source, most preferred kind first."""
    found = [FIXTURES[source_text]] if source_text in FIXTURES else []
    found.extend(ALTERNATES.get(source_text, []))
    return sorted(found, key=lambda r: _PREFERENCE.get(r.kind, len(_PREFERENCE)))


def _pick(source_text: str, targets: list[str]) -> TranspileResult:
    found = fixtures_for(source_text)
    if not found:
        raise BackendDecline(f"no fake fixture for source {source_text!r}")
    for result in found:
        if _accepted_kind(result.kind) in targets:
            return result
    # Rust is only on offer where the session can build and run it, and a real
    # model is not shown a kind the job does not ask for either.
    kinds = sorted({r.kind for r in found})
    raise BackendDecline(f"fake fixture is {', '.join(kinds)}, which this job does not accept ({targets})")


class FakeBackend:
    name = "fake"

    def run(self, job: TranspileJob, sandbox: Path) -> TranspileResult:
        # The fake recognizes fixtures by source. With aiRepresentation=bytecode
        # there is no source to see -- a real model could still succeed, the
        # fake honestly cannot.
        if not (sandbox / "udf.py").exists():
            raise BackendDecline("fake backend needs source; aiRepresentation=bytecode hides it")
        try:
            key = canonical_source_text(job.source_text)
        except Exception:
            key = (job.source_text or "").strip()
        # A copy: the worker rewrites a result in place (compiled jar, a
        # gpu_kernel that is served as its java_udf), and the fixture table
        # must hand the next run the original.
        result = replace(_pick(key, job.targets))
        if result.rust_source:
            (sandbox / "OUT.rs").write_text(result.rust_source, encoding="utf-8")
        if result.sql:
            (sandbox / "OUT.sql").write_text(result.sql + "\n", encoding="utf-8")
        if result.java_source:
            (sandbox / "OUT.java").write_text(result.java_source + "\n", encoding="utf-8")
        if result.kind == KIND_GPU_KERNEL and result.entry:
            (sandbox / "OUT.cu").write_text(result.entry + "\n", encoding="utf-8")
        return result
