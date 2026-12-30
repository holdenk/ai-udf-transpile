# SPDX-License-Identifier: Apache-2.0
"""End-to-end demo: working rewrites and deliberate declines.

Run with a packaged Spark master:

    export SPARK_HOME=/path/to/spark-master
    export PYTHONPATH="$SPARK_HOME/python:$(echo $SPARK_HOME/python/lib/py4j-*-src.zip | awk '{print $1}')"
    export PYSPARK_PYTHON="$(pwd)/.venv/bin/python"   # workers must match the driver
    export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
    python examples/demo.py
"""

from __future__ import annotations

import datetime
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import KIND_LABELS, PY_TRANSPILERS_CONF, session_builder, wait_settled, wait_transpiled  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from pyspark.sql.types import (  # noqa: E402
    ArrayType,
    BooleanType,
    DataType,
    IntegerType,
    LongType,
    StringType,
)
from pyspark.sql.udf import UserDefinedFunction  # noqa: E402

from ai_udf_transpile import conf, enable, register_impl, shutdown  # noqa: E402
from ai_udf_transpile.backends import ai_backend  # noqa: E402
from ai_udf_transpile.backends.fake import (  # noqa: E402
    always_decline,
    backwards,
    both_positive,
    extract_domain,
    flatlist,
    is_none_branch,
    mod_bucket,
    round_half,
    split_dot,
    weekday_of,
    zfill3,
)
from ai_udf_transpile.catalog.sqlite import SqliteCatalog  # noqa: E402
from ai_udf_transpile.transpiler import get_catalog, served_kind  # noqa: E402


def plus_one(x: int) -> int:
    return x + 1


def greet(name: str) -> str:
    return "hi " + name


def upper_useragent(useragent: str) -> str:
    # SPARK-21935: this exact UDF OOM'd executors via Python worker memory
    # overhead; as Catalyst SQL there is no Python worker at all.
    return useragent.upper()


def contains_ingredient(text: str, needle: str) -> bool:
    # The boolean NULL trap: python returns False for a NULL input, so the
    # rewrite must coalesce -- instr(...) > 0 alone returns NULL, which only
    # "looks gucci" inside WHERE clauses.
    return text is not None and needle in text.lower()


def timestamp_to_epoch(ts: datetime) -> str:
    # Scalar modernization of the pandas_udf t.dt.strftime("%s").apply(str)
    # over NYC taxi tpep_pickup_datetime: on NaT the pandas version yields
    # NaN and .apply(str) makes it 'nan' -- a faithful rewrite must too.
    # Also: python drops microseconds *before* epoch conversion, so the SQL
    # needs date_trunc('SECOND', ...) or pre-1970 fractional times are 1s off.
    return "nan" if ts is None else ts.strftime("%s")


def scatter_to_seconds(start_text: str, dur_text: str) -> list[str]:
    # Every failure path (null/short/unparseable start, non-numeric/NaN/inf/
    # negative duration) returns [] via the bare except, and the loop is
    # range(0, secs + 1) -- off-by-one bait. First array<string> return: the
    # SQL keeps _udf_param_N refs outside the transform lambda (placeholder
    # substitution does not descend into higher-order function lambdas).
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


LAC_BSP = ["14503", "13403", "11518", "1452", "1343", "1518"]
LAC_MID = ["14506", "1462"]


def BSPIn(prev_lac: str, cur_lac: str, bsp_lacs: list[str], mid_lacs: list[str]) -> int:
    # Rewritten from a pasted telecom UDF whose condition was written as
    #   old_lac in lac_lst_bsp & new_lac in lac_lst_mid
    # which raises TypeError on EVERY row: `&` binds tighter than `in` and
    # comparisons chain, so it parses as
    #   old_lac in (lac_lst_bsp & new_lac) in lac_lst_mid   # list & str -> TypeError
    # `and` is the intent. First array<string> *input* params: the lists
    # arrive as F.array(F.lit(...)) columns at the call site.
    return 1 if prev_lac in bsp_lacs and cur_lac in mid_lacs else 0


def pymap_to_json(mapping: dict[str, str]) -> str:
    import ast
    import json

    if mapping is None:
        return None
    out = {}
    for key, val in mapping.items():
        try:
            out[key] = json.loads(val)
        except Exception:
            try:
                out[key] = ast.literal_eval(val)
            except Exception:
                out[key] = val
    return json.dumps(out)


def untyped(x):
    return x + 1


def uses_helper(x: int) -> int:
    return plus_one(x)


def kms_encrypt(text: str, key_id: str) -> str:
    # The canonical untranspilable UDF: an AWS KMS Encrypt call per row.
    # There is no Catalyst equivalent -- the ciphertext comes from the
    # service and is non-deterministic (the same plaintext encrypts
    # differently every call), so any backend SQL "rewrite" is a
    # hallucination. Verification requires at least one successful python
    # evaluation. With boto3 absent, every call raises ImportError and it
    # fails closed; with boto3 present but credential-less, the None guard
    # below supplies that one success and the rest is raise+value -- see
    # the KMS section of main() for the full story.
    import base64

    import boto3

    if text is None:
        return None
    client = boto3.client("kms", region_name="us-west-2")
    resp = client.encrypt(KeyId=key_id, Plaintext=text.encode("utf-8"))
    return base64.b64encode(resp["CiphertextBlob"]).decode("utf-8")


_TIMEOUTS: list[str] = []


def wait_for_hit(desc: str, func: Callable[..., Any], rtype: DataType) -> UserDefinedFunction:
    """wait_transpiled, recording a miss so main() can exit non-zero (run_demos.sh keys on it)."""
    udf = wait_transpiled(func, rtype)
    if not udf.transpiled:
        _TIMEOUTS.append(desc)
    return udf


def wait_for_decline(func: Callable[..., Any]) -> sqlite3.Row:
    """func's settled row; one that is neither failed nor registered by a human is recorded as a miss."""
    row = wait_settled(func)
    assert row is not None  # the caller just queued it
    if row["status"] != "failed" and row["origin"] != "human":
        _TIMEOUTS.append(f"{func.__name__}: wanted failed, still {row['status']}")
    return row


def main() -> int:
    spark = (
        session_builder("ai-udf-transpile-demo", "local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    sqlite = os.environ.get("AI_UDF_TRANSPILE_SQLITE") or os.path.join(
        tempfile.mkdtemp(prefix="ai-udf-demo-"), "cache.sqlite"
    )
    enable(spark, sqlite_path=sqlite, backend=ai_backend(spark), inline_worker=True)
    catalog = cast(SqliteCatalog, get_catalog())
    spark.conf.set(PY_TRANSPILERS_CONF, "ai")
    # greet/upper/zfill raise on NULL, and those parameters are text.
    conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)
    # Opt in to real-row sampling (off by default) for the sampling section below.
    conf.set_value(conf.SAMPLING, "true", spark)

    print("=== WORKING CASES (Hypothesis-verified) ===")
    df = spark.createDataFrame([(1,), (41,), (None,)], ["x"])

    for func, rtype in [
        (plus_one, LongType()),
        (is_none_branch, LongType()),
    ]:
        first = UserDefinedFunction(func, rtype)
        print(f"{func.__name__}: first call transpiled={bool(first.transpiled)} (cache miss -> Python)")
        # wait for the inline worker
        second = wait_for_hit(f"{func.__name__} cache hit", func, rtype)
        print(f"{func.__name__}: second call transpiled={bool(second.transpiled)} (cache hit)")
        rows = df.filter("x is not null").select(second("x").alias("r")).collect()
        print(f"{func.__name__}: results={[r[0] for r in rows]}")

    g = wait_for_hit("g not transpiled", greet, StringType())
    names = spark.createDataFrame([("bo",), ("holden",)], ["name"])
    greet_rows = [r[0] for r in names.select(g("name")).collect()]
    print(f"greet: transpiled={bool(g.transpiled)} results={greet_rows}")

    ua = wait_for_hit("ua not transpiled", upper_useragent, StringType())
    uas = spark.createDataFrame([("Mozilla/5.0 (Windows NT 10.0; Win64; x64)",)], ["ua"])
    print(
        f"upper_useragent (SPARK-21935): transpiled={bool(ua.transpiled)} "
        f"results={[r[0] for r in uas.select(ua('ua')).collect()]}"
    )

    ci = wait_for_hit("ci not transpiled", contains_ingredient, BooleanType())
    recipes = spark.createDataFrame(
        [("2 cups flour, 1 tsp salt", "salt"), ("100% whole wheat", "%"), (None, "salt")],
        ["recipe", "ingredient"],
    )
    print(
        f"contains_ingredient: transpiled={bool(ci.transpiled)} "
        f"results={[r[0] for r in recipes.select(ci('recipe', 'ingredient')).collect()]} "
        "(NULL recipe -> False, never NULL)"
    )

    # Timestamp inputs are gated out by default; opt in for this one.
    conf.set_value(conf.INPUT_CATEGORIES, "numeric,string,bool,binary,map,timestamp", spark)
    te = wait_for_hit("te not transpiled", timestamp_to_epoch, StringType())
    pickups = spark.createDataFrame(
        [
            (datetime.datetime(2015, 1, 1, 0, 12, 0),),
            (datetime.datetime(1969, 12, 31, 23, 59, 59),),
            (None,),
        ],
        ["tpep_pickup_datetime"],
    )
    stamped = pickups.select(te("tpep_pickup_datetime").alias("timestamp_copy"))
    print(
        f"timestamp_to_epoch: transpiled={bool(te.transpiled)} "
        f"results={[r[0] for r in stamped.collect()]} "
        f"distinct_count={stamped.distinct().count()} (NULL -> 'nan', like the pandas original)"
    )

    # Array inputs are gated out by default; opt in for the LAC-membership UDF.
    conf.set_value(conf.INPUT_CATEGORIES, "numeric,string,bool,binary,map,timestamp,array", spark)
    lac = spark.createDataFrame(
        [
            ("14503", "14506"),  # in bsp, in mid -> 1
            ("14503", "99999"),  # in bsp, not mid -> 0
            ("99999", "14506"),  # not bsp, in mid -> 0
            (None, "14506"),  # null old_lac -> 0
        ],
        ["OLD_LAC", "NEW_LAC"],
    )
    # Same call-site shape as the original: the lists arrive as array columns.
    lac = lac.withColumn("bsp", F.array(*[F.lit(x) for x in LAC_BSP]))
    lac = lac.withColumn("mid", F.array(*[F.lit(x) for x in LAC_MID]))
    bi = UserDefinedFunction(BSPIn, IntegerType())
    first_rows = [r[0] for r in lac.select(bi("OLD_LAC", "NEW_LAC", "bsp", "mid")).collect()]
    print(
        f"BSPIn: first call transpiled={bool(bi.transpiled)} results={first_rows} "
        "(miss -> Python, rows sampled)"
    )
    bi = wait_for_hit("BSPIn not transpiled", BSPIn, IntegerType())
    print(
        f"BSPIn (array<string> inputs): transpiled={bool(bi.transpiled)} "
        f"results={[r[0] for r in lac.select(bi('OLD_LAC', 'NEW_LAC', 'bsp', 'mid')).collect()]}"
    )

    print()
    print("=== ADVERSARIAL PACK (python/Spark lookalikes, battery-verified rewrites) ===")
    # Each of these has a tempting naive rewrite that verification REJECTS:
    #   x % y        -> Spark `%` truncates, python floors (pmod fails for y<0)
    #   round(x)     -> Spark round is half-up, python is banker's
    #   t.weekday()  -> dayofweek is Sunday=1, python is Monday=0
    #   s.zfill(3)   -> lpad truncates and pads before the sign
    # split_dot's s.split('.') regex trap is exercised by tests/test_adversarial.py;
    # in this demo it lands in NOT WORKING below (array return, gate before hook).
    mods = spark.createDataFrame(
        [(7, 3), (-7, 3), (7, -3), (-7, -3)],
        "value bigint, modulus bigint",
    )
    mb = UserDefinedFunction(mod_bucket, LongType())
    first_rows = [r[0] for r in mods.select(mb("value", "modulus")).collect()]
    print(f"mod_bucket: first call transpiled={bool(mb.transpiled)} results={first_rows} (miss -> Python)")
    mb = wait_for_hit("mod_bucket not transpiled", mod_bucket, LongType())
    print(
        f"mod_bucket (floored modulo): transpiled={bool(mb.transpiled)} "
        f"results={[r[0] for r in mods.select(mb('value', 'modulus')).collect()]} "
        "(naive `%` and pmod both rejected)"
    )

    halves = spark.createDataFrame([(0.5,), (2.5,), (3.5,), (-2.5,), (1e16,)], ["x"])
    rh = wait_for_hit("rh not transpiled", round_half, LongType())
    print(
        f"round_half (banker's rounding): transpiled={bool(rh.transpiled)} "
        f"results={[r[0] for r in halves.select(rh('x')).collect()]} "
        "(half-up round rejected; bround + bigint cast)"
    )

    days = spark.createDataFrame(
        [(datetime.datetime(2026, 9, 21),), (datetime.datetime(2026, 9, 27),)],  # Monday, Sunday
        ["t"],
    )
    wd = wait_for_hit("wd not transpiled", weekday_of, LongType())
    print(
        f"weekday_of (Monday=0): transpiled={bool(wd.transpiled)} "
        f"results={[r[0] for r in days.select(wd('t')).collect()]} (bare dayofweek rejected)"
    )

    zins = spark.createDataFrame([("5",), ("-5",), ("+7",), ("abcd",)], ["s"])
    zf = wait_for_hit("zf not transpiled", zfill3, StringType())
    print(
        f"zfill3 (sign-aware, never truncates): transpiled={bool(zf.transpiled)} "
        f"results={[r[0] for r in zins.select(zf('s')).collect()]} (bare lpad rejected)"
    )

    print()
    print("=== REAL-ROW SAMPLING (string inputs feed Hypothesis) ===")
    # First call is a cache miss: it runs as a Python UDF, and the real string
    # arguments are sampled into the catalog so the verifier sees realistic
    # URLs instead of only random strings (which would let a wrong regex pass
    # vacuously).
    urls = spark.createDataFrame(
        [("https://spark.apache.org/docs",), ("http://example.com/a?b=1",)],
        ["url"],
    )
    w = UserDefinedFunction(extract_domain, StringType())
    first_rows = [r[0] for r in urls.select(w("url")).collect()]
    print(f"extract_domain: first call transpiled={bool(w.transpiled)} results={first_rows} (miss -> Python)")
    w = wait_for_hit("extract_domain not transpiled", extract_domain, StringType())
    sampled = catalog._conn.execute("SELECT args_json FROM samples").fetchall()
    print(f"extract_domain: sampled real rows={len(sampled)} e.g. {sampled[0][0] if sampled else None}")
    print(
        f"extract_domain: transpiled={bool(w.transpiled)} "
        f"results={[r[0] for r in urls.select(w('url')).collect()]} (verified against samples)"
    )

    print()
    print("=== JAVA UDF TARGET (compiled on the driver, Hypothesis-verified) ===")
    conf.set_value(conf.TARGETS, "java_udf", spark)  # only a Java UDF is asked for, or accepted
    bw = wait_for_hit("bw not transpiled", backwards, StringType())
    conf.set_value(conf.TARGETS, conf.DEFAULTS[conf.TARGETS], spark)
    bw_rows = [r[0] for r in names.select(bw("name")).collect()]
    # Labeled by what was served. On a reused catalog an earlier SQL rewrite
    # of backwards keeps the main key; this block gets its own Java twin.
    bw_kind = KIND_LABELS.get(served_kind(bw) or "", "not served")
    print(f"backwards: transpiled={bool(bw.transpiled)} results={bw_rows} ({bw_kind} from cache)")

    b = wait_for_hit("b not transpiled", both_positive, BooleanType())
    pairs = spark.createDataFrame([(1, 2), (-1, 2)], ["a", "b"])
    print(
        f"both_positive: transpiled={bool(b.transpiled)} "
        f"results={[r[0] for r in pairs.select(b('a', 'b')).collect()]}"
    )

    print()
    print("=== HUMAN-PROVIDED IMPL (register_impl) ===")

    def times_ten(x: int) -> int:
        return x * 10

    register_impl(
        spark,
        times_ten,
        kind="catalyst",
        catalyst_sql="_udf_param_0 * 10",
        return_type=LongType(),
    )
    t = UserDefinedFunction(times_ten, LongType())
    print(f"times_ten: transpiled={bool(t.transpiled)} (human impl, Hypothesis-verified)")
    print(f"times_ten: results={[r[0] for r in df.filter('x is not null').select(t('x')).collect()]}")

    print()
    print("=== NOT WORKING / BY-DESIGN DECLINES ===")

    u = UserDefinedFunction(untyped, LongType())
    print(
        f"untyped UDF: transpiled={bool(u.transpiled)}, catalog rows={catalog.count()} "
        "(no type annotations -> never queued)"
    )

    h = UserDefinedFunction(uses_helper, LongType())
    print(
        f"closure over a Python function: transpiled={bool(h.transpiled)} (cannot key captures -> declined)"
    )

    # Array-return UDFs: Spark's transpiler attaches only numeric/string/
    # bool/binary return types, and that gate runs BEFORE any registered
    # transpiler -- so our hook is never consulted for these: nothing queues,
    # nothing fills, and no rewrite (however faithful) can ride
    # TranspiledPythonUDF. The decline is upstream and structural, not a
    # backend decision. register_impl below still verifies array-return SQL
    # (verification never attaches), which is how the wrong-rewrite battery
    # still covers the scatter_to_seconds/flatlist fixtures; split_dot's regex
    # trap is covered directly by tests/test_adversarial.py.
    starts = spark.createDataFrame(
        [
            ("2015-01-01 00:00:00", "2"),
            ("2015-12-31 23:59:59", "2"),  # year rollover
            ("2015-01-01", "5"),  # short start -> []
            (None, "2"),  # null start -> []
        ],
        ["start", "duration"],
    )
    sc = UserDefinedFunction(scatter_to_seconds, ArrayType(StringType()))
    print(
        f"scatter_to_seconds (array<string> return): transpiled={bool(sc.transpiled)} "
        f"results={[r[0] for r in starts.select(sc('start', 'duration')).collect()]} "
        "(upstream return-type gate: hook never runs, stays interpreted)"
    )
    nested = spark.createDataFrame(
        [
            ([["a", "b"], ["c"]],),
            ([["a", None], ["b"]],),  # null element survives
            ([["x", "y"], ["x"]],),  # duplicate survives
        ],
        "s array<array<string>>",
    )
    fl = UserDefinedFunction(flatlist, ArrayType(StringType()))
    print(
        f"flatlist (array<array<string>> input): transpiled={bool(fl.transpiled)} "
        f"results={[r[0] for r in nested.select(fl('s')).collect()]} (same gate: input is fine, "
        "the return type is not)"
    )
    dots = spark.createDataFrame([("a.b",), ("no.dot.here.really",), ("plain",)], ["s"])
    sd = UserDefinedFunction(split_dot, ArrayType(StringType()))
    print(
        f"split_dot (regex trap): transpiled={bool(sd.transpiled)} "
        f"results={[r[0] for r in dots.select(sd('s')).collect()]} "
        "(faithful rewrite is split(s, '\\\\.') but it cannot attach)"
    )

    UserDefinedFunction(always_decline, LongType())
    row = wait_for_decline(always_decline)
    print(
        f"always_decline: status={row['status']} origin={row['origin']} backend={row['backend']} "
        f"error={row['error']!r} (declined -> failed, cooldown applies)"
    )
    before = catalog.count()
    UserDefinedFunction(always_decline, LongType())
    print(f"always_decline second call: catalog rows {before} -> {catalog.count()} (cooldown, no re-queue)")

    # boto3 KMS encryption: untranspilable by nature (service call per row,
    # non-deterministic ciphertext). The type gate queues it (it is fully
    # annotated) and the backend declines. The hallucination story depends
    # on the environment: without boto3, python raises ImportError on every
    # example and verification fails closed. With boto3 installed but no
    # credentials, the NULL guard row (text is None -> None) supplies the
    # one successful python evaluation the vacuous-pass guard requires, and
    # base64(NULL)=NULL matches it -- every other row is a "python raise +
    # sql value" allowance, so the differential gate ACCEPTS the rewrite.
    # Black-box verification cannot refute a service-calling UDF when the
    # service can never succeed in the verification env; both outcomes are
    # shown, and only the first is the intended fail-closed story.
    UserDefinedFunction(kms_encrypt, StringType())
    row = wait_for_decline(kms_encrypt)
    # A rerun on the same cache already holds the register_impl row below.
    if row["origin"] == "human":
        print(f"kms_encrypt: status={row['status']} origin=human (registered by an earlier run)")
    else:
        print(
            f"kms_encrypt (boto3 KMS per row): status={row['status']} origin={row['origin']} "
            f"backend={row['backend']} error={row['error']!r} (declined -> failed, cooldown applies)"
        )
    try:
        register_impl(
            spark,
            kms_encrypt,
            kind="catalyst",
            catalyst_sql="base64(_udf_param_0)",  # hallucinated "encryption"
            return_type=StringType(),
        )
    except ValueError as exc:
        print(f"register_impl rejected hallucinated KMS rewrite (fail-closed): {str(exc)[:110]}...")
    else:
        print(
            "register_impl ACCEPTED the hallucinated KMS rewrite: boto3 is installed and "
            "no credentials exist, so the NULL-guard row gives verification its one "
            "successful python eval and every service-calling row is a python-raise + "
            "sql-value allowance. The gate is differential -- it cannot refute a "
            "service-calling UDF when the service cannot succeed here. Do not serve "
            "rewrites of service-calling UDFs from a verification env that cannot "
            "reach the service."
        )

    print()
    print("=== WRONG REWRITE REJECTED BY HYPOTHESIS ===")

    def plus_two(x: int) -> int:
        return x + 2

    try:
        register_impl(
            spark,
            plus_two,
            kind="catalyst",
            catalyst_sql="_udf_param_0 + 99",  # wrong on purpose
            return_type=LongType(),
        )
        print("BUG: wrong impl was accepted")
    except ValueError as exc:
        print(f"register_impl rejected wrong SQL: {exc}")

    # The classic "looks gucci but is not" rewrite: to_json type-checks and
    # eyeballs fine, but keeps values as strings, uses compact JSON spacing,
    # and Spark maps do not preserve Python's key insertion order.
    try:
        register_impl(
            spark,
            pymap_to_json,
            kind="catalyst",
            catalyst_sql="to_json(_udf_param_0)",
            return_type=StringType(),
        )
        print("BUG: naive to_json was accepted")
    except ValueError as exc:
        print(f"register_impl rejected naive to_json for pymap_to_json (map input): {exc}")

    # The boolean NULL trap: fine inside WHERE (NULL filters like false),
    # wrong as a selected column.
    try:
        register_impl(
            spark,
            contains_ingredient,
            kind="catalyst",
            catalyst_sql="instr(lower(_udf_param_0), _udf_param_1) > 0",
            return_type=BooleanType(),
        )
        print("BUG: naive instr was accepted")
    except ValueError as exc:
        print(f"register_impl rejected naive instr for contains_ingredient: {exc}")

    # Guard-complete but wrong rewrites of scatter_to_seconds, so only the
    # specific trap remains (a guard-less variant would be caught by the
    # built-in examples before the interesting part is even reached).
    scatter_faithful = (
        "CASE WHEN _udf_param_0 IS NULL THEN array() "
        "WHEN length(_udf_param_0) < 19 THEN array() "
        "WHEN try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss') IS NULL "
        "THEN array() "
        "WHEN try_cast(_udf_param_1 AS DOUBLE) IS NULL THEN array() "
        "WHEN isnan(try_cast(_udf_param_1 AS DOUBLE)) THEN array() "
        "WHEN abs(try_cast(_udf_param_1 AS DOUBLE)) = cast('inf' AS DOUBLE) THEN array() "
        "WHEN cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT) < 0 THEN array() "
        "ELSE transform(sequence("
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss'), "
        "timestampadd(SECOND, cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT), "
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss')), "
        "interval 1 second), x -> date_format(x, 'yyyy-MM-dd HH:mm:ss')) END"
    )
    # The range(duration + 1) off-by-one: this rewrite stops one second short.
    # Caught by the cross-combined built-ins (a valid timestamp start paired
    # with a parseable duration -- the one-param-at-a-time built-ins never
    # produce that pair), with the real rows recorded earlier as a second
    # layer of defense.
    scatter_off_by_one = scatter_faithful.replace(
        "timestampadd(SECOND, cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT),",
        "timestampadd(SECOND, cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT) - 1,",
    )
    try:
        register_impl(
            spark,
            scatter_to_seconds,
            kind="catalyst",
            catalyst_sql=scatter_off_by_one,
            return_type=ArrayType(StringType()),
        )
        print("BUG: off-by-one scatter_to_seconds was accepted")
    except ValueError as exc:
        print(f"register_impl rejected off-by-one scatter_to_seconds: {exc}")

    # Value-correct but undeliverable: this transform lambda closes over
    # _udf_param_0, and TranspiledPythonUDF placeholder substitution does not
    # descend into lambda bodies -- the query would fail at analysis with
    # UNRESOLVED_COLUMN. Hypothesis (which binds params as plain columns)
    # passes it; the reconstruction smoke test does not.
    scatter_lambda_closing = scatter_faithful.replace(
        "ELSE transform(sequence("
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss'), "
        "timestampadd(SECOND, cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT), "
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss')), "
        "interval 1 second), x -> date_format(x, 'yyyy-MM-dd HH:mm:ss'))",
        "ELSE transform(sequence(0, cast(int(try_cast(_udf_param_1 AS DOUBLE)) AS INT)), "
        "i -> date_format(timestampadd(SECOND, i, "
        "try_to_timestamp(substr(_udf_param_0, 1, 19), 'yyyy-MM-dd HH:mm:ss')), "
        "'yyyy-MM-dd HH:mm:ss'))",
    )
    try:
        register_impl(
            spark,
            scatter_to_seconds,
            kind="catalyst",
            catalyst_sql=scatter_lambda_closing,
            return_type=ArrayType(StringType()),
        )
        print("BUG: lambda-closing scatter_to_seconds was accepted")
    except ValueError as exc:
        print(f"register_impl rejected lambda-closing scatter_to_seconds: {str(exc)[:140]}...")

    # BSPIn traps, in increasing subtlety. (a) Bare boolean without the CASE:
    # array_contains(arr, NULL) is NULL, but the python returns 0 on null
    # input -- caught by the built-in null examples.
    try:
        register_impl(
            spark,
            BSPIn,
            kind="catalyst",
            catalyst_sql="array_contains(_udf_param_2, _udf_param_0) "
            "AND array_contains(_udf_param_3, _udf_param_1)",
            return_type=IntegerType(),
        )
        print("BUG: bare-boolean BSPIn was accepted")
    except ValueError as exc:
        print(f"register_impl rejected bare-boolean BSPIn (NULL vs 0): {exc}")

    # (b) OR instead of AND -- caught by the cross-combined built-ins (an
    # old_lac that is in the list paired with a new_lac that is not).
    try:
        register_impl(
            spark,
            BSPIn,
            kind="catalyst",
            catalyst_sql="CASE WHEN array_contains(_udf_param_2, _udf_param_0) "
            "OR array_contains(_udf_param_3, _udf_param_1) THEN 1 ELSE 0 END",
            return_type=IntegerType(),
        )
        print("BUG: OR-instead-of-AND BSPIn was accepted")
    except ValueError as exc:
        print(f"register_impl rejected OR-instead-of-AND BSPIn: {exc}")

    # (c) Swapped list params -- value-plausible (same shape, same functions),
    # caught only because the first BSPIn call above recorded the real rows
    # as samples: on ("14503", "14506") the swap flips 1 -> 0.
    try:
        register_impl(
            spark,
            BSPIn,
            kind="catalyst",
            catalyst_sql="CASE WHEN array_contains(_udf_param_3, _udf_param_0) "
            "AND array_contains(_udf_param_2, _udf_param_1) THEN 1 ELSE 0 END",
            return_type=IntegerType(),
        )
        print("BUG: swapped-lists BSPIn was accepted")
    except ValueError as exc:
        print(f"register_impl rejected swapped-lists BSPIn (caught by recorded samples): {exc}")

    # flatlist traps. (a) array_distinct drops duplicates -- caught by the
    # built-in nested example [['x', 'y'], ['x']].
    try:
        register_impl(
            spark,
            flatlist,
            kind="catalyst",
            catalyst_sql="array_distinct(flatten(_udf_param_0))",
            return_type=ArrayType(StringType()),
        )
        print("BUG: array_distinct flatlist was accepted")
    except ValueError as exc:
        print(f"register_impl rejected array_distinct flatlist (duplicates): {exc}")

    # (b) Filtering out nulls drops elements python passes through (flatten
    # preserves them) -- caught by the built-in [['a', None], []].
    try:
        register_impl(
            spark,
            flatlist,
            kind="catalyst",
            catalyst_sql="filter(flatten(_udf_param_0), x -> x IS NOT NULL)",
            return_type=ArrayType(StringType()),
        )
        print("BUG: null-filtering flatlist was accepted")
    except ValueError as exc:
        print(f"register_impl rejected null-filtering flatlist: {exc}")

    print()
    print("=== INPUT-CATEGORY GATE (int/float only vs int/float/string) ===")

    def shout(name: str) -> str:
        return name.upper()

    conf.set_value(conf.INPUT_CATEGORIES, "numeric,bool,binary", spark)
    before = catalog.count()
    s = UserDefinedFunction(shout, StringType())
    print(
        f"shout (string input, gate=numeric only): transpiled={bool(s.transpiled)}, "
        f"catalog rows {before} -> {catalog.count()} (gated out, never queued)"
    )
    conf.set_value(conf.INPUT_CATEGORIES, conf.DEFAULTS[conf.INPUT_CATEGORIES], spark)
    s = UserDefinedFunction(shout, StringType())
    print(
        f"shout (gate=default): transpiled={bool(s.transpiled)}, "
        f"catalog rows {before} -> {catalog.count()} (queued for the backend)"
    )

    print()
    print("=== WRITE-BACK TO A SHARED PARQUET TABLE (staged SQLite -> parquet, hybrid reads) ===")
    # With writebackTable configured, verified successes stage in local SQLite
    # and are appended to the shared table once writebackThreshold of them
    # accumulate; lookups fall through to the table, so a fresh process (new
    # SQLite file) gets verified rewrites at first definition -- no backend run.
    shutdown()
    wb_table = "default.ai_udf_demo_writeback"
    spark.sql(f"DROP TABLE IF EXISTS {wb_table}")
    conf.set_value(conf.WRITEBACK_TABLE, wb_table)
    conf.set_value(conf.WRITEBACK_THRESHOLD, "2")
    enable(
        spark,
        sqlite_path=os.path.join(tempfile.mkdtemp(prefix="ai-udf-demo-wb-"), "cache.sqlite"),
        backend=ai_backend(spark),
        inline_worker=True,
    )
    spark.conf.set(PY_TRANSPILERS_CONF, "ai")
    wb_df = spark.createDataFrame([(1,), (2,)], ["x"])
    for func in (plus_one, is_none_branch):
        u = wait_for_hit(f"{func.__name__} (writeback) not transpiled", func, LongType())
        print(
            f"{func.__name__}: transpiled={bool(u.transpiled)} "
            f"results={[r[0] for r in wb_df.select(u('x')).collect()]}"
        )
    n = 0
    deadline = time.time() + 60
    while time.time() < deadline and n < 2:  # the flush runs on the worker thread
        n = spark.sql(f"SELECT COUNT(*) FROM {wb_table}").collect()[0][0]
        time.sleep(1.0)
    if n < 2:
        _TIMEOUTS.append(f"writeback flush: only {n} rows in {wb_table}")
    print(f"shared table {wb_table}: {n} verified rows (flushed after 2 staged successes)")

    # Fresh-process view: brand-new SQLite file, same shared table.
    shutdown()
    conf.set_value(conf.WRITEBACK_TABLE, wb_table)
    enable(
        spark,
        sqlite_path=os.path.join(tempfile.mkdtemp(prefix="ai-udf-demo-wb-reader-"), "cache.sqlite"),
        backend=ai_backend(spark),
        inline_worker=True,
    )
    spark.conf.set(PY_TRANSPILERS_CONF, "ai")
    u = UserDefinedFunction(plus_one, LongType())
    print(
        f"plus_one on a fresh catalog: transpiled={bool(u.transpiled)} at FIRST definition "
        f"(served from the shared table) results={[r[0] for r in wb_df.select(u('x')).collect()]}"
    )
    spark.sql(f"DROP TABLE IF EXISTS {wb_table}")

    shutdown()
    spark.stop()
    if _TIMEOUTS:
        for note in _TIMEOUTS:
            print(f"NOT TRANSPILED: {note}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
