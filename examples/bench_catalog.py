# SPDX-License-Identifier: Apache-2.0
"""Benchmark every function in the filled catalog on every transpiled arm:
interpreted python, built-in static SQL, bytecode SQL, bytecode Java eval,
and the AI rewrite the pipeline actually serves. This is the coverage bench --
the micro/tpcds benches go deep on their own functions, this one goes wide over
everything the examples queued, so docs/EXAMPLES_TRANSPILED.md gets numbers
for all of it.

  python examples/bench_catalog.py --sqlite target/examples_transpiled.sqlite
  python examples/bench_catalog.py --sqlite ... --csv out.csv --rows 100000

Fail-open by function and by arm: one benign sample value per input type. An
arm that declines or raises gets no number; other arms still run. If the
interpreted arm raises (kms_encrypt, ...), transpiled rates are reported
without a speedup, said loudly.

When $AI_UDF_TRANSPILE_COMET_JAR (or $COMET_JAR) points at a Comet jar, a
second session runs the served SQL under Comet's native acceleration too,
writing comet_rows_per_second / comet_speedup_vs_python -- the doc's
"comet" arm; the speedup is over the python UDF timed on the same Parquet
frame. A function whose plan falls back to Spark gets no comet
number, said loudly. Rust rewrites (target_kind=rust) run only inside
Comet: the plain session never serves them, and the Comet session's
number is their transpiled_rows_per_second (built first if this machine
has no library for them yet; that needs cargo and comet-udf-sdk).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import shutil
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

# A local bench must not call cloud services: ambient AWS variables plus
# ~/.aws credential sources would make service-calling fixtures (kms_encrypt)
# hit the real endpoint mid-bench. Scrub every source, like tests/conftest.py.
for _key in (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_DEFAULT_REGION",
    "AWS_REGION",
    "AWS_CA_BUNDLE",
    "AWS_PROFILE",
):
    os.environ.pop(_key, None)
os.environ["AWS_EC2_METADATA_DISABLED"] = "true"
os.environ["AWS_SHARED_CREDENTIALS_FILE"] = "/dev/null"
os.environ["AWS_CONFIG_FILE"] = "/dev/null"

# Workers must run the same interpreter as the driver (cloudpickle shares
# bytecode); run_demos.sh does this for the other benches, so pin it here to
# stay correct standalone.
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from _common import (  # noqa: E402
    PY_TRANSPILERS_CONF,
    TRANSPILE_CONF,
    comet_confs,
    comet_jar,
    function_name,
    plans_python,
    session_builder,
)
from pyspark.sql import Column, DataFrame, SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402
from pyspark.sql.types import DataType, _parse_datatype_string  # noqa: E402
from pyspark.sql.udf import UserDefinedFunction  # noqa: E402

from ai_udf_transpile import conf, enable, rustc, shutdown  # noqa: E402
from ai_udf_transpile.backends.base import BackendDecline  # noqa: E402
from ai_udf_transpile.backends.bytecode import BytecodeBackend  # noqa: E402
from ai_udf_transpile.backends.bytecode_eval import emit_java_eval  # noqa: E402
from ai_udf_transpile.benchmark import noop_seconds  # noqa: E402
from ai_udf_transpile.catalog import CacheRow  # noqa: E402
from ai_udf_transpile.catalog.sqlite import SqliteCatalog  # noqa: E402
from ai_udf_transpile.javac import compile_java, register_java_udf, verify_function_name  # noqa: E402
from ai_udf_transpile.sandbox import make_sandbox  # noqa: E402
from ai_udf_transpile.targets import NO_RUST_SUFFIX  # noqa: E402

# One benign value per type. Strings want to satisfy the date-slicing
# fixtures too (udfb_extractyear/extractmonth/extractday all slice this).
_SAMPLES = {
    "bigint": lambda: 7,
    "int": lambda: 7,
    "double": lambda: 1.5,
    "float": lambda: 1.5,
    "string": lambda: "2015-08-17",
    "boolean": lambda: True,
    "timestamp": lambda: datetime(2020, 1, 2, 3, 4, 5),
    "date": lambda: date(2020, 1, 2),
}


def _values_for(input_types: list[str]) -> list | None:
    out: list = []
    for raw in input_types:
        t = (raw or "").strip().lower()
        if t in _SAMPLES:
            out.append(_SAMPLES[t]())
        elif t.startswith("array<") and t.endswith(">"):
            inner = _values_for([t[6:-1]])
            if inner is None:
                return None
            out.append(inner)
        elif t.startswith("map<") and t.endswith(">"):
            k, _, v = t[4:-1].partition(",")
            pair = _values_for([k, v])
            if pair is None:
                return None
            out.append({pair[0]: pair[1]})
        else:
            return None  # unknown type: no honest sample, skip the function
    return out


# The plugin's type gate does inspect.getsource(func) at construction time,
# so imported sources must outlive the bench; one dir for the whole run.
_IMPORT_DIR: Path | None = None


def _import_dir() -> Path:
    global _IMPORT_DIR
    if _IMPORT_DIR is None:
        _IMPORT_DIR = Path(tempfile.mkdtemp(prefix="ai-udf-bench-catalog-"))
    return _IMPORT_DIR


def _import_function(source_text: str, name: str) -> Callable[..., Any]:
    """Exec row.source_text in its own module; the file stays on disk for the run."""
    path = _import_dir() / f"udf_{name}.py"
    path.write_text("from __future__ import annotations\n" + source_text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"bench_{name}", path)
    assert spec is not None and spec.loader is not None  # a .py path always gets a source loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, name)


def _time_df(arm: DataFrame, rounds: int) -> float | None:
    """Best (min) of N rounds; None when the arm raises on the sample."""
    try:
        noop_seconds(arm)  # warmup doubles as the raise check
    except Exception:
        return None
    best = float("inf")
    for _ in range(rounds):
        try:
            best = min(best, noop_seconds(arm))
        except Exception:
            break  # a flaky late failure keeps the rounds that did land
    return best if best < float("inf") else None


def _time_arm(df: DataFrame, udf: UserDefinedFunction, rounds: int) -> float | None:
    return _time_df(df.select(udf(*[f"arg{i}" for i in range(len(df.columns))])), rounds)


def _bytecode_df(df: DataFrame, row: CacheRow, rtype: DataType) -> DataFrame:
    job = row.as_job()
    with make_sandbox(job) as sandbox:
        sql = BytecodeBackend().run(job, sandbox).sql
    params = [F.col(f"arg{i}").alias(f"_udf_param_{i}") for i in range(len(row.input_types))]
    return df.select(*params).select(F.expr(sql).cast(rtype))


def _java_eval_expr(spark: SparkSession, func: Callable[..., Any], rtype: DataType, arity: int) -> Column:
    emitted = emit_java_eval(func)
    compiled = compile_java(spark, emitted.java_source, emitted.class_name)
    sql_name = verify_function_name("bce_catalog", compiled.jar_bytes)
    register_java_udf(spark, sql_name, compiled.class_name, compiled.jar_bytes, rtype, janino=compiled.janino)
    return F.expr(f"{sql_name}({', '.join(f'arg{i}' for i in range(arity))})")


def _session(app: str, extra: dict[str, str] | None = None) -> SparkSession:
    builder = session_builder(app).config("spark.sql.shuffle.partitions", "1")
    for key, value in (extra or {}).items():
        builder = builder.config(key, value)
    return builder.getOrCreate()


def _comet_phase(
    args: argparse.Namespace,
    rows: list[CacheRow],
    out: dict[str, dict],
    jar: str,
) -> None:
    """The same served SQL, executed natively by Comet, in a fresh JVM: the jar
    must be on the driver classpath at launch, so the first session's gateway
    (and its JVM) is retired first."""
    from pyspark import SparkContext

    gateway = SparkContext._gateway
    if gateway is not None:
        proc = getattr(gateway, "proc", None)
        gateway.shutdown()
        if proc is not None:
            proc.terminate()
    SparkContext._gateway = None
    SparkContext._jvm = None
    spark = _session("ai-udf-transpile-bench-catalog-comet", comet_confs(jar))
    scratch = tempfile.mkdtemp(prefix="bench-catalog-comet-")
    rust_failures = []
    try:
        enable(spark, sqlite_path=args.sqlite, inline_worker=False)
        spark.conf.set(PY_TRANSPILERS_CONF, "ai")
        spark.conf.set(TRANSPILE_CONF, "true")
        cats = sorted({c for r in rows for c in r.input_categories})
        conf.set_value(conf.INPUT_CATEGORIES, ",".join(cats), spark)
        # String-input rows are served only with this on.
        conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)
        conf.set_value(conf.TARGETS, "catalyst,java_udf,rust", spark)
        for row in rows:
            entry = out.get(row.udf_key)
            rust = row.target_kind == "rust"
            if entry is None or entry["status"] != "success":
                continue
            if not (entry["transpiled_rows_per_second"] or rust):
                continue
            name = entry["function"]
            if row.spark_version.endswith(NO_RUST_SUFFIX):
                # This session can run Rust, so the function's source resolves
                # to its Rust row: timing it here would credit the twin with
                # the Rust rewrite's number.
                print(f"{name}: no-Rust twin -- this session serves the Rust row; not benched under Comet")
                continue
            if rust and _values_for(row.input_types) is None:
                print(f"{name}: no sample for {row.input_types}; rust row not benched")
                continue
            if rust:
                # A lookup never waits on cargo; the bench can.
                try:
                    rustc.compile_rust(spark, row.impl_source or "", row.input_types, row.return_type)
                except Exception as exc:
                    print(f"{name}: rust library did not build ({type(exc).__name__}: {exc})")
                    rust_failures.append(name)
                    continue
            values = _values_for(row.input_types)
            # Rust rows were checked above; any other row only has a transpiled
            # number when the first phase found sample values for it.
            assert values is not None
            try:
                func = _import_function(row.source_text, name)
            except Exception as exc:
                print(f"{name}: import failed ({type(exc).__name__}); not benched under Comet")
                continue
            try:
                # Comet has no native LocalTableScan, and an all-literal frame
                # would constant-fold the UDF away; a parquet scan is a real leaf.
                path = f"{scratch}/{row.udf_key}"
                spark.createDataFrame(
                    [tuple(values)] * args.rows,
                    schema=", ".join(f"arg{i} {t}" for i, t in enumerate(row.input_types)),
                ).write.parquet(path)
                df = spark.read.parquet(path)
            except Exception as exc:
                print(f"{name}: no comet frame for sample ({type(exc).__name__})")
                if rust:
                    rust_failures.append(name)
                continue
            rtype = _parse_datatype_string(row.return_type)
            udf = UserDefinedFunction(func, rtype)
            if not udf.transpiled:
                if rust:
                    rust_failures.append(name)
                continue
            arm = df.select(udf(*[f"arg{i}" for i in range(len(row.input_types))]))
            if "CometProject" not in arm._jdf.queryExecution().executedPlan().toString():
                print(f"{name}: comet fell back to Spark -- no native number")
                if rust:
                    rust_failures.append(name)
                continue
            comet_secs = _time_arm(df, udf, args.rounds)
            spark.conf.set(TRANSPILE_CONF, "false")
            py_t = _time_arm(df, UserDefinedFunction(func, rtype), args.rounds)
            spark.conf.set(TRANSPILE_CONF, "true")
            if comet_secs:
                # A rust rewrite has no other arm: Comet's number IS its transpiled number.
                prefix = "transpiled" if rust else "comet"
                entry[f"{prefix}_rows_per_second"] = round(args.rows / comet_secs)
                if py_t:
                    entry[f"{prefix}_speedup_vs_python"] = round(py_t / comet_secs, 1)
                print(
                    f"{name:24} {prefix}={entry[f'{prefix}_rows_per_second']:>10}"
                    f" ({entry[f'{prefix}_speedup_vs_python'] or '-'}x vs python, Comet native)"
                )
            elif rust and py_t:
                rust_failures.append(name)
            elif rust:
                print(f"{name}: neither arm runs on the sample; not benched")
        if args.strict_comet and rust_failures:
            raise RuntimeError(f"Rust benchmarks failed for: {', '.join(rust_failures)}")
    finally:
        spark.conf.set(TRANSPILE_CONF, "false")
        shutdown()
        spark.stop()
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sqlite", default=os.environ.get("AI_UDF_TRANSPILE_SQLITE", ""))
    parser.add_argument("--rows", type=int, default=100_000, help="rows per function")
    parser.add_argument("--rounds", type=int, default=3, help="timed rounds (min wins)")
    parser.add_argument("--csv", help="results CSV")
    parser.add_argument("--strict-comet", action="store_true", help="fail if Comet cannot be benchmarked")
    args = parser.parse_args()
    if not args.sqlite:
        parser.error("need --sqlite or $AI_UDF_TRANSPILE_SQLITE (the filled catalog to bench)")
    if not Path(args.sqlite).exists():
        print(f"no catalog at {args.sqlite}", file=sys.stderr)
        return 1

    jar = comet_jar()
    if args.strict_comet and not Path(jar).is_file():
        print("strict Comet benchmark needs an existing $COMET_JAR", file=sys.stderr)
        return 1

    spark = _session("ai-udf-transpile-bench-catalog")
    # A shared catalog holds other Spark versions' rows too: this session
    # resolves each function under its own key, so theirs would be credited
    # with its numbers.
    rows = sorted(
        (
            r
            for r in SqliteCatalog(Path(args.sqlite)).list_rows(limit=-1)
            if r.spark_version.split("+no-")[0] == spark.version
        ),
        key=lambda r: (function_name(r.source_text), r.udf_key),
    )
    if not rows:
        print(f"{args.sqlite} has no rows for Spark {spark.version}", file=sys.stderr)
        spark.stop()
        return 1

    # Cache hits only: no backend needed (and none consulted -- a CI env that
    # sets AI_UDF_TRANSPILE_BACKEND=fake must not break this, and a version
    # mismatch must not let a worker fire AI calls or write to the catalog
    # mid-bench).
    enable(spark, sqlite_path=args.sqlite, inline_worker=False)
    spark.conf.set(PY_TRANSPILERS_CONF, "ai")
    # The gate's default categories (numeric,string,bool,binary) would block
    # the timestamp/array rows the catalog holds; allow exactly what we bench.
    cats = sorted({c for r in rows for c in r.input_categories})
    conf.set_value(conf.INPUT_CATEGORIES, ",".join(cats), spark)
    # String-input rows are served only with this on.
    conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)
    conf.set_value(conf.POLL_INTERVAL, "0.2", spark)

    out: dict[str, dict] = {}  # by udf_key: two cache rows may share a function name
    for row in rows:
        name = function_name(row.source_text) or row.udf_key[:12]
        values = _values_for(row.input_types)
        func = None
        if values is not None:
            try:
                func = _import_function(row.source_text, name)
            except Exception as exc:
                print(f"{name}: import failed: {type(exc).__name__}: {exc}")
        entry = {
            "function": name,
            "rows": args.rows,
            "python_rows_per_second": "",
            "static_rows_per_second": "",
            "static_speedup_vs_python": "",
            "bytecode_static_rows_per_second": "",
            "bytecode_static_speedup_vs_python": "",
            "java_eval_rows_per_second": "",
            "java_eval_speedup_vs_python": "",
            "transpiled_rows_per_second": "",
            "transpiled_speedup_vs_python": "",
            "comet_rows_per_second": "",
            "comet_speedup_vs_python": "",
            "status": row.status,
            "target_kind": row.target_kind or "",
            "backend": row.backend or "",
            "model": row.model or "",
            # Two rows can share a function name (a rust row and the "+no-rust"
            # twin a non-Comet session queued): the key tells them apart.
            "udf_key": row.udf_key,
        }
        out[row.udf_key] = entry
        if values is None or func is None:
            print(f"{name}: skipped (no sample values or not importable)")
            continue
        df = spark.createDataFrame(
            [tuple(values)] * args.rows,
            schema=", ".join(f"arg{i} {t}" for i, t in enumerate(row.input_types)),
        )
        rtype = _parse_datatype_string(row.return_type)

        spark.conf.set(TRANSPILE_CONF, "false")
        py_t = _time_arm(df, UserDefinedFunction(func, rtype), args.rounds)
        spark.conf.set(TRANSPILE_CONF, "true")

        static_secs = None
        spark.conf.set(PY_TRANSPILERS_CONF, "catalyst")
        try:
            static_udf = UserDefinedFunction(func, rtype)
            if static_udf.transpiled:
                static_secs = _time_arm(df, static_udf, args.rounds)
        except Exception as exc:
            print(f"{name}: static arm failed: {type(exc).__name__}: {exc}")

        spark.conf.set(PY_TRANSPILERS_CONF, "ai")
        bytecode_secs = None
        try:
            bytecode_secs = _time_df(_bytecode_df(df, row, rtype), args.rounds)
        except BackendDecline as exc:
            print(f"{name}: bytecode declined: {exc}")
        except Exception as exc:
            print(f"{name}: bytecode arm failed: {type(exc).__name__}: {exc}")

        java_eval_secs = None
        try:
            java_eval_secs = _time_df(
                df.select(_java_eval_expr(spark, func, rtype, len(row.input_types))), args.rounds
            )
        except BackendDecline as exc:
            print(f"{name}: java eval declined: {exc}")
        except Exception as exc:
            print(f"{name}: java eval arm failed: {type(exc).__name__}: {exc}")

        tx_secs = None
        if row.status == "success":
            udf = UserDefinedFunction(func, rtype)
            if row.target_kind == "rust":
                # Never served here: what this session serves for the function
                # is its no-Rust twin (if one is filled), whose number is the twin's.
                print(f"{name}: rust rewrite -- runs only under Comet; benched in the comet phase")
            elif not udf.transpiled:
                print(f"{name}: AI arm not served (no hit) -- python only")
            elif plans_python(df.select(udf(*df.columns))):
                print(f"{name}: rewrite verified, but Spark still plans the python UDF -- python only")
            else:
                tx_secs = _time_arm(df, udf, args.rounds)

        entry["python_rows_per_second"] = round(args.rows / py_t) if py_t else ""
        for arm, secs in (
            ("static", static_secs),
            ("bytecode_static", bytecode_secs),
            ("java_eval", java_eval_secs),
            ("transpiled", tx_secs),
        ):
            entry[f"{arm}_rows_per_second"] = round(args.rows / secs) if secs else ""
            entry[f"{arm}_speedup_vs_python"] = round(py_t / secs, 1) if (py_t and secs) else ""
        note = "" if py_t else "python raises on the sample; no baseline"
        print(
            f"{name:24} python={entry['python_rows_per_second'] or '-':>10}"
            f" static={entry['static_rows_per_second'] or '-':>10}"
            f" bytecode={entry['bytecode_static_rows_per_second'] or '-':>10}"
            f" java_eval={entry['java_eval_rows_per_second'] or '-':>10}"
            f" ai={entry['transpiled_rows_per_second'] or '-':>10} {note}"
        )

    spark.conf.set(TRANSPILE_CONF, "false")
    shutdown()
    spark.stop()

    comet_failed = False
    if jar and not Path(jar).exists():
        print(f"comet jar {jar} not found; skipping comet arm", file=sys.stderr)
    elif jar:
        try:
            _comet_phase(args, rows, out, jar)
        except Exception as exc:  # fail open: all non-Comet arm numbers still land
            print(f"comet arm failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            comet_failed = True

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(next(iter(out.values()))))
            writer.writeheader()
            writer.writerows(out.values())
        print(f"csv: wrote {len(out)} rows to {args.csv}")

    if _IMPORT_DIR is not None:
        shutil.rmtree(_IMPORT_DIR, ignore_errors=True)
    return int(args.strict_comet and comet_failed)


if __name__ == "__main__":
    raise SystemExit(main())
