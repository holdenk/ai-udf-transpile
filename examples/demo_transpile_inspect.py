# SPDX-License-Identifier: Apache-2.0
"""Inspect what the transpiler produced, how many attempts it took, and
whether different "agents" would have produced different (wrong) SQL.

Three sections:

1. TRANSPILATION RESULTS -- for each UDF: the transpiled SQL/Java,
   attempt_count, origin, backend, and Hypothesis verdict, pulled from
   the catalog. Shows what the code actually became, not just a boolean.
2. MULTI-AGENT COMPARISON -- for adversarial UDFs, several candidate
   rewrites (as if from different agents) are run through Hypothesis
   directly. Some pass, some fail -- the point: different agents produce
   different SQL, and verification is what decides which one ships.
3. BYTECODE vs AI BACKEND -- the deterministic rewrite of the same UDFs,
   where one exists, beside this run's.

    export SPARK_HOME=/path/to/spark-master
    export PYTHONPATH="$SPARK_HOME/python:$(echo $SPARK_HOME/python/lib/py4j-*-src.zip | awk '{print $1}')"
    export PYSPARK_PYTHON="$(pwd)/.venv/bin/python"
    export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
    python examples/demo_transpile_inspect.py
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Callable, Optional, cast

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import PY_TRANSPILERS_CONF, function_name, session_builder, session_row, wait_transpiled  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql.types import BooleanType, DataType, LongType, StringType  # noqa: E402

from ai_udf_transpile import conf, enable, shutdown  # noqa: E402
from ai_udf_transpile.backends import ai_backend  # noqa: E402
from ai_udf_transpile.backends.base import BackendDecline  # noqa: E402
from ai_udf_transpile.backends.bytecode import BytecodeBackend  # noqa: E402
from ai_udf_transpile.backends.fake import (  # noqa: E402
    backwards,
    contains_ingredient,
    greet,
    is_none_branch,
    mod_bucket,
    plus_one,
    round_half,
    upper_useragent,
    weekday_of,
    zfill3,
)
from ai_udf_transpile.catalog import configured_tolerance  # noqa: E402
from ai_udf_transpile.catalog.sqlite import SqliteCatalog  # noqa: E402
from ai_udf_transpile.keys import canonical_source, extract_captures  # noqa: E402
from ai_udf_transpile.sandbox import make_sandbox  # noqa: E402
from ai_udf_transpile.targets import KIND_CATALYST, TranspileJob, TranspileResult  # noqa: E402
from ai_udf_transpile.transpiler import get_catalog  # noqa: E402
from ai_udf_transpile.types import input_spark_types, return_spark_type  # noqa: E402
from ai_udf_transpile.verify import hypothesis_check  # noqa: E402


def _job_for(func: Callable[..., Any], return_type: DataType) -> TranspileJob:
    """What a backend is asked for this function."""
    function_ast = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
    assert isinstance(function_ast, ast.FunctionDef)
    params = [arg.arg for arg in function_ast.args.args]
    out_type = return_spark_type(return_type)
    assert out_type is not None  # callers pass atomic types (LongType, BooleanType)
    return TranspileJob(
        udf_key="inspect",
        source_text=canonical_source(function_ast),
        param_names=params,
        input_types=input_spark_types(function_ast, params) or [],
        input_categories=[],
        return_type=out_type,
        captures=extract_captures(func, function_ast, params) or {},
    )


def verify_candidate(
    spark: SparkSession, func: Callable[..., Any], return_type: DataType, candidate_sql: str
) -> tuple[bool, Optional[str]]:
    """Run Hypothesis on a candidate SQL rewrite without touching the catalog."""
    job = _job_for(func, return_type)
    return hypothesis_check(
        source_text=job.source_text,
        captures=job.captures,
        result=TranspileResult(kind=KIND_CATALYST, sql=candidate_sql),
        input_types=job.input_types,
        return_type=job.return_type,
        spark=spark,
        max_examples=conf.get_int(conf.MAX_EXAMPLES, spark),
        func=func,
        samples=[],
        tolerance=configured_tolerance(spark),
        party_on_strings=conf.get_bool(conf.PARTY_ON_STRINGS, spark),
    )


def _faithful_sql(func: Callable[..., Any]) -> Optional[str]:
    """This run's verified catalyst SQL for func, or None."""
    row = session_row(func)
    return row["catalyst_sql"] if row is not None and row["status"] == "success" else None


def _truncate(text: Optional[str], width: int = 80) -> str:
    if text is None:
        return "(none)"
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


def main() -> int:
    spark = (
        session_builder("ai-udf-transpile-inspect", "local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    sqlite = os.environ.get("AI_UDF_TRANSPILE_SQLITE") or os.path.join(
        tempfile.mkdtemp(prefix="ai-udf-inspect-"), "cache.sqlite"
    )
    enable(spark, sqlite_path=sqlite, backend=ai_backend(spark), inline_worker=True)
    catalog = cast(SqliteCatalog, get_catalog())
    spark.conf.set(PY_TRANSPILERS_CONF, "ai")
    # weekday_of takes a datetime (timestamp category); opt in.
    conf.set_value(conf.INPUT_CATEGORIES, "numeric,string,bool,binary,timestamp", spark)
    # These fixtures' strings are text (greet, upper, zfill), not dates-in-strings.
    conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)

    print("=== TRANSPILATION RESULTS (what each UDF became) ===")
    udfs: list[tuple[Callable[..., Any], DataType]] = [
        (plus_one, LongType()),
        (is_none_branch, LongType()),
        (greet, StringType()),
        (upper_useragent, StringType()),
        (contains_ingredient, BooleanType()),
        (mod_bucket, LongType()),
        (round_half, LongType()),
        (weekday_of, LongType()),
        (zfill3, StringType()),
    ]
    for func, rtype in udfs:
        wait_transpiled(func, rtype)
    # The Java UDF target on a function SQL also covers: pin targets to it.
    conf.set_value(conf.TARGETS, "java_udf", spark)
    wait_transpiled(backwards, StringType())
    conf.set_value(conf.TARGETS, conf.DEFAULTS[conf.TARGETS], spark)

    rows = catalog._conn.execute(
        "SELECT source_text, target_kind, catalyst_sql, impl_class, "
        "attempt_count, origin, backend, hypothesis_passed, status "
        "FROM cache ORDER BY created_at"
    ).fetchall()
    for source_text, kind, sql, impl_class, attempts, origin, backend, hyp, status in rows:
        if kind == "java_udf":
            target = f"Java UDF -> {impl_class}"
        elif sql:
            target = f"SQL -> {sql}"
        else:
            target = "(no payload)"
        print(f"  {function_name(source_text)}")
        print(f"    {_truncate(target, 90)}")
        print(f"    attempts={attempts} origin={origin} backend={backend} hyp={hyp} status={status}")

    print("(attempts = worker claims: a backend that fails Hypothesis cools down 24h, then retries.)")

    print()
    print("=== MULTI-AGENT COMPARISON (different agents, different SQL) ===")
    print("Each UDF below gets 2-3 candidate rewrites, as if from different")
    print("agents. Hypothesis decides which ship and which get rejected.")
    print()

    candidates: list[tuple[str, Callable[..., Any], DataType, list[tuple[str, Optional[str]]]]] = [
        (
            "mod_bucket (value % modulus; python floors, Spark truncates)",
            mod_bucket,
            LongType(),
            [
                ("Agent A (naive %)", "_udf_param_0 % _udf_param_1"),
                ("Agent B (pmod)", "pmod(_udf_param_0, _udf_param_1)"),
                ("Agent C (this run)", _faithful_sql(mod_bucket)),
            ],
        ),
        (
            "round_half (banker's rounding; Spark round is half-up)",
            round_half,
            LongType(),
            [
                ("Agent A (round)", "round(_udf_param_0)"),
                ("Agent B (int cast)", "cast(round(_udf_param_0) as int)"),
                ("Agent C (this run)", _faithful_sql(round_half)),
            ],
        ),
        (
            "weekday_of (Monday=0; Spark dayofweek Sunday=1)",
            weekday_of,
            LongType(),
            [
                ("Agent A (dayofweek)", "dayofweek(_udf_param_0)"),
                ("Agent B (offset -1)", "dayofweek(_udf_param_0) - 1"),
                ("Agent C (this run)", _faithful_sql(weekday_of)),
            ],
        ),
        (
            "contains_ingredient (None -> False, never NULL)",
            contains_ingredient,
            BooleanType(),
            [
                ("Agent A (naive instr)", "instr(lower(_udf_param_0), _udf_param_1) > 0"),
                ("Agent B (this run)", _faithful_sql(contains_ingredient)),
            ],
        ),
    ]
    for label, func, rtype, rewrites in candidates:
        print(f"  {label}")
        for agent, sql in rewrites:
            if sql is None:  # this run's backend did not land one
                print(f"    {agent + ':':22} (none)")
                continue
            ok, err = verify_candidate(spark, func, rtype, sql)
            verdict = "ACCEPTED" if ok else f"REJECTED ({_truncate(err, 70)})"
            print(f"    {agent + ':':22} {_truncate(sql, 56):58} {verdict}")
        print()

    print("=== BYTECODE vs AI BACKEND (deterministic vs this run) ===")
    print("The bytecode backend walks CPython bytecode -- no AI, no network,")
    print("no attempts. It declines anything it cannot prove (CALL, IMPORT, ...).")
    print()
    for func, rtype in udfs:
        ai_sql = _faithful_sql(func)
        job = _job_for(func, rtype)
        try:
            with make_sandbox(job) as sandbox:
                bc_sql = BytecodeBackend().run(job, sandbox).sql
        except BackendDecline as exc:
            reason = str(exc).replace("unsupported bytecode: ", "").replace("declined: ", "")
            print(
                f"  {func.__name__:22} bytecode: DECLINED ({_truncate(reason, 40):42}) "
                f"AI: {_truncate(ai_sql, 50)}"
            )
            continue
        match = "same" if bc_sql == ai_sql else "differs"
        print(
            f"  {func.__name__:22} bytecode: {_truncate(bc_sql, 50):52} "
            f"AI: {_truncate(ai_sql, 50)}  [{match}]"
        )
    print()

    shutdown()
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
