# SPDX-License-Identifier: Apache-2.0
"""The 60-second demo: one Catalyst rewrite and one Java UDF.

Backend: $AI_UDF_TRANSPILE_BACKEND, else auto (first AI CLI on PATH, CoCo
first). $AI_UDF_TRANSPILE_SQLITE shares one cache across runs and examples.

export SPARK_HOME=/path/to/spark-master
export PYTHONPATH="$SPARK_HOME/python:$(ls $SPARK_HOME/python/lib/py4j-*-src.zip | head -n1)"
export PYSPARK_PYTHON="$(pwd)/.venv/bin/python"   # workers must match the driver
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
python examples/demo_quickstart.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql.types import DataType, LongType, StringType  # noqa: E402
from pyspark.sql.udf import UserDefinedFunction  # noqa: E402

from ai_udf_transpile import conf, enable, shutdown  # noqa: E402
from ai_udf_transpile.backends import ai_backend  # noqa: E402
from ai_udf_transpile.catalog.sqlite import SqliteCatalog  # noqa: E402
from ai_udf_transpile.keys import canonical_source_from_func  # noqa: E402
from ai_udf_transpile.transpiler import get_catalog, served_kind  # noqa: E402


def plus_one(x: int) -> int:
    return x + 1


def backwards(name: str) -> str:
    if name is None:
        return None
    return name[::-1]


# What served_kind() names, for the printed label.
_KIND_LABELS = {
    "catalyst": "Catalyst SQL",
    "java_udf": "Java UDF",
    "gpu_kernel": "Java UDF + CUDA",
    "rust": "Rust UDF",
}


def failure(func: Callable[..., Any]) -> str | None:
    """Why the backend failed func, if it did; failed rows cool down instead of re-queueing."""
    catalog = cast(SqliteCatalog, get_catalog())
    with catalog._lock:
        row = catalog._conn.execute(
            "SELECT status, error FROM cache WHERE source_text = ?", (canonical_source_from_func(func),)
        ).fetchone()
    if row is None or row[0] != "failed":
        return None
    return row[1] or "failed (no error recorded)"


def gave_up(func: Callable[..., Any]) -> bool:
    return failure(func) is not None


def wait_for_hit(func: Callable[..., Any], rtype: DataType, timeout: float = 900) -> UserDefinedFunction:
    """Re-create the UDF until the catalog hit flips transpiled=True."""
    deadline = time.time() + timeout
    udf = UserDefinedFunction(func, rtype)
    while time.time() < deadline and not udf.transpiled and not gave_up(func):
        time.sleep(1.0)
        udf = UserDefinedFunction(func, rtype)
    return udf


def main() -> int:
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("ai-udf-transpile-quickstart")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.ansi.enabled", "true")
        .getOrCreate()
    )
    sqlite = os.environ.get("AI_UDF_TRANSPILE_SQLITE") or os.path.join(
        tempfile.mkdtemp(prefix="ai-udf-quickstart-"), "cache.sqlite"
    )
    enable(spark, sqlite_path=sqlite, backend=ai_backend(spark), inline_worker=True)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)

    df = spark.createDataFrame([(1,), (41,), (None,)], ["x"])
    names = spark.createDataFrame([("holden",), (None,)], ["name"])

    # First definition is a cache miss: runs as a plain Python UDF while the
    # inline worker asks the backend, verifies the rewrite, and fills the cache.
    ok = True
    first = UserDefinedFunction(plus_one, LongType())
    print(f"plus_one: first call transpiled={bool(first.transpiled)} (miss -> Python path)")
    hit = wait_for_hit(plus_one, LongType())
    if not hit.transpiled and (why := failure(plus_one)):
        # Stop here: the Python path would only raise on the NULL row below,
        # burying the reason (no credits, not logged in, ...) under a traceback.
        print(f"plus_one: backend {ai_backend(spark)!r} produced no rewrite: {why}", file=sys.stderr)
        print("set AI_UDF_TRANSPILE_BACKEND to a backend that works here", file=sys.stderr)
        shutdown()
        spark.stop()
        return 1
    ok = ok and hit.transpiled
    rows = [r[0] for r in df.select(hit("x")).collect()]
    label = " (Catalyst SQL)" if hit.transpiled else " (TIMED OUT, still Python)"
    print(f"plus_one: second call transpiled={bool(hit.transpiled)} results={rows}{label}")

    # A model would answer backwards with SQL reverse(); pinning the targets
    # conf to java_udf asks for (and only accepts) a Java UDF instead.
    conf.set_value(conf.TARGETS, "java_udf", spark)
    first = UserDefinedFunction(backwards, StringType())
    print(f"backwards: first call transpiled={bool(first.transpiled)} (miss -> Python path)")
    hit = wait_for_hit(backwards, StringType())
    conf.set_value(conf.TARGETS, conf.DEFAULTS[conf.TARGETS], spark)
    ok = ok and hit.transpiled
    rows = [r[0] for r in names.select(hit("name")).collect()]
    label = (
        f" ({_KIND_LABELS.get(served_kind(hit) or '', 'not served')})"
        if hit.transpiled
        else " (TIMED OUT, still Python)"
    )
    print(f"backwards: second call transpiled={bool(hit.transpiled)} results={rows}{label}")

    try:  # _conn is sqlite-catalog-only; skip the dump on wrapped catalogs
        catalog_rows = cast(SqliteCatalog, get_catalog())._conn.execute(
            "SELECT target_kind, status, origin, hypothesis_passed FROM cache ORDER BY udf_key"
        )
        for kind, status, origin, hyp in catalog_rows:
            print(f"catalog: kind={kind} status={status} origin={origin} hypothesis_passed={hyp}")
    except AttributeError:
        pass

    shutdown()
    spark.stop()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
