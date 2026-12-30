# SPDX-License-Identifier: Apache-2.0
"""What the bench and demo scripts share: conf names, catalog waits, Comet confs."""

from __future__ import annotations

import ast
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, cast

# Importing this module puts the checkout on the path for the scripts too.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyspark.sql import DataFrame, SparkSession  # noqa: E402
from pyspark.sql.types import DataType  # noqa: E402
from pyspark.sql.udf import UserDefinedFunction  # noqa: E402

from ai_udf_transpile.keys import canonical_source_from_func  # noqa: E402
from ai_udf_transpile.transpiler import get_catalog  # noqa: E402

TRANSPILE_CONF = "spark.sql.experimental.optimizer.transpilePyUDFs"
PY_TRANSPILERS_CONF = "spark.sql.experimental.optimizer.pyTranspilers"

# What served_kind() names, for the printed label.
KIND_LABELS = {
    "catalyst": "Catalyst SQL",
    "java_udf": "Java UDF",
    "gpu_kernel": "Java UDF + CUDA",
    "rust": "Rust UDF",
}

COMET_CONFS = {
    "spark.plugins": "org.apache.spark.CometPlugin",
    "spark.comet.enabled": "true",
    # Without Comet's shuffle manager the extension disables itself on session
    # start (and the run silently measures plain Spark) unless Comet shuffle is
    # explicitly off. Nothing here shuffles.
    "spark.comet.shuffle.enabled": "false",
    # spark.range is the usual scan: generated natively, so the projection
    # holding the UDF is Comet's. A Rust UDF above a Spark operator is a query
    # error, not a fallback.
    "spark.comet.exec.range.enabled": "true",
    "spark.memory.offHeap.enabled": "true",
    "spark.memory.offHeap.size": "2g",
}


def session_builder(app: str, master: str = "local[*]") -> Any:
    """A builder with what every script here needs to have its UDFs transpiled."""
    return (
        SparkSession.builder.master(master)
        .appName(app)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.ansi.enabled", "true")
        # On by default since Spark 4.3. With pandas and pyarrow installed it makes
        # plain udf() an Arrow UDF, which Spark never offers to a transpiler.
        .config("spark.sql.execution.pythonUDF.arrow.enabled", "false")
    )


def comet_jar() -> str:
    """The configured Comet jar path, or ""."""
    return os.environ.get("AI_UDF_TRANSPILE_COMET_JAR") or os.environ.get("COMET_JAR") or ""


def comet_confs(jar: str) -> dict[str, str]:
    return {
        **COMET_CONFS,
        "spark.jars": jar,
        "spark.driver.extraClassPath": jar,
        "spark.executor.extraClassPath": jar,
    }


def plans_python(df: DataFrame) -> bool:
    """True when the physical plan evaluates a python UDF.

    `udf.transpiled` only says a rewrite was offered. Spark drops one it
    cannot apply (a higher-order-function lambda in the SQL is enough) and
    plans the interpreted UDF instead, without a word -- and that arm's
    number would be python's, wearing the transpiled label.
    """
    return "EvalPython" in df._jdf.queryExecution().executedPlan().toString()


def function_name(source_text: str) -> str:
    """The name of the function a catalog row holds, or ""."""
    try:
        body = ast.parse(source_text).body
    except SyntaxError:
        return ""
    return next((n.name for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), "")


def session_row(func: Callable[..., Any]) -> Optional[sqlite3.Row]:
    """This session's catalog row for ``func``.

    By Spark version as well as source: a shared catalog can hold the same
    source under another version's key, or the "+no-<kind>" twin of a session
    that serves other kinds, and neither answers for this session.
    """
    catalog = get_catalog()
    sqlite_catalog = cast(Any, getattr(catalog, "_staging", catalog))  # write-back wraps the sqlite one
    version = SparkSession.getActiveSession().version
    with sqlite_catalog._lock:  # the inline worker writes through the same connection
        return sqlite_catalog._conn.execute(
            "SELECT * FROM cache WHERE source_text = ? AND spark_version = ? ORDER BY updated_at DESC",
            (canonical_source_from_func(func), version),
        ).fetchone()


def wait_settled(func: Callable[..., Any], timeout: float = 900) -> Optional[sqlite3.Row]:
    """func's row once it is success or failed, or as it stands at the deadline."""
    deadline = time.monotonic() + timeout
    while True:
        row = session_row(func)
        if (row is not None and row["status"] in ("success", "failed")) or time.monotonic() >= deadline:
            return row
        time.sleep(0.1)


def wait_transpiled(func: Callable[..., Any], rtype: DataType, timeout: float = 900) -> UserDefinedFunction:
    """Re-create the UDF until a rewrite is served; return the last one.

    Stops early when the backend failed it: failed rows cool down instead of re-queueing.
    """
    deadline = time.monotonic() + timeout
    while True:
        udf = UserDefinedFunction(func, rtype)
        if udf.transpiled or time.monotonic() >= deadline:
            return udf
        row = session_row(func)
        if row is not None and row["status"] == "failed":
            return udf
        time.sleep(1.0)
