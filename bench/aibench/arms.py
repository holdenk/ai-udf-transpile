"""Arm construction. Each arm -> Arm(df, status, note). Built in phases so session confs never mix."""

import os
import sqlite3
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRANSPILE = "spark.sql.experimental.optimizer.transpilePyUDFs"
TRANSPILERS = "spark.sql.experimental.optimizer.pyTranspilers"

ARM_ORDER = [
    "python",
    "arrow",
    "static",
    "bytecode_sql",
    "bytecode_eval_java",
    "ai_sql",
    "ai_java",
    "ai_rust",
]


@dataclass
class Arm:
    df: Any = None
    status: str = "ok"  # ok | declined | plan_mismatch | not_implemented | error
    note: str = ""
    plan_ok: bool | None = None
    prep_s: float | None = None  # phase 2: UDF definition + plan build + plan check (includes fill/lookup)
    fill_s: float | None = None  # catalog fill (backend poll)
    lookup_s: float | None = None  # catalog lookup / UDF re-definition after fill
    udf_type: str = "plain"


def _plan(df) -> str:
    return df._jdf.queryExecution().executedPlan().toString()


def _check(arm: Arm, expect: str) -> Arm:
    """expect: 'batch', 'arrow' or 'none' EvalPython node in the executed plan."""
    plan = _plan(arm.df)
    has_batch, has_arrow = "BatchEvalPython" in plan, "ArrowEvalPython" in plan
    ok = {"batch": has_batch, "arrow": has_arrow, "none": "EvalPython" not in plan}[expect]
    arm.plan_ok = ok
    if not ok:
        arm.status = "plan_mismatch"
        arm.note = f"expected {expect} EvalPython; plan: " + plan.replace("\n", " | ")[:300]
    return arm


# UDF type -> (PythonEvalType name, plan node of the untranspiled UDF)
UDF_TYPES = {
    "plain": ("SQL_BATCHED_UDF", "batch"),
    "arrow": ("SQL_ARROW_BATCHED_UDF", "arrow"),
    "pandas": ("SQL_SCALAR_PANDAS_UDF", "arrow"),
}


def fork_adapter(cfg: dict) -> str:
    """Benchmark-side adapter for the unmerged PR build (opt-in: ai.fork_adapter = true).

    Apache Spark PR #59724 adds a required ``series_semantics`` argument to ``_transpile_from_ast``; a
    plugin with the old signature raises TypeError there and silently falls back to Python for EVERY UDF
    type. The adapter re-registers the plugin's transpiler under the new signature: it declines
    pandas (Series) UDFs and otherwise calls the plugin unchanged. The plugin code is not modified.
    """
    import inspect

    from pyspark.sql.transpile import AbstractTranspiler

    base = AbstractTranspiler.varieties.get("ai")
    if base is None or not cfg["ai"].get("fork_adapter"):
        return "off"
    if "series_semantics" not in inspect.signature(AbstractTranspiler._transpile_from_ast).parameters:
        return "not needed"  # Spark without PR #59724 (e.g. 4.3.0) calls the old signature
    if "series_semantics" in inspect.signature(base._transpile_from_ast).parameters:
        return "not needed"  # plugin already speaks the new signature

    class PluginForkAdapter(base):
        variety = "ai"

        def _transpile_from_ast(
            self, src, ast_info, function_ast, params, returnType, param_categories, series_semantics
        ):
            if series_semantics:
                return None  # the plugin's rewrites assume Python scalars
            return base._transpile_from_ast(
                self, src, ast_info, function_ast, params, returnType, param_categories
            )

    PluginForkAdapter.register()
    return "on"


def _private_copy(src: str, dst: str) -> None:
    """Copy a catalog with the backup API (a file copy misses rows still in the -wal); src is not written."""
    with (
        closing(sqlite3.connect(f"{Path(src).resolve().as_uri()}?mode=ro", uri=True)) as s_conn,
        closing(sqlite3.connect(dst)) as d_conn,
    ):
        s_conn.backup(d_conn)


def arm_key(arm: str, udf_type: str) -> str:
    """Plain keeps the bare arm name (R1 compatibility); other types get '<arm>@<type>'."""
    return arm if udf_type == "plain" else f"{arm}@{udf_type}"


def build(spark, cfg: dict, funcs: dict, inputs: dict) -> dict:
    """funcs: name -> (fn, rtype, kinds, nullable, pandas_ok); inputs: name -> (df, cols).

    Returns {(func, arm_key): Arm}; every Arm carries udf_type.
    """
    from pyspark.sql import functions as F
    from pyspark.sql.udf import UserDefinedFunction
    from pyspark.util import PythonEvalType

    wanted = [a for a in ARM_ORDER if a in cfg["arms"]["list"]]
    udf_types = cfg["run"].get("udf_types", ["plain"])
    out: dict = {}

    def mk(fn, rt, ut):
        return UserDefinedFunction(fn, rt, evalType=getattr(PythonEvalType, UDF_TYPES[ut][0]))

    def each(arm_name, make, expect, types=None):
        for ut in types or udf_types:
            for name, (fn, rtype, _k, _n, pandas_ok) in funcs.items():
                if ut == "pandas" and not pandas_ok:
                    continue  # body is not element-wise on a pandas Series
                df, cols = inputs[name]
                exp = UDF_TYPES[ut][1] if expect == "udf" else expect
                t0 = time.perf_counter()
                try:
                    arm = make(name, fn, rtype, df, cols, ut)
                    if arm.df is not None:
                        _check(arm, exp)
                    arm.prep_s = time.perf_counter() - t0
                except Exception as e:  # keep the run going; the row records the failure
                    arm = Arm(status="error", note=f"{type(e).__name__}: {e}"[:300])
                arm.udf_type = ut
                out[(name, arm_key(arm_name, ut))] = arm

    if "python" in wanted:
        spark.conf.set(TRANSPILE, "false")
        each("python", lambda n, fn, rt, df, cols, ut: Arm(df.select(mk(fn, rt, ut)(*cols))), "udf")
    if "arrow" in wanted:  # legacy arm = python arm with udf type arrow
        spark.conf.set(TRANSPILE, "false")
        each(
            "arrow",
            lambda n, fn, rt, df, cols, ut: Arm(df.select(F.udf(fn, rt, useArrow=True)(*cols))),
            "arrow",
            types=["plain"],
        )
    if "static" in wanted:
        spark.conf.set(TRANSPILE, "true")
        spark.conf.set(TRANSPILERS, "catalyst")

        def static(n, fn, rt, df, cols, ut):
            udf = mk(fn, rt, ut)
            if not udf.transpiled:
                return Arm(status="declined", note=f"catalyst transpiler declined ({UDF_TYPES[ut][0]})")
            return Arm(df.select(udf(*cols)))

        each("static", static, "none")
    if "bytecode_sql" in wanted or "bytecode_eval_java" in wanted:
        from ai_udf_transpile import conf, enable
        from ai_udf_transpile.backends.bytecode import BytecodeBackend
        from ai_udf_transpile.keys import canonical_source_from_func
        from ai_udf_transpile.worker import poll_once

        sqlite = os.path.join(tempfile.mkdtemp(prefix="aibench-bc-"), "cache.sqlite")
        catalog = enable(spark, sqlite_path=sqlite, backend="bytecode", inline_worker=False)
        fork_adapter(cfg)
        spark.conf.set(TRANSPILE, "true")
        spark.conf.set(TRANSPILERS, "ai")
        conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)
        if "bytecode_sql" in wanted:

            def bc(n, fn, rt, df, cols, ut):
                mk(fn, rt, ut)  # queues the pending catalog row (if the hook is invoked for this UDF type)
                t_fill = time.perf_counter()
                poll_once(catalog, BytecodeBackend(), spark)  # False when already filled (other UDF type)
                fill_s = time.perf_counter() - t_fill
                with catalog._lock:
                    row = catalog._conn.execute(
                        "SELECT status, error FROM cache WHERE source_text = ?",
                        (canonical_source_from_func(fn),),
                    ).fetchone()
                if row is None:
                    return Arm(
                        status="declined", note=f"ai hook not invoked for {UDF_TYPES[ut][0]}", fill_s=fill_s
                    )
                if row[0] != "success":
                    return Arm(
                        status="declined", note=f"bytecode fill {row[0]}: {row[1]}"[:300], fill_s=fill_s
                    )
                t_look = time.perf_counter()
                udf = mk(fn, rt, ut)
                lookup_s = time.perf_counter() - t_look
                if not udf.transpiled:
                    return Arm(
                        status="declined",
                        note=f"no catalog hit after fill ({UDF_TYPES[ut][0]})",
                        fill_s=fill_s,
                        lookup_s=lookup_s,
                    )
                return Arm(df.select(udf(*cols)), fill_s=fill_s, lookup_s=lookup_s)

            each("bytecode_sql", bc, "none")
        if "bytecode_eval_java" in wanted:
            from ai_udf_transpile.backends.base import BackendDecline
            from ai_udf_transpile.backends.bytecode_eval import emit_java_eval
            from ai_udf_transpile.javac import compile_java, register_java_udf, verify_function_name

            def jv(n, fn, rt, df, cols, ut):
                try:
                    em = emit_java_eval(fn)
                except BackendDecline as e:  # unsupported opcode: a decline, not a failure
                    return Arm(status="declined", note=f"bytecode eval: {e}"[:300])
                comp = compile_java(spark, em.java_source, em.class_name)
                sql_name = verify_function_name("bce", comp.jar_bytes)
                register_java_udf(spark, sql_name, comp.class_name, comp.jar_bytes, rt, janino=comp.janino)
                return Arm(df.select(F.expr(f"{sql_name}({', '.join(cols)})")))

            # a Java UDF replaces the Python UDF entirely: independent of the UDF type
            each("bytecode_eval_java", jv, "none", types=["plain"])
    ai_arms = [(a, k) for a, k in (("ai_sql", "catalyst"), ("ai_java", "java_udf")) if a in wanted]
    if ai_arms:
        from ai_udf_transpile import conf, enable, shutdown

        cat_dir = cfg["ai"].get("catalog_dir", "")
        for arm_name, kind in ai_arms:
            src = os.path.join(cat_dir, f"{kind}.sqlite")
            if not os.path.isfile(src):
                for ut in udf_types:
                    for name in funcs:
                        out[(name, arm_key(arm_name, ut))] = Arm(
                            status="declined", note=f"no catalog {src}", udf_type=ut
                        )
                continue
            # replay only: a private copy of the catalog (SQLite on a network mount is unsafe),
            # no worker, no backend calls
            tmp = os.path.join(tempfile.mkdtemp(prefix=f"aibench-{kind}-"), f"{kind}.sqlite")
            _private_copy(src, tmp)
            shutdown()
            enable(spark, sqlite_path=tmp, inline_worker=False)
            fork_adapter(cfg)
            spark.conf.set(TRANSPILE, "true")
            spark.conf.set(TRANSPILERS, "ai")
            conf.set_value(conf.TARGETS, kind, spark)
            conf.set_value(conf.AI_REPRESENTATION, cfg["ai"].get("representation", "source"), spark)
            conf.set_value(conf.PARTY_ON_STRINGS, "true", spark)

            def ai(n, fn, rt, df, cols, ut, kind=kind):
                t_look = time.perf_counter()
                udf = mk(fn, rt, ut)
                lookup_s = time.perf_counter() - t_look
                if not udf.transpiled:
                    return Arm(
                        status="declined",
                        note=f"no accepted {kind} rewrite in catalog ({UDF_TYPES[ut][0]})",
                        lookup_s=lookup_s,
                    )
                return Arm(df.select(udf(*cols)), lookup_s=lookup_s)

            # AI arms are not valid for scalar pandas UDFs (their bodies see Series, not scalars)
            each(arm_name, ai, "none", types=[t for t in udf_types if t != "pandas"])
    if "ai_rust" in wanted:
        for name in funcs:
            out[(name, "ai_rust")] = Arm(status="not_implemented", note="Rust/Comet arm is not wired")
    return out
