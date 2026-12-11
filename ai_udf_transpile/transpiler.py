# SPDX-License-Identifier: Apache-2.0
"""Spark AbstractTranspiler plugin (variety='ai')."""

from __future__ import annotations

import ast
import contextlib
import contextvars
import logging
import re
import weakref
from typing import Any, Callable, Iterable, Iterator, List, Optional

from ai_udf_transpile import conf
from ai_udf_transpile.catalog import AWAITING_APPROVAL, HIT, MISS, Catalog
from ai_udf_transpile.keys import (
    canonical_source,
    closure_fingerprint,
    extract_captures,
    func_from_spark_stack,
    udf_function_ast,
    udf_key,
)
from ai_udf_transpile.targets import KIND_GPU_KERNEL, KIND_JAVA_UDF, KIND_RUST, twin_suffix
from ai_udf_transpile.types import (
    input_categories,
    input_spark_types,
    return_spark_type,
    types_known,
)

logger = logging.getLogger(__name__)

_SESSION_REF: Optional[weakref.ReferenceType] = None
_CATALOG: Optional[Catalog] = None
_TRANSPILER_CLS: Any = None


def set_session(spark: Any) -> None:
    global _SESSION_REF
    _SESSION_REF = weakref.ref(spark) if spark is not None else None


def get_session() -> Any:
    return _SESSION_REF() if _SESSION_REF is not None else None


def set_catalog(catalog: Optional[Catalog]) -> None:
    global _CATALOG
    _CATALOG = catalog


def get_catalog() -> Optional[Catalog]:
    return _CATALOG


def _pin_session(spark: Any) -> None:
    if spark is None:
        return
    try:
        from pyspark.sql import SparkSession

        SparkSession._activeSession = spark
        SparkSession._instantiatedSession = spark
        jvm = getattr(spark, "_jvm", None)
        jspark = getattr(spark, "_jsparkSession", None)
        if jvm is not None and jspark is not None:
            SparkSession._get_j_spark_session_class(jvm).setActiveSession(jspark)
    except Exception:
        logger.debug("could not pin SparkSession to this thread", exc_info=True)


# The function names _reconstruct_column registers: javac.verify_function_name
# ("ai_udf" / "ai_udf_gpu") and rustc's library names ("ai_udf_rs_"). Every
# such rewrite is served as exactly `CAST(<name>(args) AS <type>)`, so the call
# is anchored to the head of the expression: the same name inside a SQL
# rewrite's string literal (or anywhere but the outermost call) is not a match.
_SERVED_CALL = re.compile(r"^(?:Column<['\"]?)?CAST\(ai_udf_(rs_|gpu_)?[0-9a-f]{16}\(", re.IGNORECASE)
_SERVED_KINDS = {"rs_": "rust", "gpu_": "gpu_kernel", "": "java_udf"}


def served_kind(udf: Any) -> Optional[str]:
    """The rewrite kind a constructed ``UserDefinedFunction`` actually carries.

    Read from the served expression itself, not the catalog or the targets
    conf: a gpu_kernel row can serve its java class, and a twin key can hold
    a different kind than the main one. None when not
    transpiled; ``catalyst`` for SQL, or ``java_udf`` / ``gpu_kernel`` /
    ``rust`` when the expression calls a function this plugin registered.
    """
    transpiled = getattr(udf, "transpiled", None)
    if not transpiled:
        return None
    for part in transpiled:
        found = _SERVED_CALL.match(str(part).strip())
        if found:
            prefix = (found.group(1) or "").lower()
            return _SERVED_KINDS.get(prefix, "catalyst")
    return "catalyst"


def _reconstruct_column(row: Any, return_type: Any, spark: Any) -> Any:
    import pyspark.sql.functions as F

    from ai_udf_transpile.verify import pin_param_types, pinned_param

    _pin_session(spark)
    input_types = list(getattr(row, "input_types", None) or [])
    if row.target_kind == "catalyst" and row.catalyst_sql:
        # Pinned: the call may bind a narrower column than the bigint / double
        # the rewrite was verified on (verify._PINNED_PARAM_TYPES).
        return F.expr(pin_param_types(row.catalyst_sql, input_types)).cast(return_type)
    if row.target_kind in ("java_udf", "gpu_kernel"):
        n = len(row.param_names)
        args = ", ".join(pinned_param(i, input_types) for i in range(n))
        if spark is not None and row.impl_class and (row.impl_binary or row.impl_source):
            from ai_udf_transpile.javac import compile_java, register_java_udf, verify_function_name

            binary = row.impl_binary
            class_name = row.impl_class
            if binary is None and row.impl_source:
                # Compiled under its content-addressed name (javac.unique_class_name),
                # which a row stored before that rename does not carry.
                compiled = compile_java(spark, row.impl_source, row.impl_class)
                binary, class_name = compiled.jar_bytes, compiled.class_name
            if row.target_kind == "gpu_kernel":
                gpu = _gpu_kernel_column(row, class_name, binary, args, return_type, spark)
                if gpu is not None:
                    return gpu
                # No RAPIDS here, the conf is off, or the wrapper would not
                # load: the row's java class is the verified CPU path.
            # Content-addressed like the verify path: a key-addressed name
            # would keep serving a stale jar after a re-verify stored new
            # bytes for the same key (the artifact cache refuses overwrite
            # and the classloader will not reload the old class name).
            fname = verify_function_name("ai_udf", binary)
            register_java_udf(spark, fname, class_name, binary, return_type)
            return F.expr(f"{fname}({args})").cast(return_type)
        if row.impl_source:
            logger.debug("java_udf impl_source without impl_class; cannot reconstruct")
            return None
    if row.target_kind == "rust":
        return _reconstruct_rust(row, return_type, spark)
    return None


def _reconstruct_rust(row: Any, return_type: Any, spark: Any) -> Any:
    """A Rust rewrite, or None wherever attaching it could fail the query.

    Spark cannot evaluate a Comet native UDF, so "not sure" means the Python
    UDF: target switched off, Comet not live, a master whose executors may
    not see the library. A library that is not built yet (a row from the
    shared table, a wiped cache) starts a background build and keeps Python
    for now -- UDF definition never waits on cargo.
    """
    from ai_udf_transpile import rustc

    if not row.impl_source or not rustc.supports_types(row.input_types, row.return_type):
        return None
    # A row from the shared table was verified by whoever wrote it, not here.
    # SQL and jars are served as-is; source about to become native code in
    # this process gets the scan again first.
    from ai_udf_transpile.verify import rejected_rewrite

    if rejected_rewrite(row.as_result()):
        logger.debug("rust rewrite for %s not served: forbidden construct", row.udf_key[:12])
        return None
    reason = rustc.rust_unservable(spark)
    if reason:
        logger.debug("rust rewrite for %s not served: %s", row.udf_key[:12], reason)
        return None
    compiled = rustc.cached_library(spark, row.impl_source, row.input_types, row.return_type)
    if compiled is None:
        rustc.compile_in_background(spark, row.impl_source, row.input_types, row.return_type)
        return None
    import pyspark.sql.functions as F

    rustc.register_rust_udf(spark, compiled, row.input_types, row.return_type)
    return F.expr(rustc.call_expr(compiled.name, row.input_types)).cast(return_type)


_TWIN_ROUTING: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "ai_udf_twin_routing", default=frozenset()
)


@contextlib.contextmanager
def twin_routing(excluded: Iterable[str]) -> Iterator[None]:
    """Resolve UDFs to the twin key excluding these kinds inside the block (the
    worker's smoke test of a twin row must reconstruct that row, not the main one)."""
    token = _TWIN_ROUTING.set(_TWIN_ROUTING.get() | frozenset(excluded))
    try:
        yield
    finally:
        _TWIN_ROUTING.reset(token)


@contextlib.contextmanager
def no_rust_routing() -> Iterator[None]:
    with twin_routing({KIND_RUST}):
        yield


# Statuses whose row holds a payload that is served, or will be once checked
# or approved. A failed or pending row's kind is no promise of the next one.
_LIVE = frozenset({"success", "provisional", AWAITING_APPROVAL})


def _unwanted_kind(row: Any, spark: Any) -> Optional[str]:
    """The kind of ``row`` if this session would never serve it, else None.

    Rust: this session cannot run it (any status, as before). Otherwise a live
    row of a kind outside ``targets``; a gpu_kernel row counts as java_udf, as
    in the worker.
    """
    if row is None or not row.target_kind:
        return None
    if row.target_kind == KIND_RUST:
        return KIND_RUST if _rust_elsewhere(row, spark) else None
    if row.status not in _LIVE:
        return None
    kind = KIND_JAVA_UDF if row.target_kind == KIND_GPU_KERNEL else row.target_kind
    return None if kind in conf.get_csv(conf.TARGETS, spark, conf.DEFAULTS[conf.TARGETS]) else kind


def _peek(catalog: Any, key: str, spark: Any) -> list[Any]:
    """Side-effect-free reads of every row lookup could act on or serve for ``key``."""
    local = catalog.get(key)
    rows = [local]
    # WritebackCatalog.get already returns the remote row when there is no
    # local one. Behind a local row, lookup can still fall through to the
    # remote, except when the local row is a success this session serves.
    remote = getattr(catalog, "remote_success", None)
    if local is not None and callable(remote):
        if not (local.status == "success" and _unwanted_kind(local, spark) is None):
            rows.append(remote(key))
    return rows


def route_key(catalog: Any, spark: Any, version: str, key_of: Callable[[str], str]) -> tuple[str, str]:
    """The (spark_version, key) this session serves and fills a UDF under.

    The cache key has no kind, so a row this session would never serve (Rust
    it cannot run, or a kind outside its targets) sends it to a twin key
    whose spark_version excludes that kind, with its own rewrite. The other
    row is never touched: decided on side-effect-free reads, before lookup,
    which may park a row for approval or re-queue it.
    """
    excluded = set(_TWIN_ROUTING.get())
    while True:
        twin_version = version + twin_suffix(excluded)
        key = key_of(twin_version)
        found = None
        for row in _peek(catalog, key, spark):
            kind = _unwanted_kind(row, spark)
            if kind is not None and kind not in excluded:
                found = kind
                break
        if found is None:
            return twin_version, key
        excluded.add(found)


def _rust_elsewhere(row: Any, spark: Any) -> bool:
    """A served Rust row this session could never attach (no target, no Comet)."""
    if row.target_kind != "rust":
        return False
    from ai_udf_transpile.rustc import rust_unservable

    return rust_unservable(spark) is not None


def _gpu_kernel_column(
    row: Any, class_name: str, binary: Any, args: str, return_type: Any, spark: Any
) -> Any:
    """The RapidsUDF wrapper of a gpu_kernel row as a Column, or None to serve the java class."""
    import pyspark.sql.functions as F

    from ai_udf_transpile.javac import register_java_udf, verify_function_name
    from ai_udf_transpile.rapids import serving_class

    wrapper = serving_class(spark, class_name, binary)
    if wrapper is None:
        return None
    try:
        fname = verify_function_name("ai_udf_gpu", binary)
        register_java_udf(spark, fname, wrapper, binary, return_type)
        return F.expr(f"{fname}({args})").cast(return_type)
    except Exception:
        logger.debug("gpu_kernel wrapper did not register; serving the java class", exc_info=True)
        return None


def _spark_version(spark: Any) -> str:
    if spark is None:
        return "unknown"
    try:
        return str(spark.version)
    except Exception:
        return "unknown"


_ALLOW_STRING_INPUTS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ai_udf_allow_string_inputs", default=False
)


@contextlib.contextmanager
def allow_string_inputs() -> Iterator[None]:
    """Lift the ``partyOnStrings`` gate inside the block, in this context only.

    For the reconstruction smoke test: the worker and ``register_impl`` verify
    string rows with the flag off too, and a probe the gate declined would
    report no opinion and let the row be promoted unchecked. Queries on other
    threads still see the gate.
    """
    token = _ALLOW_STRING_INPUTS.set(True)
    try:
        yield
    finally:
        _ALLOW_STRING_INPUTS.reset(token)


def inputs_refused(in_cats: list[str], spark: Any) -> Optional[str]:
    """Why a UDF with these input categories is not transpiled here, or None.

    String inputs need ``partyOnStrings``: random text is weak evidence for
    a string UDF, so with the flag off (the default) the Python UDF runs.
    """
    allowed = conf.get_csv(conf.INPUT_CATEGORIES, spark, conf.DEFAULTS[conf.INPUT_CATEGORIES])
    gated = [cat for cat in in_cats if cat not in allowed]
    if gated:
        return f"inputs {sorted(set(gated))} not enabled by {conf.INPUT_CATEGORIES}"
    if (
        "string" in in_cats
        and not _ALLOW_STRING_INPUTS.get()
        and not conf.get_bool(conf.PARTY_ON_STRINGS, spark, False)
    ):
        return f"string inputs need {conf.PARTY_ON_STRINGS}=true"
    return None


def _maybe_wrap_sampling(spark: Any, key: str, in_cats: list[str], params: list[str]) -> None:
    """Wrap the UDF-under-construction's func so real rows land in the samples table."""
    if spark is None or not ({"string", "map", "timestamp", "array"} & set(in_cats)):
        return
    try:
        if not conf.get_bool(conf.SAMPLING, spark, conf.DEFAULTS[conf.SAMPLING] == "true"):
            return
        if conf.get_value(conf.CATALOG, spark, conf.DEFAULTS[conf.CATALOG]).strip().lower() != "sqlite":
            return
        from ai_udf_transpile.sampling import (
            udf_instance_from_spark_stack,
            wrap_for_sampling,
            wrap_for_sampling_accumulator,
        )

        instance = udf_instance_from_spark_stack()
        func = getattr(instance, "func", None)
        if instance is None or func is None:
            return
        sqlite_path = conf.get_value(conf.SQLITE_PATH, spark, "")
        max_samples = conf.get_int(conf.MAX_SAMPLES, spark, int(conf.DEFAULTS[conf.MAX_SAMPLES]))
        if conf.get_bool(conf.SAMPLING_ACCUMULATOR, spark, False):
            instance.func = wrap_for_sampling_accumulator(
                func, key, list(params), sqlite_path, max_samples, spark.sparkContext
            )
        else:
            instance.func = wrap_for_sampling(func, key, sqlite_path, max_samples)
    except Exception:
        logger.debug("could not wrap UDF for sampling", exc_info=True)


def get_transpiler_class() -> type[Any]:
    global _TRANSPILER_CLS
    if _TRANSPILER_CLS is not None:
        return _TRANSPILER_CLS
    from pyspark.sql.transpile import AbstractTranspiler

    class AITranspiler(AbstractTranspiler):
        variety = "ai"

        def _transpile_from_ast(
            self,
            src: Optional[str],
            ast_info: ast.AST,
            function_ast: ast.FunctionDef,
            params: List[str],
            returnType: Any,
            param_categories: Optional[dict] = None,
        ) -> Optional[Any]:
            del src, ast_info, param_categories
            spark = get_session()
            # ANSI was checked at enable(); a session that turned it off since
            # keeps its Python UDFs. Rewrites are verified under ANSI only.
            if spark is not None and not conf.ansi_enabled(spark):
                logger.debug("spark.sql.ansi.enabled is off; declining")
                return None
            try:
                func = func_from_spark_stack()
                function_ast = udf_function_ast(func, function_ast)
                if not types_known(function_ast, params, returnType):
                    return None
                in_types = input_spark_types(function_ast, params)
                in_cats = input_categories(function_ast, params)
                out_type = return_spark_type(returnType)
                if in_types is None or in_cats is None or out_type is None:
                    return None
                refused = inputs_refused(in_cats, spark)
                if refused:
                    logger.debug("input categories %s gated out: %s", in_cats, refused)
                    return None
                captures = extract_captures(func, function_ast, params)
                if captures is None:
                    return None
                source = canonical_source(function_ast)
                fingerprint = closure_fingerprint(captures)
                catalog = get_catalog()
                if catalog is None:
                    return None
                version, key = route_key(
                    catalog,
                    spark,
                    _spark_version(spark),
                    lambda v: udf_key(source, params, in_types, out_type, v, fingerprint),
                )
                kind, row = catalog.lookup(key, spark=spark)
                # The kind check again: the row may have changed since route_key read it.
                if kind == HIT and row is not None and _unwanted_kind(row, spark) is None:
                    try:
                        return _reconstruct_column(row, returnType, spark)
                    except Exception:
                        logger.debug("Column reconstruction failed", exc_info=True)
                        return None
                if kind == MISS:
                    catalog.insert_pending(
                        udf_key=key,
                        source_text=source,
                        param_names=list(params),
                        input_types=in_types,
                        input_categories=in_cats,
                        return_type=out_type,
                        spark_version=version,
                        closure_fingerprint=fingerprint,
                        captures=captures,
                    )
                    _maybe_wrap_sampling(spark, key, in_cats, params)
                return None
            except Exception:
                logger.debug("AITranspiler declined due to exception", exc_info=True)
                return None

    _TRANSPILER_CLS = AITranspiler
    return AITranspiler


def register_transpiler() -> type[Any]:
    cls = get_transpiler_class()
    cls.register()
    return cls
