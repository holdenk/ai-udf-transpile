# SPDX-License-Identifier: Apache-2.0
"""AI-backed Python UDF transpilation for Apache Spark."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import logging
import os
import textwrap
from typing import Any, Callable, Optional

from ai_udf_transpile import conf
from ai_udf_transpile.catalog import (
    AWAITING_APPROVAL,
    UNCHECKED_TOLERANCE,
    configured_tolerance,
    payload_digest,
    publish_verified,
)
from ai_udf_transpile.keys import (
    canonical_source,
    canonical_source_from_func,
    closure_fingerprint,
    extract_captures,
    udf_function_ast,
    udf_key,
)
from ai_udf_transpile.targets import KIND_CATALYST, KIND_GPU_KERNEL, KIND_JAVA_UDF, KIND_RUST, TranspileResult
from ai_udf_transpile.types import (
    categories_for_spark_types,
    input_categories,
    input_spark_types,
    return_spark_type,
    types_known,
)

__version__ = "0.1.0"

logger = logging.getLogger(__name__)


def _function_ast(func: Callable[..., Any]) -> ast.FunctionDef:
    src = textwrap.dedent(inspect.getsource(func))
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node
    raise ValueError("register_impl requires a def statement (a lambda has no annotations to key)")


def _public_params(func: Callable[..., Any], function_ast: ast.FunctionDef) -> list[str]:
    params = [arg.arg for arg in function_ast.args.args]
    if inspect.ismethod(func):
        return params[1:]
    return params


def _default_sqlite_path(spark: Any) -> str:
    local_dir = "/tmp"
    if spark is not None:
        try:
            local_dir = spark.conf.get("spark.local.dir", "/tmp") or "/tmp"
        except Exception:
            local_dir = "/tmp"
    if "," in local_dir:
        local_dir = local_dir.split(",")[0].strip()
    return os.path.join(local_dir, "ai_udf_transpile.sqlite")


_ansi_on = conf.ansi_enabled
AnsiModeRequired = conf.AnsiModeRequired


def enable(
    spark: Any,
    *,
    catalog: Optional[str] = None,
    table: Optional[str] = None,
    backend: Optional[str] = None,
    inline_worker: Optional[bool] = None,
    sqlite_path: Optional[str] = None,
) -> Any:
    """Register the ``ai`` transpiler, open the catalog, optionally start the inline worker.

    Requires ANSI mode (``spark.sql.ansi.enabled=true``, Spark 4's default):
    raises :class:`AnsiModeRequired` before touching the session otherwise.
    """
    from ai_udf_transpile.catalog import open_catalog
    from ai_udf_transpile.catalog.delta import require_delta
    from ai_udf_transpile.export import import_configured
    from ai_udf_transpile.transpiler import register_transpiler, set_catalog, set_session
    from ai_udf_transpile.worker import maybe_start_inline, stop_inline

    # Before anything is registered or written: a refused enable() leaves
    # the session exactly as it found it.
    conf.require_ansi(spark, "ai_udf_transpile.enable()")

    register_transpiler()
    set_session(spark)

    kind = (catalog or conf.DEFAULTS[conf.CATALOG]).strip().lower()
    if kind == "delta":
        require_delta(spark)
    conf.set_value(conf.CATALOG, kind, spark)

    path = str(sqlite_path) if sqlite_path is not None else _default_sqlite_path(spark)
    conf.set_value(conf.SQLITE_PATH, path, spark)
    if table is not None:
        conf.set_value(conf.TABLE, table, spark)
    chosen_backend = backend if backend is not None else conf.default_backend()
    # Stamp only an explicit choice. A blanket default write lands in the
    # _RUNTIME overlay, which beats spark.conf, and would permanently shadow
    # conf values the caller set before enable().
    if backend is not None or os.environ.get("AI_UDF_TRANSPILE_BACKEND"):
        conf.set_value(conf.BACKEND, chosen_backend, spark)
    # Stamp only an explicit env choice: get_value's default path already
    # returns 5 under GITHUB_ACTIONS, so a blanket stamp would shadow a
    # spark.conf value a caller set in their own GA workflow.
    if os.environ.get("AI_UDF_TRANSPILE_MAX_EXAMPLES"):
        conf.set_value(conf.MAX_EXAMPLES, conf.default_max_examples(), spark)

    try:
        spark.conf.set("spark.sql.experimental.optimizer.transpilePyUDFs", "true")
    except Exception:
        logger.debug("could not set transpilePyUDFs", exc_info=True)

    try:
        current = spark.conf.get("spark.sql.experimental.optimizer.pyTranspilers", "catalyst") or "catalyst"
    except Exception:
        current = "catalyst"
    names = [n.strip() for n in current.split(",") if n.strip()]
    if "catalyst" not in names:
        names.insert(0, "catalyst")
    if "ai" not in names:
        names.append("ai")
    try:
        spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", ",".join(names))
    except Exception:
        logger.debug("could not set pyTranspilers", exc_info=True)

    opened = open_catalog(spark, sqlite_path=path)
    set_catalog(opened)
    import_configured(opened, spark)

    use_inline = (
        conf.get_bool(conf.INLINE_WORKER, spark, True) if inline_worker is None else bool(inline_worker)
    )
    conf.set_value(conf.INLINE_WORKER, "true" if use_inline else "false", spark)
    if use_inline:
        maybe_start_inline(spark, opened)
    else:
        stop_inline()
    return opened


def shutdown() -> None:
    """Stop the inline worker and drop session/catalog globals (for tests)."""
    from ai_udf_transpile.sampling import flush_samples
    from ai_udf_transpile.transpiler import get_catalog, set_catalog, set_session
    from ai_udf_transpile.worker import stop_inline

    stop_inline()
    flush_samples()
    catalog = get_catalog()
    close = getattr(catalog, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            logger.debug("catalog close failed", exc_info=True)
    set_catalog(None)
    set_session(None)
    conf.reset_runtime()


def _claim_fresh(row: Any, spark: Any) -> bool:
    """The row's claim is younger than claimTimeoutSeconds."""
    from datetime import timedelta

    from ai_udf_transpile.catalog import parse_iso, utc_now

    claimed = parse_iso(row.claimed_at)
    timeout = conf.get_int(conf.CLAIM_TIMEOUT, spark, int(conf.DEFAULTS[conf.CLAIM_TIMEOUT]))
    return claimed is not None and utc_now() - claimed < timedelta(seconds=timeout)


def _overwrite_refusal(row: Any, result: TranspileResult, spark: Any) -> Optional[str]:
    """Why register_impl must not replace this local catalog row now; None if it may."""
    if row is None:
        return None
    if row.status in {"running", "provisional"} and _claim_fresh(row, spark):
        # A worker (or another registration) owns the row until it finishes
        # or claimTimeoutSeconds passes. Past that the owner is presumed dead
        # (a registration that crashed before promoting leaves a provisional
        # row behind, and nothing reclaims it without a worker).
        return f"a transpile of this UDF is in flight (status={row.status}); retry once it finishes"
    same_payload = (row.target_kind, row.catalyst_sql, row.impl_source, row.impl_class) == (
        result.kind,
        result.sql,
        result.impl_source,
        result.class_name,
    )
    # A different payload is a new candidate and clears the review, like any
    # new payload. The same one would stand in for the reviewer: human rows
    # are never gated.
    if same_payload and row.status == AWAITING_APPROVAL:
        return "this exact rewrite is awaiting approval; approve or reject it with ai_udf_transpile.approve"
    if same_payload and row.status != "success" and row.reviewed_at:
        return f"{row.reviewed_by or 'a reviewer'} rejected this exact rewrite"
    # A retry clears the stamp and replaces the candidate; rejected_digests
    # keeps the rejection, as it does for shared-table rows.
    candidate = dataclasses.replace(
        row,
        target_kind=result.kind,
        catalyst_sql=result.sql,
        impl_source=result.impl_source,
        impl_class=result.class_name,
        impl_entry=result.entry,
        impl_binary=result.binary,
    )
    if row.status != "success" and payload_digest(candidate) in row.rejected_digests:
        return "a reviewer rejected this exact rewrite"
    return None


def _restore_success(catalog: Any, row: Any) -> None:
    """Put back a serving success that a failed registration replaced, publish state included."""
    catalog.upsert_success(
        udf_key=row.udf_key,
        source_text=row.source_text,
        param_names=list(row.param_names),
        input_types=list(row.input_types),
        input_categories=list(row.input_categories),
        return_type=row.return_type,
        spark_version=row.spark_version,
        closure_fingerprint=row.closure_fingerprint,
        captures=dict(row.captures),
        result=row.as_result(),
        origin=row.origin or "unknown",
        hypothesis_passed=row.hypothesis_passed,
        tolerance=row.tolerance,
        reviewed_by=row.reviewed_by,
        reviewed_at=row.reviewed_at,
        test_digest=row.test_digest,
        test_spec=row.test_spec,
        publish_ready=row.publish_ready,
        written_back_at=row.written_back_at,
    )


def register_impl(
    spark: Any,
    func: Callable[..., Any],
    *,
    kind: str = KIND_CATALYST,
    catalyst_sql: Optional[str] = None,
    impl_source: Optional[str] = None,
    impl_class: Optional[str] = None,
    impl_binary: Optional[bytes] = None,
    impl_entry: Optional[str] = None,
    input_types: Optional[list[str]] = None,
    return_type: Any = None,
    verify: bool = True,
) -> Any:
    """Write a human-provided rewrite into the catalog (origin='human').

    ``kind="rust"`` takes the row function as ``impl_source`` (see
    ``ai_udf_transpile.rustc``) and needs the ``rust`` target enabled under
    Comet; the first registration against a Comet SDK blocks while cargo
    compiles arrow.

    With ``verify=False`` the rewrite is staged unverified: it is served only
    after a worker re-verifies it (origin='human' rows are verified without a
    backend run), and it is not published to the shared writeback table until
    then. It still must pass the reconstruction smoke test.
    """
    from ai_udf_transpile.backends.human import ORIGIN
    from ai_udf_transpile.rapids import verify_result
    from ai_udf_transpile.transpiler import get_catalog
    from ai_udf_transpile.verify import hypothesis_check

    catalog = get_catalog()
    if catalog is None:
        raise RuntimeError("call ai_udf_transpile.enable(spark) before register_impl")
    if spark is not None:
        conf.require_ansi(spark, "register_impl")

    function_ast = udf_function_ast(func, _function_ast(func))
    params = _public_params(func, function_ast)
    declared_return = return_type
    if declared_return is None:
        raise ValueError("register_impl requires return_type (Spark DataType or simpleString)")
    if not types_known(function_ast, params, declared_return) and not (
        input_types and return_spark_type(declared_return)
    ):
        raise ValueError("register_impl requires known input and output types")
    in_types = input_types or input_spark_types(function_ast, params)
    in_cats = input_categories(function_ast, params) or categories_for_spark_types(in_types or [])
    out_type = return_spark_type(declared_return)
    if in_types is None or out_type is None:
        raise ValueError("register_impl requires known input_types and return_type")
    captures = extract_captures(func, function_ast, params)
    if captures is None:
        raise ValueError("register_impl cannot key this UDF (unsupported captures)")
    source = canonical_source(function_ast)
    fingerprint = closure_fingerprint(captures)
    version = str(getattr(spark, "version", "unknown"))
    key = udf_key(source, params, in_types, out_type, version, fingerprint)
    result = TranspileResult(
        kind=kind,
        sql=catalyst_sql,
        java_source=None if kind == KIND_RUST else impl_source,
        rust_source=impl_source if kind == KIND_RUST else None,
        class_name=impl_class,
        binary=impl_binary,
        entry=impl_entry,
    )
    if kind not in {KIND_CATALYST, KIND_JAVA_UDF, KIND_RUST, KIND_GPU_KERNEL}:
        raise ValueError(f"register_impl kind must be catalyst, java_udf, rust or gpu_kernel, not {kind}")
    if not result.reconstructable():
        raise ValueError("register_impl needs catalyst_sql, a java_udf payload, or rust impl_source")
    if kind == KIND_GPU_KERNEL and not (impl_entry and impl_entry.strip()):
        raise ValueError("register_impl kind=gpu_kernel needs the CUDA kernel source in impl_entry")
    if kind == KIND_RUST:
        # A Rust UDF that Comet cannot run fails the query; refuse up front
        # rather than store a row no lookup here would serve.
        from ai_udf_transpile.rustc import rust_signature, rust_unservable, supports_types

        if not supports_types(in_types, out_type):
            raise ValueError(f"rust target does not support ({', '.join(in_types)}) -> {out_type}")
        reason = rust_unservable(spark)
        if reason:
            raise ValueError(
                f"register_impl kind=rust cannot run in this session: {reason}. "
                f"impl_source must define: {rust_signature(in_types, out_type)}"
            )

    # Local rows only: a write-back catalog's get() falls through to the
    # shared table, whose rows are backfilled (and parked) by lookup, not here.
    refusal = _overwrite_refusal(catalog.get_local(key), result, spark)
    if refusal:
        raise ValueError(f"register_impl refused: {refusal}")

    hyp: Optional[bool] = None
    tolerance = configured_tolerance(spark) if verify else UNCHECKED_TOLERANCE
    if verify:
        # Verify against any real rows recorded for this UDF, like the worker
        # does: for multi-param UDFs the built-in examples vary one param at a
        # time, so without samples whole input regions (e.g. a valid timestamp
        # string AND a parseable duration) are never exercised and a wrong
        # rewrite can pass vacuously.
        samples: list = []
        try:
            samples = catalog.samples_for(key)
        except Exception:
            pass
        string_formats: dict[int, str] = {}
        try:
            string_formats = catalog.string_formats_for(key)
        except Exception:
            pass
        # gpu_kernel: the java class is checked here, the kernel on a GPU. A
        # kernel that cannot be checked (no RAPIDS, gpuKernel off) or that
        # fails is dropped with a warning and the row is stored as java_udf.
        ok, err = verify_result(
            hypothesis_check,
            source_text=source,
            captures=captures,
            result=result,
            input_types=in_types,
            return_type=out_type,
            spark=spark,
            max_examples=conf.get_int(conf.MAX_EXAMPLES, spark, int(conf.default_max_examples())),
            func=func,
            samples=samples,
            tolerance=tolerance,
            # Served only with partyOnStrings on, so verified that way (as the worker does).
            party_on_strings=True,
            min_string_evidence=conf.get_int(conf.MIN_STRING_EVIDENCE, spark, 0),
            structured_strings=conf.get_bool(conf.STRUCTURED_STRINGS, spark, True),
            string_formats=string_formats,
        )
        if not ok:
            existing = catalog.get(key)
            if existing is None:
                catalog.insert_pending(
                    udf_key=key,
                    source_text=source,
                    param_names=params,
                    input_types=in_types,
                    input_categories=in_cats,
                    return_type=out_type,
                    spark_version=version,
                    closure_fingerprint=fingerprint,
                    captures=captures,
                )
                catalog.mark_failed(key, err or "register_impl verify failed", origin=ORIGIN, result=result)
            elif not existing.reconstructable():
                # No live verified payload to protect; record the failure.
                catalog.mark_failed(key, err or "register_impl verify failed", origin=ORIGIN, result=result)
            # else: a verified success already serves this key; leave it alone.
            raise ValueError(f"register_impl Hypothesis failed: {err}")
        hyp = True

    # Checked again: verification can take a while, and a worker may have
    # claimed the row meanwhile.
    previous = catalog.get_local(key)
    refusal = _overwrite_refusal(previous, result, spark)
    if refusal:
        raise ValueError(f"register_impl refused: {refusal}")
    # Hidden until promote_success below, regardless of verify: a concurrent
    # lookup must never observe a HIT before the reconstruction smoke test
    # has actually passed.
    catalog.upsert_success(
        udf_key=key,
        source_text=source,
        param_names=params,
        input_types=in_types,
        input_categories=in_cats,
        return_type=out_type,
        spark_version=version,
        closure_fingerprint=fingerprint,
        captures=captures,
        result=result,
        origin=ORIGIN,
        hypothesis_passed=hyp,
        visible=False,
        tolerance=tolerance,
    )
    # Value-equivalent SQL can still fail when reconstructed through
    # TranspiledPythonUDF (param refs inside higher-order lambdas are not
    # substituted) and take the user's query down at analysis. Orthogonal to
    # Hypothesis value-checking above, so it runs even when verify=False.
    from ai_udf_transpile.verify import smoke_test_reconstruction, sql_reconstruction_error

    smoke_err = sql_reconstruction_error(result) or smoke_test_reconstruction(
        spark,
        source_text=source,
        captures=captures,
        input_types=in_types,
        return_type=out_type,
        func=func,
    )
    if smoke_err:
        if previous is not None and previous.reconstructable():
            # The rewrite that was serving stays: a replacement that fails
            # reconstruction must not leave the key with nothing.
            _restore_success(catalog, previous)
        else:
            catalog.mark_failed(key, smoke_err, origin=ORIGIN)
        raise ValueError(f"register_impl reconstruction failed: {smoke_err}")
    catalog.promote_success(key)
    if verify:
        # UNCHECKED_TOLERANCE rows are served only after a worker verifies
        # them, and the shared writeback table carries verified rows only.
        publish_verified(catalog, key)
    return key


__all__ = [
    "__version__",
    "enable",
    "register_impl",
    "shutdown",
    "canonical_source_from_func",
]
