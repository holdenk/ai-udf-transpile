# SPDX-License-Identifier: Apache-2.0
"""Worker: claim pending rows, run a backend, Hypothesis-gate, write success/failed.

``process_row`` is the unit of work. vNext could feed it keys from Kafka; v1 polls
SQLite/Delta. Do not deploy a broker.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from dataclasses import replace
from typing import Any, Callable, Optional

from ai_udf_transpile import conf, review
from ai_udf_transpile.approval import SERVE, STALE, gate, row_approval_reasons
from ai_udf_transpile.backends import get_backend
from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.catalog import Catalog, configured_tolerance, open_catalog, publish_verified
from ai_udf_transpile.rapids import offered_abi, verify_result
from ai_udf_transpile.sandbox import make_sandbox
from ai_udf_transpile.targets import (
    KIND_GPU_KERNEL,
    KIND_JAVA_UDF,
    KIND_RUST,
    TranspileResult,
    excluded_kinds,
)
from ai_udf_transpile.verify import (
    hypothesis_check,
    rejected_rewrite,
    smoke_test_reconstruction,
    sql_reconstruction_error,
)

logger = logging.getLogger(__name__)

_stop = threading.Event()
_thread: Optional[threading.Thread] = None
_thread_lock = threading.Lock()


def stop_inline() -> None:
    _stop.set()
    thread = _thread
    if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
        thread.join(timeout=5)


def inline_thread_alive() -> bool:
    return _thread is not None and _thread.is_alive()


def _reported_model(backend: Any) -> Optional[str]:
    """Model the backend says it dispatches with (for failure paths with no result)."""
    fn = getattr(backend, "reported_model", None)
    if fn is None:
        return None
    try:
        return fn() or None
    except Exception:
        return None


def _no_rust_row(row: Any) -> bool:
    return KIND_RUST in excluded_kinds(getattr(row, "spark_version", ""))


def _rust_offered(spark: Any, input_types: list[str], return_type: str) -> bool:
    """Ask for Rust only where this session could build, verify and serve it."""
    if spark is None:
        return False
    try:
        from ai_udf_transpile.rustc import rust_offered

        return rust_offered(spark, input_types, return_type)
    except Exception:
        logger.debug("rust target probe failed; not offering rust", exc_info=True)
        return False


def _rust_refusal(spark: Any, result: TranspileResult, row: Any) -> Optional[str]:
    """Why a Rust rewrite cannot be taken here (never asked for, or not runnable)."""
    if result.kind != KIND_RUST:
        return None
    if _no_rust_row(row):
        return "rust rewrite for a row that exists because its session cannot run Rust"
    from ai_udf_transpile.rustc import rust_unservable, supports_types

    if not supports_types(row.input_types, row.return_type):
        return f"rust target does not support ({', '.join(row.input_types)}) -> {row.return_type}"
    reason = rust_unservable(spark)
    return f"rust rewrite cannot run in this session: {reason}" if reason else None


def process_row(
    catalog: Catalog,
    row: Any,
    backend: Any,
    spark: Any = None,
    *,
    verify_fn: Optional[Callable[..., tuple[bool, Optional[str]]]] = None,
    claim_token: Optional[str] = None,
) -> None:
    """Run one claimed row to success or failed. Never leaves status=running.

    Writes carry the claim token (claim()'s return, else the row's): if this
    attempt was reclaimed and the row handed to another worker, they change
    nothing.
    """
    key = row.udf_key
    token = claim_token if claim_token is not None else row.claim_token
    verify_fn = verify_fn or hypothesis_check
    origin = getattr(backend, "name", "unknown")
    model: Optional[str] = None
    result: Optional[TranspileResult] = None
    seed: Optional[TranspileResult] = None
    try:
        project = review.current_project(spark)
        cdigest = row.code_digest
        recorded = catalog.annotations_for(project, cdigest)
        annotations = recorded.annotations if recorded else {}
        if (
            (row.origin == "human")
            and (row.catalyst_sql or row.impl_class or row.impl_source)
            and row.hypothesis_passed is not False
        ):
            # hypothesis_passed=False means this payload was already rejected;
            # re-verifying it would burn every retry on the same failure, so
            # let the row go to the backend instead.
            result = row.as_result()
            result.model = None
            origin = "human"
        else:
            job = row.as_job()
            wanted = conf.get_csv(conf.TARGETS, spark, conf.DEFAULTS[conf.TARGETS])
            # A twin row exists because its sessions do not serve these kinds.
            excluded = excluded_kinds(row.spark_version)
            job.targets = [k for k in job.targets if k in wanted and k not in excluded]
            if not _no_rust_row(row) and _rust_offered(spark, job.input_types, job.return_type):
                job.targets = [*job.targets, KIND_RUST]
            if not job.targets:
                raise BackendDecline(f"no rewrite kind offered for targets={sorted(wanted)}")
            job.annotations = annotations
            seed = catalog.seed_for(project, cdigest)
            if seed is not None:
                # A rewrite from a review file; once it fails, the backend takes over.
                # A copy: compiling fills in this one, and fail_seed names the stored seed.
                result, origin = replace(seed), "manifest"
            else:
                with make_sandbox(
                    job,
                    inputs=conf.get_value(conf.AI_REPRESENTATION, spark),
                    gpu_kernel=(
                        offered_abi(spark, job.input_types, job.return_type)
                        if KIND_JAVA_UDF in job.targets
                        else None
                    ),
                ) as sandbox:
                    result = backend.run(job, sandbox)
        model = result.model
        kind = KIND_JAVA_UDF if result.kind == KIND_GPU_KERNEL else result.kind
        unasked = (
            f"answered {result.kind}, but only {job.targets} were asked for"
            if origin != "human" and kind not in job.targets
            else None
        )

        def fail(error: str, *, verification_failed: bool = False, **kw: Any) -> None:
            if origin != "manifest":
                if verification_failed and origin != "human":  # a human payload is not an AI answer
                    kw["verification_failed"] = True
                catalog.mark_failed(key, error, origin=origin, claim_token=token, **kw)
                return
            catalog.fail_seed(project, cdigest, seed)
            # now to the backend, under the same claim
            process_row(catalog, row, backend, spark, verify_fn=verify_fn, claim_token=token)

        rejected = rejected_rewrite(result) or _rust_refusal(spark, result, row) or unasked
        if rejected:
            fail(rejected, model=model or _reported_model(backend), result=result, verification_failed=True)
            logger.info("transpile rejected key=%s: %s", key[:12], rejected)
            return
        if (
            result.kind in ("java_udf", "gpu_kernel")
            and result.java_source
            and not result.binary
            and spark is not None
        ):
            from ai_udf_transpile.javac import compile_java

            try:
                compiled = compile_java(spark, result.java_source, result.class_name)
            except Exception as exc:
                if origin != "manifest":
                    raise  # failed below, keeping the source that did not compile
                # A review file's rewrite that does not build here: like one that
                # fails verification, the seed is dropped and the backend asked.
                logger.info("seed did not compile key=%s: %s", key[:12], exc)
                fail(f"{type(exc).__name__}: {exc}")
                return
            result.binary = compiled.jar_bytes
            result.class_name = compiled.class_name
        max_examples = conf.get_int(conf.MAX_EXAMPLES, spark, int(conf.default_max_examples()))
        # A string rewrite is only ever served with partyOnStrings on, so it
        # is always verified that way, even by a worker whose session has the
        # flag off (a row queued by another session in a shared catalog).
        party_on_strings = True
        tolerance = configured_tolerance(spark)
        samples: list = []
        try:
            samples = catalog.samples_for(key)
        except Exception:
            logger.debug("samples_for failed for %s", key[:12], exc_info=True)
        string_formats: dict[int, str] = {}
        try:
            string_formats = catalog.string_formats_for(key)
        except Exception:
            logger.debug("string_formats_for failed for %s", key[:12], exc_info=True)
        # A gpu_kernel result comes back gpu_kernel only if its kernel also
        # matched on a GPU; otherwise it is the java_udf it contains.
        ok, err = verify_result(
            verify_fn,
            source_text=row.source_text,
            captures=row.captures,
            result=result,
            input_types=row.input_types,
            return_type=row.return_type,
            spark=spark,
            max_examples=max_examples,
            samples=samples,
            tolerance=tolerance,
            party_on_strings=party_on_strings,
            annotations=annotations,
            param_names=row.param_names,
            min_string_evidence=conf.get_int(conf.MIN_STRING_EVIDENCE, spark, 0),
            structured_strings=conf.get_bool(conf.STRUCTURED_STRINGS, spark, True),
            string_formats=string_formats,
        )
        if ok:
            # Provisional until the smoke test passes, so a concurrent query
            # does not pick up a rewrite that fails plan analysis.
            spec = review.spec_for(
                cdigest, annotations, tolerance=tolerance, party_on_strings=party_on_strings
            )
            tdigest = review.spec_digest(spec)
            latest = catalog.annotations_for(project, cdigest)
            if tdigest != review.spec_digest(
                review.spec_for(
                    cdigest,
                    latest.annotations if latest else {},
                    tolerance=tolerance,
                    party_on_strings=party_on_strings,
                )
            ):
                # Annotated while verifying: these results are for old tests.
                catalog.requeue(key, claim_token=token)
                logger.info("annotations changed during verification key=%s; requeued", key[:12])
                return
            catalog.mark_success(
                key,
                result,
                origin,
                hypothesis_passed=True,
                visible=False,
                tolerance=tolerance,
                test_digest=tdigest,
                test_spec=spec,
                claim_token=token,
            )
            # The reconstruction hook reads the process-global catalog/session.
            # The standalone worker does not go through enable(), so pin both
            # or the smoke test no-ops and a bad rewrite is promoted. Only pin
            # when unset: a shutdown()+enable() cycle that raced this thread
            # must not have the dead catalog stomp the fresh one. The lock
            # makes the check-then-set atomic against another worker thread.
            from ai_udf_transpile.transpiler import get_catalog, set_catalog, set_session

            with _thread_lock:
                if get_catalog() is None:
                    set_catalog(catalog)
                    if spark is not None:
                        set_session(spark)
            from ai_udf_transpile.transpiler import twin_routing

            # A twin row is reached through its twin key; without forcing it,
            # a session that serves the main row's kind would smoke-test that row.
            with twin_routing(excluded_kinds(row.spark_version)):
                smoke_err = sql_reconstruction_error(result) or smoke_test_reconstruction(
                    spark,
                    source_text=row.source_text,
                    captures=row.captures,
                    input_types=row.input_types,
                    return_type=row.return_type,
                )
            if smoke_err:
                fail(smoke_err, model=model, verification_failed=True)
                logger.info("transpile failed (reconstruction) key=%s: %s", key[:12], smoke_err)
                return
            fresh = catalog.get(key)
            verdict = gate(fresh, spark, catalog) if fresh is not None else SERVE
            if verdict == STALE:
                # Annotated after the check above: these results are for old tests.
                catalog.requeue(key, claim_token=token)
                logger.info("annotations changed before approval key=%s; requeued", key[:12])
                return
            if verdict != SERVE:
                # Passed every automated check, but requireApproval says a person
                # in this project signs off first: not served, not published.
                catalog.mark_awaiting_approval(key, claim_token=token)
                logger.info(
                    "transpile awaiting approval key=%s origin=%s model=%s (%s); "
                    "review with python -m ai_udf_transpile.approve",
                    key[:12],
                    origin,
                    model,
                    "; ".join(row_approval_reasons(fresh, spark)),
                )
                return
            if not catalog.promote_success(key, claim_token=token):
                # Reclaimed meanwhile: the row is another attempt's (or a
                # register_impl's) now; publishing it is not this attempt's call.
                logger.info("transpile attempt superseded key=%s; not promoted", key[:12])
                return
            publish_verified(catalog, key)
            logger.info(
                "transpile success key=%s origin=%s model=%s kind=%s",
                key[:12],
                origin,
                model,
                result.kind,
            )
            return
        fail(err or "hypothesis failed", model=model, result=result, verification_failed=True)
        logger.info("transpile failed key=%s origin=%s: %s", key[:12], origin, err)
    except BackendDecline as exc:
        try:
            detected = getattr(exc, "model", None)
            catalog.mark_failed(
                key,
                f"declined: {exc}",
                origin=origin,
                model=detected or _reported_model(backend),
                claim_token=token,
            )
        except Exception:
            logger.exception("failed to mark declined row %s", key)
        logger.info("backend declined key=%s: %s", key[:12], exc)
    except Exception as exc:
        try:
            catalog.mark_failed(
                key,
                f"{type(exc).__name__}: {exc}",
                origin=origin,
                model=model or _reported_model(backend),
                result=result,  # e.g. the java UDF that failed to compile
                claim_token=token,
            )
        except Exception:
            logger.exception("failed to mark error row %s", key)
        logger.exception("process_row failed key=%s", key)


_ansi_warned = False


def poll_once(
    catalog: Catalog,
    backend: Any,
    spark: Any = None,
    *,
    verify_fn: Optional[Callable[..., tuple[bool, Optional[str]]]] = None,
) -> bool:
    """Reclaim stale claims, CAS-claim the oldest pending row, process it.

    Returns True if a row was claimed (whether it ended success or failed).
    A session with ANSI mode off claims nothing: its rows stay pending, with
    no retry burned, until ANSI is back on (or another worker takes them).
    """
    global _ansi_warned
    if spark is not None and not conf.ansi_enabled(spark):
        if not _ansi_warned:
            logger.error(
                "%s is off on this session; the worker will not transpile or verify until it is on",
                conf.ANSI_ENABLED,
            )
            _ansi_warned = True
        return False
    _ansi_warned = False
    timeout = conf.get_int(conf.CLAIM_TIMEOUT, spark, int(conf.DEFAULTS[conf.CLAIM_TIMEOUT]))
    max_retries = conf.get_int(conf.MAX_RETRIES, spark, int(conf.DEFAULTS[conf.MAX_RETRIES]))
    catalog.reclaim_stale(timeout, max_retries)
    row = catalog.oldest_pending()
    if row is None:
        return False
    token = catalog.claim(row.udf_key, getattr(backend, "name", "unknown"))
    if not token:
        return False
    claimed = catalog.get(row.udf_key) or row
    process_row(catalog, claimed, backend, spark, verify_fn=verify_fn, claim_token=token)
    return True


def _loop(catalog: Catalog, spark: Any) -> None:
    me = threading.current_thread()
    # Identity check retires a zombie whose replacement was started while it
    # was mid-poll; otherwise it would spin forever on its closed catalog.
    while _thread is me and not _stop.is_set():
        try:
            backend = get_backend(spark=spark)
            poll_once(catalog, backend, spark)
        except Exception:
            logger.exception("inline worker poll failed")
        # Read per iteration so a conf change applies without a restart.
        interval = conf.get_float(conf.POLL_INTERVAL, spark, float(conf.DEFAULTS[conf.POLL_INTERVAL]))
        _stop.wait(interval)


def maybe_start_inline(spark: Any, catalog: Catalog) -> None:
    global _thread
    with _thread_lock:
        thread = _thread
        if thread is not None and thread.is_alive():
            if not _stop.is_set():
                return  # healthy worker already running
            # A shutdown() raced a still-running poll (verify can take
            # minutes, the join only waits 5s). Wait a moment for it to
            # notice _stop, then replace it -- CAS row claims keep a brief
            # two-worker overlap safe.
            thread.join(timeout=5)
        _stop.clear()
        _thread = threading.Thread(
            target=_loop,
            name="ai-udf-transpile-worker",
            args=(catalog, spark),
            daemon=True,
        )
        _thread.start()
        logger.info("started inline ai-udf-transpile worker")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Poll the AI UDF transpile catalog")
    parser.add_argument("--sqlite-path", default=os.environ.get("AI_UDF_TRANSPILE_SQLITE"))
    parser.add_argument("--backend", default=os.environ.get("AI_UDF_TRANSPILE_BACKEND", "fake"))
    parser.add_argument(
        "--project",
        default=os.environ.get("AI_UDF_TRANSPILE_PROJECT") or review.DEFAULT_PROJECT,
        help="project whose annotations and approvals apply (default: $AI_UDF_TRANSPILE_PROJECT)",
    )
    parser.add_argument("--poll-interval", type=float, default=2.0)
    parser.add_argument("--once", action="store_true", help="process at most one row and exit")
    parser.add_argument("--no-spark", action="store_true", help="skip SparkSession (verify will fail)")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    if not args.sqlite_path:
        parser.error("--sqlite-path is required for the standalone worker")

    conf.set_value(conf.CATALOG, "sqlite")
    conf.set_value(conf.SQLITE_PATH, args.sqlite_path)
    conf.set_value(conf.BACKEND, args.backend)
    conf.set_value(conf.PROJECT, args.project)
    conf.set_value(conf.POLL_INTERVAL, args.poll_interval)

    spark = None
    if not args.no_spark:
        try:
            from pyspark.sql import SparkSession

            spark = SparkSession.getActiveSession() or SparkSession._instantiatedSession
            if spark is None:
                spark = (
                    SparkSession.builder.master("local[1]")
                    .appName("ai-udf-transpile-worker")
                    .config("spark.ui.enabled", "false")
                    .config("spark.sql.ansi.enabled", "true")
                    .getOrCreate()
                )
        except Exception:
            logger.exception("could not start SparkSession; verify will fail closed")
            spark = None
        # An already-active session is reused as-is: refuse it rather than
        # verify rewrites under semantics they will never be served under.
        if spark is not None and not conf.ansi_enabled(spark):
            print(
                f"ai_udf_transpile.worker requires ANSI mode: the active SparkSession has "
                f"{conf.ANSI_ENABLED} off; set it to true.",
                file=sys.stderr,
            )
            return 2

    catalog = open_catalog(spark, sqlite_path=args.sqlite_path)
    backend = get_backend(args.backend, spark)
    if args.once:
        poll_once(catalog, backend, spark)
        return 0
    _stop.clear()
    try:
        while not _stop.is_set():
            poll_once(catalog, backend, spark)
            time.sleep(args.poll_interval)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
