# SPDX-License-Identifier: Apache-2.0
"""Configuration keys under spark.sql.experimental.aiUdfTranspile.*"""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

PREFIX = "spark.sql.experimental.aiUdfTranspile."

CATALOG = PREFIX + "catalog"
SQLITE_PATH = PREFIX + "sqlitePath"
TABLE = PREFIX + "table"
BACKEND = PREFIX + "backend"
INLINE_WORKER = PREFIX + "inlineWorker"
POLL_INTERVAL = PREFIX + "pollIntervalSeconds"
CLAIM_TIMEOUT = PREFIX + "claimTimeoutSeconds"
CLI_TIMEOUT = PREFIX + "cliTimeoutSeconds"
BINARY_COCO = PREFIX + "binary.coco"
BINARY_PI = PREFIX + "binary.pi"
BINARY_CURSOR = PREFIX + "binary.cursor"
BINARY_CLAUDE = PREFIX + "binary.claude"
BINARY_CODEX = PREFIX + "binary.codex"
MAX_EXAMPLES = PREFIX + "maxExamples"
# What the AI backends see: source (AST), bytecode, or source+bytecode.
AI_REPRESENTATION = PREFIX + "aiRepresentation"
# Transpile UDFs with string inputs. Off (the default): they are refused and
# the Python UDF runs, since generated strings are weak evidence for a string
# UDF. A string rewrite is always verified on random text, the built-in
# adversarial strings ("1_000", "nan", "ß", ...) and any sampled rows.
PARTY_ON_STRINGS = PREFIX + "partyOnStrings"
# Fail verification when a string parameter was compared on fewer than this
# many rows where both sides returned a value and that parameter was not NULL.
# 0 keeps the check off.
MIN_STRING_EVIDENCE = PREFIX + "minStringEvidence"
# Draw string values in the JSON / query-string format learned from the
# sampled rows (sometimes with a missing key or a nested value).
STRUCTURED_STRINGS = PREFIX + "structuredStrings"
# Absolute numeric tolerance used while checking a rewrite, and the loosest
# tested tolerance a cached rewrite may have and still be served.
TOLERANCE = PREFIX + "tolerance"
MAX_RETRIES = PREFIX + "maxRetries"
FAIL_COOLDOWN = PREFIX + "failCooldownSeconds"
MODEL_COCO = PREFIX + "model.coco"
MODEL_PI = PREFIX + "model.pi"
MODEL_CURSOR = PREFIX + "model.cursor"
MODEL_CLAUDE = PREFIX + "model.claude"
MODEL_CODEX = PREFIX + "model.codex"
AUTO_BACKEND_PRIORITY = PREFIX + "autoBackendPriority"
ENSEMBLE_BACKENDS = PREFIX + "ensembleBackends"
INPUT_CATEGORIES = PREFIX + "inputCategories"
# Opt-in: wrap the UDF on a cache miss so executors record real argument rows
# into the SQLite catalog for verification. Off by default because it ships
# production values into the catalog file. See README "Real-row sampling".
SAMPLING = PREFIX + "sampling"
MAX_SAMPLES = PREFIX + "maxSamples"
# Opt-in: ship sampled rows to the driver in a Spark accumulator instead of
# having executors write the SQLite file, so sampling works on a real cluster.
# Classic PySpark only (Connect has no Python accumulators).
SAMPLING_ACCUMULATOR = PREFIX + "sampling.accumulator"
WRITEBACK_TABLE = PREFIX + "writebackTable"
WRITEBACK_FORMAT = PREFIX + "writebackFormat"
WRITEBACK_THRESHOLD = PREFIX + "writebackThreshold"
# Park AI rewrites in awaiting_approval until a person signs off
# (python -m ai_udf_transpile.approve). none | all | comma list of
# string,struct,map,array,binary,timestamp,network | hard. See approval.py.
REQUIRE_APPROVAL = PREFIX + "requireApproval"
# Rewrite kinds a backend may be asked for and a lookup may serve. A single
# kind pins it: the worker asks for and accepts only that kind (the bench and
# fill_targets.py fill each kind this way). `rust` (a Comet native UDF) is an
# opt-in preview, not ready for real use: Spark cannot evaluate it, so a query
# whose operator Comet does not take FAILS instead of falling back to Python.
TARGETS = PREFIX + "targets"
RUST_CARGO = PREFIX + "rust.cargo"
# Where UDF libraries are built and cached. Default ~/.cache/ai_udf_transpile/rust.
RUST_BUILD_DIR = PREFIX + "rust.buildDir"
# comet-udf-sdk source: a Comet checkout, the crate directory, or a TOML
# inline table. Empty: $COMET_HOME, else the tag/commit of the Comet jar.
RUST_COMET_SDK = PREFIX + "rust.cometSdk"
RUST_BUILD_TIMEOUT = PREFIX + "rust.buildTimeoutSeconds"
# Promise that rust.buildDir is the same path on every executor (shared
# filesystem). Without it Rust rewrites are served on local masters only.
RUST_SHARED_BUILD_DIR = PREFIX + "rust.sharedBuildDir"
# Each verification query is cancelled after this long: a candidate whose loop
# never ends (a Java or Rust rewrite) fails verification instead of hanging it.
VERIFY_QUERY_TIMEOUT = PREFIX + "verifyQueryTimeoutSeconds"
# Offer, verify, and serve CUDA row kernels (gpu_kernel) when the session runs
# Spark RAPIDS. Off: a gpu_kernel row is served as its java UDF.
GPU_KERNEL = PREFIX + "gpuKernel"
# Approvals and annotations are per project: the same UDF approved elsewhere
# is a signal, not an approval. See review.py.
PROJECT = PREFIX + "project"
# Comma-separated review files (python -m ai_udf_transpile.export) imported
# into the catalog at enable(): checked-in annotations, approvals, rewrites.
REVIEW_FILES = PREFIX + "reviewFiles"

DEFAULTS: dict[str, str] = {
    CATALOG: "sqlite",
    TABLE: "default.ai_udf_transpile_cache",
    INLINE_WORKER: "true",
    POLL_INTERVAL: "2",
    CLAIM_TIMEOUT: "600",
    CLI_TIMEOUT: "300",
    BINARY_COCO: "cortex",
    BINARY_PI: "pi",
    BINARY_CODEX: "codex",
    BINARY_CURSOR: "agent",
    BINARY_CLAUDE: "claude",
    # first available binary on PATH wins when backend=auto
    AUTO_BACKEND_PRIORITY: "coco,pi,claude,codex,cursor",
    ENSEMBLE_BACKENDS: "coco,claude",
    MAX_EXAMPLES: "20",
    AI_REPRESENTATION: "source",
    PARTY_ON_STRINGS: "false",
    MIN_STRING_EVIDENCE: "0",
    STRUCTURED_STRINGS: "true",
    TOLERANCE: "0",
    MAX_RETRIES: "3",
    FAIL_COOLDOWN: "86400",
    INPUT_CATEGORIES: "numeric,string,bool,binary",
    SAMPLING: "false",
    MAX_SAMPLES: "8",
    SAMPLING_ACCUMULATOR: "false",
    # Empty = local SQLite only. When set, verified success rows are appended
    # to this parquet/iceberg table once writebackThreshold staged rows
    # accumulate, and lookups fall through to it.
    WRITEBACK_TABLE: "",
    WRITEBACK_FORMAT: "parquet",
    WRITEBACK_THRESHOLD: "32",
    REQUIRE_APPROVAL: "none",
    TARGETS: "catalyst,java_udf",
    RUST_CARGO: "cargo",
    RUST_BUILD_DIR: "",
    RUST_COMET_SDK: "",
    # The first build against an SDK compiles arrow.
    RUST_BUILD_TIMEOUT: "900",
    RUST_SHARED_BUILD_DIR: "false",
    VERIFY_QUERY_TIMEOUT: "300",
    GPU_KERNEL: "false",
    PROJECT: "default",
    REVIEW_FILES: "",
}

# Side channel so tests and the worker thread can read values even if the JVM
# rejected an unregistered SQLConf key.
_RUNTIME: dict[str, str] = {}

_TRUE = {"1", "true", "yes", "on"}


def reset_runtime() -> None:
    _RUNTIME.clear()


def default_backend() -> str:
    env = os.environ.get("AI_UDF_TRANSPILE_BACKEND")
    if env:
        return env
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return "fake"
    return "auto"


def default_auto_backend_priority() -> str:
    env = os.environ.get("AI_UDF_TRANSPILE_BACKEND_PRIORITY")
    if env:
        return env
    return DEFAULTS[AUTO_BACKEND_PRIORITY]


def default_max_examples() -> str:
    env = os.environ.get("AI_UDF_TRANSPILE_MAX_EXAMPLES")
    if env:
        return env
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return "5"
    return DEFAULTS[MAX_EXAMPLES]


ANSI_ENABLED = "spark.sql.ansi.enabled"
ARROW_UDFS = "spark.sql.execution.pythonUDF.arrow.enabled"


class AnsiModeRequired(RuntimeError):
    """Raised when this plugin is asked to run on a session with ANSI mode off."""


def spark_flag(spark: Any, key: str) -> bool:
    """True only when one of Spark's own confs reads back as ``true``; unreadable is off."""
    try:
        return str(spark.conf.get(key)).strip().lower() == "true"
    except Exception:
        return False


def ansi_enabled(spark: Any) -> bool:
    """Every rewrite is written and verified against ANSI semantics (overflow, bad
    casts and divide-by-zero raise), so a session we cannot confirm is ANSI is one
    we do not run in.
    """
    return spark_flag(spark, ANSI_ENABLED)


def require_ansi(spark: Any, what: str = "ai_udf_transpile") -> None:
    """Raise :class:`AnsiModeRequired` unless ``spark`` has ANSI mode on."""
    if not ansi_enabled(spark):
        raise AnsiModeRequired(
            f"{what} requires ANSI mode: set {ANSI_ENABLED}=true on the session. "
            "Rewrites are generated and verified under ANSI semantics, where "
            "overflow, invalid casts and divide-by-zero raise; with ANSI off "
            "Spark returns NULL or wraps instead, so a verified rewrite would "
            "not match the Python UDF."
        )


def set_value(key: str, value: Any, spark: Any = None) -> None:
    text = str(value)
    _RUNTIME[key] = text
    if spark is None:
        return
    try:
        spark.conf.set(key, text)
    except Exception:
        logger.debug("spark.conf.set(%s) failed; using runtime overlay", key, exc_info=True)


def default_for(key: str) -> str:
    """The value a key has when nobody set it: DEFAULTS, or its environment-derived default."""
    dynamic = {
        BACKEND: default_backend,
        AUTO_BACKEND_PRIORITY: default_auto_backend_priority,
        MAX_EXAMPLES: default_max_examples,
    }.get(key)
    return dynamic() if dynamic else DEFAULTS.get(key, "")


def get_value(key: str, spark: Any = None) -> str:
    if key in _RUNTIME:
        return _RUNTIME[key]
    fallback = default_for(key)
    if spark is None:
        return fallback
    try:
        got = spark.conf.get(key, fallback)
        return fallback if got is None else str(got)
    except Exception:
        logger.debug("spark.conf.get(%s) failed", key, exc_info=True)
        return fallback


def get_bool(key: str, spark: Any = None) -> bool:
    return get_value(key, spark).strip().lower() in _TRUE


def get_float(key: str, spark: Any = None) -> float:
    try:
        return float(get_value(key, spark))
    except ValueError:
        logger.debug("conf %s is not a number; using its default", key)
        return float(default_for(key))


def get_int(key: str, spark: Any = None) -> int:
    try:
        return int(get_value(key, spark))
    except ValueError:
        logger.debug("conf %s is not an int; using its default", key)
        return int(default_for(key))


def get_csv(key: str, spark: Any = None) -> set[str]:
    """Comma-separated conf value as a lowercase set."""
    return {part.strip().lower() for part in get_value(key, spark).split(",") if part.strip()}
