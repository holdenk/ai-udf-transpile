# SPDX-License-Identifier: Apache-2.0
"""Shared CLI backend: write sandbox, exec argv, parse OUT.sql / OUT.rs / OUT.java (+ OUT.cu) / stdout."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from ai_udf_transpile import conf
from ai_udf_transpile.backends.base import BackendDecline, BackendError
from ai_udf_transpile.javac import extract_java_class
from ai_udf_transpile.targets import (
    KIND_CATALYST,
    KIND_GPU_KERNEL,
    KIND_JAVA_UDF,
    KIND_RUST,
    TranspileJob,
    TranspileResult,
)

logger = logging.getLogger(__name__)


def parse_sandbox(sandbox: Path, stdout: str = "", targets: Optional[list[str]] = None) -> TranspileResult:
    """The backend's answer. ``targets`` is what the job accepted (None: all).

    Rust is read only when the job accepted it: a stray OUT.rs (or Rust on
    stdout) from a job that was never shown the Rust rules must not shadow a
    Java answer, or become a refused row in a session that cannot run it.
    """
    rust_ok = targets is None or KIND_RUST in targets
    if sql := _answer(sandbox / "OUT.sql"):
        return TranspileResult(kind=KIND_CATALYST, sql=sql)
    # Same order the prompt gives: SQL, then Rust (only ever asked for when
    # the job accepts it), then Java.
    if rust_ok and (source := _answer(sandbox / "OUT.rs")):
        return TranspileResult(kind=KIND_RUST, rust_source=source)
    if source := _answer(sandbox / "OUT.java"):
        # OUT.cu rides on OUT.java only: the Java class is the CPU path a
        # kernel needs, and a Catalyst rewrite already runs on the GPU.
        kernel = _kernel_source(sandbox)
        return TranspileResult(
            kind=KIND_GPU_KERNEL if kernel else KIND_JAVA_UDF,
            java_source=source,
            class_name=extract_java_class(source),
            entry=kernel,
        )
    if not rust_ok and (sandbox / "OUT.rs").exists():
        raise BackendDecline("only OUT.rs, and this job does not accept Rust")
    text = (stdout or "").strip()
    if not text:
        # No files, no stdout: the CLI itself failed (crash, auth, rate limit).
        # An explicit DECLINE is the model deciding; silence is an error, and
        # errors get retried instead of cooling down like a decline.
        raise BackendError("empty CLI output (no OUT.sql, OUT.rs, OUT.java, or stdout)")
    if text.upper().startswith("DECLINE"):
        raise BackendDecline(text)
    first, _, rest = text.partition("\n")
    header_is_rust = _RUST_FILE_HEADER_RE.match(first.strip()) is not None
    if rust_ok and (header_is_rust or _RUST_DECL_RE.search(text)):
        source = rest.strip() if header_is_rust else text
        return TranspileResult(kind=KIND_RUST, rust_source=source)
    header_is_java = _JAVA_FILE_HEADER_RE.match(first.strip()) is not None
    if header_is_java or _JAVA_DECL_RE.search(text):
        source = rest.strip() if header_is_java else text
        return TranspileResult(
            kind=KIND_JAVA_UDF,
            java_source=source,
            class_name=extract_java_class(source),
        )
    sql = rest.strip() if first.strip().upper() == "SQL" else text
    return TranspileResult(kind=KIND_CATALYST, sql=sql)


def _answer(path: Path) -> str:
    """The text of one output file, "" when absent or blank.

    DECLINE is cheap and final (prompt.md): a DECLINE file never falls
    through to leftovers in the other files or stdout.
    """
    text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    if text.upper() == "DECLINE":
        raise BackendDecline(f"{path.name}: DECLINE")
    return text


def _kernel_source(sandbox: Path) -> Optional[str]:
    """OUT.cu, or None when it is absent, empty, or a DECLINE of the kernel alone."""
    path = sandbox / "OUT.cu"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text or text.upper() == "DECLINE":
        return None
    return text


# Bare filenames models print on line 1 before emitting the source.
_JAVA_FILE_HEADER_RE = re.compile(r"^[\w.\-/]+\.java$", re.IGNORECASE)
_RUST_FILE_HEADER_RE = re.compile(r"^[\w.\-/]+\.rs$", re.IGNORECASE)
# A real class declaration is followed by a body/extends/implements; bare
# `class ` in prose ("this class of input") is not Java.
_JAVA_DECL_RE = re.compile(r"\bclass\s+\w+\s*(?:\{|extends\b|implements\b)")
# The one function a Rust rewrite must define; nothing else on stdout is Rust.
# At the start of a line: `concat(_udf_param_0, 'pub fn udf(')` is SQL.
_RUST_DECL_RE = re.compile(r"^\s*pub\s+fn\s+udf\s*\(", re.MULTILINE)


ArgvBuilder = Callable[[str, Path, str], list[str]]


def _parse_claude_json(stdout: str) -> tuple[str, str]:
    """Extract (model, result_text) from claude's ``--output-format json`` stdout.

    Falls back to ("", original stdout) when the output is not a JSON object.
    An ``is_error`` result is the CLI's own message, not an answer: no text.
    """
    text = (stdout or "").strip()
    if not text.startswith("{"):
        return "", stdout
    try:
        data = json.loads(text)
    except Exception:
        return "", stdout
    if not isinstance(data, dict):
        return "", stdout
    model = ""
    usage = data.get("modelUsage")
    if isinstance(usage, dict) and usage:
        model = str(next(iter(usage.keys())))
    if not model and data.get("model"):
        model = str(data["model"])
    result_text = None if data.get("is_error") else data.get("result")
    return model, (result_text if isinstance(result_text, str) else "")


def _parse_coco_json(stdout: str) -> tuple[str, str]:
    """(model, result_text) from cortex's ``--format json`` NDJSON stdout.

    Non-JSON (ANSI) preamble lines are skipped; ("", stdout) when none parse.
    Under auto routing the CLI only ever reports "auto" -- pin an
    agent-allowed -m model for a real name.
    """
    model = ""
    result_text = ""
    seen_json = False
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        seen_json = True
        kind = data.get("type")
        if kind == "assistant":
            message = data.get("message")
            if isinstance(message, dict) and message.get("model"):
                model = str(message["model"])
        elif kind == "system" and not model and data.get("model"):
            model = str(data["model"])
        elif kind == "result" and isinstance(data.get("result"), str) and not data.get("is_error"):
            result_text = data["result"]
    if not seen_json:
        return "", stdout
    return model, result_text


@dataclass(frozen=True)
class CliSpec:
    name: str
    binary_conf_key: str
    argv: ArgvBuilder
    model_conf_key: str
    model_flag: str
    json_parser: Optional[Callable[[str], tuple[str, str]]] = None


def coco_argv(binary: str, sandbox: Path, prompt_text: str) -> list[str]:
    del prompt_text
    return [
        binary,
        "exec",
        "--file",
        str(sandbox / "PROMPT.md"),
        "--workdir",
        str(sandbox),
        "--bypass",
        "--format",
        "json",
    ]


def cursor_argv(binary: str, sandbox: Path, prompt_text: str) -> list[str]:
    del sandbox
    return [binary, "-p", prompt_text, "--trust", "--force", "--output-format", "text"]


def pi_argv(binary: str, sandbox: Path, prompt_text: str) -> list[str]:
    del sandbox
    return [
        binary,
        "--mode",
        "text",
        "--no-session",
        "--no-extensions",
        "--no-skills",
        "--no-context-files",
        "--no-prompt-templates",
        # Empty overrides stop a global SYSTEM.md / APPEND_SYSTEM.md leaking in.
        "--system-prompt",
        "",
        "--append-system-prompt",
        "",
        "--tools",
        "read,write",
        "-p",
        prompt_text,
    ]


def claude_argv(binary: str, sandbox: Path, prompt_text: str) -> list[str]:
    del sandbox
    return [
        binary,
        "-p",
        "--output-format",
        "json",
        "--permission-mode",
        "dontAsk",
        "--allowedTools",
        "Read,Write",
        "--max-turns",
        "8",
        prompt_text,
    ]


def codex_argv(binary: str, sandbox: Path, prompt_text: str) -> list[str]:
    del sandbox
    return [
        binary,
        "exec",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "--approve-for-me",
        prompt_text,
    ]


COCO_SPEC = CliSpec(
    name="coco",
    binary_conf_key=conf.BINARY_COCO,
    argv=coco_argv,
    model_conf_key=conf.MODEL_COCO,
    model_flag="-m",
    json_parser=_parse_coco_json,
)
PI_SPEC = CliSpec(
    name="pi",
    binary_conf_key=conf.BINARY_PI,
    argv=pi_argv,
    model_conf_key=conf.MODEL_PI,
    model_flag="--model",
)
CURSOR_SPEC = CliSpec(
    name="cursor",
    binary_conf_key=conf.BINARY_CURSOR,
    argv=cursor_argv,
    model_conf_key=conf.MODEL_CURSOR,
    model_flag="--model",
)
CLAUDE_SPEC = CliSpec(
    name="claude",
    binary_conf_key=conf.BINARY_CLAUDE,
    argv=claude_argv,
    model_conf_key=conf.MODEL_CLAUDE,
    model_flag="--model",
    json_parser=_parse_claude_json,
)
CODEX_SPEC = CliSpec(
    name="codex",
    binary_conf_key=conf.BINARY_CODEX,
    argv=codex_argv,
    model_conf_key=conf.MODEL_CODEX,
    model_flag="--model",
)

CLI_SPECS = {spec.name: spec for spec in (COCO_SPEC, PI_SPEC, CLAUDE_SPEC, CODEX_SPEC, CURSOR_SPEC)}


class CliBackend:
    def __init__(self, spec: CliSpec, spark: Any = None, *, runner: Any = None):
        self.spec = spec
        self.name = spec.name
        self.spark = spark
        self._runner = runner or subprocess.run

    def binary(self) -> str:
        return conf.get_value(self.spec.binary_conf_key, self.spark)

    def model(self) -> str:
        return conf.get_value(self.spec.model_conf_key, self.spark).strip()

    def reported_model(self) -> str:
        """Model to record in the catalog: the configured model or ``<name>-unknown``.

        We do our own dispatch, so a row should never have a NULL model just
        because the CLI did not print which model served the request.
        """
        return self.model() or f"{self.name}-unknown"

    def build_argv(self, sandbox: Path, prompt_text: str) -> list[str]:
        argv = self.spec.argv(self.binary(), sandbox, prompt_text)
        model = self.model()
        if model:
            # Right after the binary: safe regardless of where the prompt sits.
            argv = [argv[0], self.spec.model_flag, model] + argv[1:]
        return argv

    def run(self, job: TranspileJob, sandbox: Path) -> TranspileResult:
        prompt_path = sandbox / "PROMPT.md"
        prompt_text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""
        argv = self.build_argv(sandbox, prompt_text)
        timeout = conf.get_int(conf.CLI_TIMEOUT, self.spark)
        logger.debug("running CLI backend %s: %s", self.name, argv)
        try:
            completed = self._runner(
                argv,
                cwd=str(sandbox),
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendError(f"{self.name} timed out after {timeout}s") from exc
        except OSError as exc:
            # Not found, not executable, or a prompt past the argv size limit.
            raise BackendError(f"{self.name} could not run {argv[0]}: {exc}") from exc
        output = answer = completed.stdout or ""
        stderr = completed.stderr or ""
        model = self.model()
        if self.spec.json_parser:
            detected, answer = self.spec.json_parser(output)
            model = model or detected
        if completed.returncode:
            # What a failed CLI prints is its error, not a rewrite. Files still
            # count: some CLIs exit non-zero after writing them.
            answer = ""
        try:
            targets = list(job.targets) if job is not None else None
            result = parse_sandbox(sandbox, answer, targets=targets)
        except BackendDecline as exc:
            if model:
                exc.model = model  # the worker records it on the declined row
            raise
        except Exception as exc:
            raise BackendError(
                f"{self.name} produced no rewrite (exit {completed.returncode}): {exc}; "
                f"stdout={output[:300]} stderr={stderr[:300]}"
            ) from exc
        if not result.model:
            result.model = model or f"{self.name}-unknown"
        return result
