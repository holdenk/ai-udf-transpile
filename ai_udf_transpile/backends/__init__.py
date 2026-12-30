# SPDX-License-Identifier: Apache-2.0
"""Backend protocol and factory."""

from __future__ import annotations

import os
import shutil
from typing import Any, Optional

from ai_udf_transpile import conf
from ai_udf_transpile.backends.base import Backend, BackendDecline, BackendError
from ai_udf_transpile.backends.cli import CLI_SPECS, CliBackend

__all__ = ["Backend", "BackendDecline", "BackendError", "ai_backend", "get_backend", "pick_auto"]

# The ones that ask a model. fake is a test fixture, bytecode is deterministic.
AI_BACKENDS = (*CLI_SPECS, "ensemble")


def pick_auto(spark: Any = None) -> str:
    names = [name.strip().lower() for name in conf.get_value(conf.AUTO_BACKEND_PRIORITY, spark).split(",")]
    order = list(dict.fromkeys(name for name in names if name))
    candidates = [
        (name, conf.get_value(CLI_SPECS[name].binary_conf_key, spark)) for name in order if name in CLI_SPECS
    ]
    for name, binary in candidates:
        if shutil.which(binary):
            return name
    unknown = [name for name in order if name not in CLI_SPECS]
    tried = ", ".join(f"{name} ({binary})" for name, binary in candidates) or "<empty>"
    msg = [f"auto backend: none of these are on PATH: {tried}"]
    if unknown:
        msg.append(f"unknown names in {conf.AUTO_BACKEND_PRIORITY}: {', '.join(unknown)}")
    raise BackendError("; ".join(msg))


def ai_backend(spark: Any = None) -> str:
    """$AI_UDF_TRANSPILE_BACKEND, else auto -- refusing anything that is not a real AI."""
    name = (os.environ.get("AI_UDF_TRANSPILE_BACKEND") or "auto").strip().lower()
    if name == "auto":
        name = pick_auto(spark)
    if name not in AI_BACKENDS:
        raise BackendError(f"{name!r} is not an AI backend; use one of {', '.join(AI_BACKENDS)}")
    return name


def get_backend(name: Optional[str] = None, spark: Any = None) -> Backend:
    chosen = (name or conf.get_value(conf.BACKEND, spark)).strip().lower()
    if chosen == "auto":
        chosen = pick_auto(spark)
    if chosen == "fake":
        from ai_udf_transpile.backends.fake import FakeBackend

        return FakeBackend()
    if chosen == "bytecode":
        from ai_udf_transpile.backends.bytecode import BytecodeBackend

        return BytecodeBackend()
    if chosen in CLI_SPECS:
        return CliBackend(CLI_SPECS[chosen], spark)
    if chosen == "ensemble":
        from ai_udf_transpile.backends.ensemble import EnsembleBackend

        return EnsembleBackend(spark=spark)
    raise BackendError(
        f"unknown backend {chosen!r}; expected one of auto, fake, bytecode, {', '.join(AI_BACKENDS)}"
    )
