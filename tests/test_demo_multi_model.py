# SPDX-License-Identifier: Apache-2.0
"""demo_multi_model.py: Java answers are neither compared as text nor benchmarked as SQL."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pyspark")

from ai_udf_transpile.targets import TranspileResult  # noqa: E402

pytestmark = pytest.mark.spark

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_multi_model.py"


def test_java_answers_are_not_sql_candidates(spark, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("demo_multi_model", DEMO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    answers = {
        "sql": TranspileResult(kind="catalyst", sql="_udf_param_0 + 1"),
        "java": TranspileResult(kind="java_udf", java_source="class X {}"),
    }
    monkeypatch.setattr(module, "UDFS", module.UDFS[:1])
    monkeypatch.setattr(module, "_available_backends", lambda: list(answers))
    monkeypatch.setattr(
        module, "get_backend", lambda name, _spark: SimpleNamespace(name=name, run=lambda *a: answers[name])
    )
    monkeypatch.setattr(type(spark), "stop", lambda self: None)
    monkeypatch.setattr(sys, "argv", ["demo_multi_model.py", "--all", "--rows", "10"])
    monkeypatch.delenv("AI_UDF_TRANSPILE_SQLITE", raising=False)
    assert module.main() == 0
    out = capsys.readouterr().out
    assert "AGREE" not in out and "not compared" in out
    bench = out.split("=== BENCHMARK")[1]
    assert "sql-unknown" in bench and "java" not in bench
