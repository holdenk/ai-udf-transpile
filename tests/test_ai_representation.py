# SPDX-License-Identifier: Apache-2.0
"""aiUdfTranspile.aiRepresentation: what the AI backends see. No JVM needed."""

from __future__ import annotations

import pytest
from review_helpers import job_for

from ai_udf_transpile import conf
from ai_udf_transpile.backends.base import BackendDecline
from ai_udf_transpile.backends.fake import FakeBackend, plus_one
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.sandbox import disassembly_text, make_sandbox, representation, write_sandbox


def test_invalid_mode_falls_back_to_source():
    assert representation("nonsense") == "source"
    assert representation(None) == "source"
    assert representation("bytecode") == "bytecode"
    assert representation("source+bytecode") == "source+bytecode"


def test_source_mode_is_the_default():
    assert representation() == "source"


def test_disassembly_text_is_real_dis_output():
    text = disassembly_text(canonical_source_from_func(plus_one))
    assert "LOAD_FAST" in text and "BINARY_OP" in text and "(x)" in text


def test_bytecode_mode_hides_source():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        root = write_sandbox(Path(tmp), job_for(plus_one), inputs="bytecode")
        assert not (root / "udf.py").exists()
        dis_text = (root / "disassembly.txt").read_text(encoding="utf-8")
        assert "LOAD_FAST" in dis_text
        prompt = (root / "PROMPT.md").read_text(encoding="utf-8")
        assert "return x + 1" not in prompt
        assert "not source" in prompt


def test_source_plus_bytecode_shows_both():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        root = write_sandbox(Path(tmp), job_for(plus_one), inputs="source+bytecode")
        assert (root / "udf.py").exists()
        assert "LOAD_FAST" in (root / "disassembly.txt").read_text(encoding="utf-8")
        prompt = (root / "PROMPT.md").read_text(encoding="utf-8")
        assert "return x + 1" in prompt
        assert "LOAD_FAST" in prompt


def test_conf_drives_the_default():
    conf.set_value(conf.AI_REPRESENTATION, "bytecode")
    job = job_for(plus_one)
    with make_sandbox(job) as sandbox:
        assert not (sandbox / "udf.py").exists()
        assert (sandbox / "disassembly.txt").exists()


def test_fake_backend_declines_without_source():
    conf.set_value(conf.AI_REPRESENTATION, "bytecode")
    job = job_for(plus_one)
    with make_sandbox(job) as sandbox:
        with pytest.raises(BackendDecline, match="aiRepresentation"):
            FakeBackend().run(job, sandbox)


def test_fake_backend_still_works_in_source_mode():
    job = job_for(plus_one)
    with make_sandbox(job) as sandbox:
        result = FakeBackend().run(job, sandbox)
        assert result.sql.strip() == "_udf_param_0 + 1"


def test_disassembly_skips_the_annotate_function(monkeypatch):
    """Python 3.14 compiles an annotated def's __annotate__ before the def."""
    import types

    from ai_udf_transpile import sandbox

    def body(name):
        return compile("x + 1", "<udf>", "eval").replace(co_name=name)

    module = types.SimpleNamespace(co_consts=(body("__annotate__").replace(co_consts=(99,)), body("f")))
    monkeypatch.setattr(sandbox, "compile", lambda *a: module, raising=False)
    assert "99" not in disassembly_text("ignored") and "LOAD_NAME" in disassembly_text("ignored")
