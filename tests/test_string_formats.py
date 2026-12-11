# SPDX-License-Identifier: Apache-2.0
"""String format annotations: catalog storage, validation, the CLI, and the worker hand-off (no JVM)."""

from __future__ import annotations

import io

import pytest

from ai_udf_transpile import annotate, conf
from ai_udf_transpile.backends.fake import FakeBackend, greet
from ai_udf_transpile.catalog.delta import DeltaCatalog
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.catalog.writeback import WritebackCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.worker import process_row


@pytest.fixture(autouse=True)
def _reset_conf():
    conf.reset_runtime()
    yield
    conf.reset_runtime()


def _pending(cat, key, input_types=("string", "bigint")):
    cat.insert_pending(
        udf_key=key,
        source_text=canonical_source_from_func(greet),
        param_names=[f"p{i}" for i in range(len(input_types))],
        input_types=list(input_types),
        input_categories=["string" if t == "string" else "numeric" for t in input_types],
        return_type="string",
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )


@pytest.fixture
def catalog(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _pending(cat, "0abc")
    _pending(cat, "0abd")
    _pending(cat, "1xyz")
    yield cat
    cat.close()


# An annotation round-trips, is replaced by a later one, and clears.
def test_set_read_replace_clear(catalog):
    assert catalog.string_formats_for("0abc") == {}
    catalog.set_string_format("0abc", 0, "json")
    assert catalog.string_formats_for("0abc") == {0: "json"}
    catalog.set_string_format("0abc", 0, "query")
    assert catalog.string_formats_for("0abc") == {0: "query"}
    assert catalog.string_formats_for("1xyz") == {}
    assert catalog.clear_string_format("0abc", 0) is True
    assert catalog.clear_string_format("0abc", 0) is False
    assert catalog.string_formats_for("0abc") == {}


# Annotations persist across catalog instances on the same file.
def test_annotation_persists(tmp_path):
    path = tmp_path / "c.sqlite"
    first = SqliteCatalog(path)
    _pending(first, "k")
    first.set_string_format("k", 0, "json")
    first.close()
    second = SqliteCatalog(path)
    assert second.string_formats_for("k") == {0: "json"}
    second.close()


# A format name the generator does not support is refused.
def test_unknown_format_is_refused(catalog):
    with pytest.raises(ValueError, match="unknown string format"):
        catalog.set_string_format("0abc", 0, "yaml")


# Only string parameters of an existing row can be annotated.
def test_index_and_key_are_validated(catalog):
    with pytest.raises(ValueError, match="not a string parameter"):
        catalog.set_string_format("0abc", 1, "json")
    with pytest.raises(ValueError, match="not a string parameter"):
        catalog.set_string_format("0abc", 5, "json")
    with pytest.raises(ValueError, match="not a string parameter"):
        catalog.set_string_format("0abc", -1, "json")
    with pytest.raises(KeyError):
        catalog.set_string_format("missing", 0, "json")
    assert catalog.string_formats_for("0abc") == {}


# The write-back catalog stores annotations in its local staging catalog.
def test_writeback_delegates_to_staging(tmp_path):
    staging = SqliteCatalog(tmp_path / "s.sqlite")
    _pending(staging, "k")
    wrapper = WritebackCatalog.__new__(WritebackCatalog)
    wrapper._staging = staging
    wrapper.set_string_format("k", 0, "query")
    assert wrapper.string_formats_for("k") == {0: "query"}
    assert wrapper.clear_string_format("k", 0) is True
    staging.close()


# The Delta catalog cannot store annotations: it says so and reports none.
def test_delta_is_not_supported():
    delta = DeltaCatalog.__new__(DeltaCatalog)
    assert delta.string_formats_for("k") == {}
    with pytest.raises(NotImplementedError, match="not supported by the Delta catalog"):
        delta.set_string_format("k", 0, "json")
    with pytest.raises(NotImplementedError, match="not supported by the Delta catalog"):
        delta.clear_string_format("k", 0)


# The worker hands the catalog's annotations to verification, with no samples recorded.
def test_worker_passes_annotations_to_verification(catalog):
    _pending(catalog, "w", ("string",))
    catalog.set_string_format("w", 0, "json")
    seen = {}

    def verify(**kwargs):
        seen.update(kwargs)
        return True, None

    assert catalog.claim("w", "fake")
    process_row(catalog, catalog.get("w"), FakeBackend(), spark=None, verify_fn=verify)
    assert seen["string_formats"] == {0: "json"}
    assert seen["samples"] == []


def _run(path, *argv):
    out = io.StringIO()
    status = annotate.main(["--sqlite-path", str(path), *argv], out=out)
    return status, out.getvalue()


# The CLI sets, lists and clears an annotation by key prefix.
def test_cli_set_list_clear(catalog):
    path = catalog.path
    assert _run(path, "set", "0abc", "0", "json")[0] == 0
    assert catalog.string_formats_for("0abc") == {0: "json"}
    status, text = _run(path, "list")
    assert status == 0
    assert "0abc" in text and "[0] p0: json" in text
    assert "1xyz" in text and "[0] p0: -" in text
    assert _run(path, "clear", "0abc", "0")[0] == 0
    assert catalog.string_formats_for("0abc") == {}


# The CLI reports a missing, ambiguous or invalid target and exits 1.
def test_cli_errors(catalog):
    path = catalog.path
    status, text = _run(path, "set", "zzz", "0", "json")
    assert status == 1 and "no catalog row matches 'zzz'" in text
    status, text = _run(path, "set", "0ab", "0", "json")
    assert status == 1 and "ambiguous" in text
    status, text = _run(path, "set", "0abc", "1", "json")
    assert status == 1 and "not a string parameter" in text
    status, text = _run(path, "clear", "0abc", "0")
    assert status == 1 and "had no annotation" in text
    with pytest.raises(SystemExit):
        _run(path, "set", "0abc", "0", "yaml")
