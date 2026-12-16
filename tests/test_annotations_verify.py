# SPDX-License-Identifier: Apache-2.0
"""Reviewer annotations drive verification: strategies, examples, the prompt, and the gate."""

from __future__ import annotations

import datetime as dt
import json

import pytest

pytest.importorskip("hypothesis")

from hypothesis import find, given, settings

from ai_udf_transpile.sandbox import write_sandbox
from ai_udf_transpile.targets import KIND_CATALYST, TranspileJob, TranspileResult
from ai_udf_transpile.verify import annotation_examples, annotation_strategy, hypothesis_check

FAST = settings(max_examples=40, deadline=None, database=None)

JSON = {
    "format": "json",
    "nullable": False,
    "fields": {
        "name": {"type": "string", "presence": "always"},
        "age": {"type": "int", "presence": "sometimes"},
        "tags": {"type": "array", "items": {"type": "string"}, "presence": "sometimes"},
        "meta": {
            "type": "object",
            "presence": "sometimes",
            "fields": {"ok": {"type": "bool", "presence": "always"}},
        },
    },
}
DATE = {"format": "date", "nullable": False, "pattern": "%Y-%m-%d"}
STAMP = {"format": "date", "nullable": False, "pattern": "%d/%m/%Y %H:%M:%S"}
ENUM = {"format": "enum", "nullable": False, "values": ["A", "B", "C"]}
INT = {"format": "number", "nullable": False, "kind": "int"}
FLOAT = {"format": "number", "nullable": False, "kind": "float"}
ALL = [JSON, DATE, STAMP, ENUM, INT, FLOAT]


@given(annotation_strategy(JSON))
@FAST
def test_json_always_fields_present_and_typed(value):
    doc = json.loads(value)
    assert isinstance(doc["name"], str)
    assert isinstance(doc.get("age", 0), int)
    assert all(isinstance(t, str) and len(doc["tags"]) <= 4 for t in doc.get("tags", []))
    assert isinstance(doc.get("meta", {"ok": True})["ok"], bool)
    assert set(doc) <= set(JSON["fields"])


@pytest.mark.parametrize("name", ["age", "tags", "meta"])
def test_json_sometimes_fields_come_and_go(name):
    strategy = annotation_strategy(JSON)
    assert name in json.loads(find(strategy, lambda v: name in json.loads(v)))
    assert name not in json.loads(find(strategy, lambda v: name not in json.loads(v)))


@pytest.mark.parametrize("ann", ALL)
def test_nullable_false_never_none_and_true_sometimes_none(ann):
    @given(annotation_strategy(ann))
    @FAST
    def never_none(value):
        assert isinstance(value, str)

    never_none()
    assert find(annotation_strategy({**ann, "nullable": True}), lambda v: v is None) is None


@given(annotation_strategy(DATE), annotation_strategy(STAMP))
@FAST
def test_dates_parse_with_their_pattern(day, stamp):
    parsed = dt.datetime.strptime(day, DATE["pattern"])
    assert 1900 <= parsed.year <= 2100
    dt.datetime.strptime(stamp, STAMP["pattern"])


@given(annotation_strategy(ENUM))
@FAST
def test_enum_stays_within_values(value):
    assert value in ENUM["values"]


@given(annotation_strategy(INT), annotation_strategy(FLOAT))
@FAST
def test_numbers_parse(i, f):
    assert abs(int(i)) <= 10**12
    assert float(f) == float(f)


def test_json_edge_examples_minimal_then_full():
    minimal, full = (json.loads(v) for v in annotation_examples(JSON))
    assert minimal == {"name": "x"}
    assert full == {"name": "x", "age": 0, "tags": ["x"], "meta": {"ok": False}}


def test_json_edge_examples_collapse_without_optional_fields():
    ann = {**JSON, "fields": {"name": JSON["fields"]["name"]}}
    assert annotation_examples(ann) == ['{"name": "x"}']


def test_edge_examples_by_format():
    assert annotation_examples(DATE) == ["1970-01-01", "2000-02-29", "2038-01-19"]
    assert annotation_examples(STAMP)[0] == "01/01/1970 00:00:00"
    assert annotation_examples(ENUM) == ["A", "B", "C"]
    assert annotation_examples(INT) == ["0", "-1", str(10**12)]
    assert all(float(v) == float(v) for v in annotation_examples(FLOAT))


def test_nullable_examples_end_with_none():
    assert annotation_examples({**ENUM, "nullable": True}) == ["A", "B", "C", None]


# -- the gate ---------------------------------------------------------------


@pytest.fixture
def seen():
    return []


def _recording(seen, result, spark, rows=None, **kwargs):
    """Check a UDF that records every argument tuple python is called with."""
    arity = kwargs.pop("arity", 1)
    params = ", ".join(f"a{i}: str" for i in range(arity))
    args = ", ".join(f"a{i}" for i in range(arity))
    source = f"def rec({params}) -> str:\n    SEEN.append(({args},))\n    return a0\n"
    return hypothesis_check(
        source_text=source,
        captures={"SEEN": seen},
        result=TranspileResult(kind=KIND_CATALYST, sql=result),
        input_types=["string"] * arity,
        return_type="string",
        spark=spark,
        max_examples=kwargs.pop("max_examples", 5),
        **kwargs,
    )


@pytest.mark.spark
def test_annotated_string_param_draws_from_the_annotation_without_party(spark, seen):
    ok, err = _recording(
        seen, "_udf_param_0", spark, annotations={"params": {"a0": ENUM}}, param_names=["a0"]
    )
    assert ok, err
    assert seen and set(seen) == {(v,) for v in ENUM["values"]}


@pytest.mark.spark
@pytest.mark.parametrize("sampled", [True, False])
def test_a_reviewer_annotation_wins_over_a_set_or_learned_string_format(spark, seen, sampled):
    samples = [['{"a": 1}'], ['{"a": 2}']] if sampled else None
    ok, err = _recording(
        seen,
        "_udf_param_0",
        spark,
        samples=samples,
        string_formats={0: "json"},
        annotations={"params": {"a0": ENUM}},
        param_names=["a0"],
    )
    assert ok, err
    drawn = {args for args in seen if args not in {tuple(row) for row in samples or []}}
    assert drawn <= {(v,) for v in ENUM["values"]} | {(None,)}


@pytest.mark.spark
def test_without_param_names_only_examples_apply(spark, seen):
    ann = {"params": {"a0": ENUM}, "examples": [["pinned"]]}
    ok, err = _recording(seen, "_udf_param_0", spark, annotations=ann)
    assert ok, err
    assert seen[0] == ("pinned",)
    # The enum is not applied: it is non-nullable, so it would never draw NULL.
    assert (None,) in seen[1:]


@pytest.mark.spark
def test_example_rows_run_before_samples_and_builtins(spark, seen):
    ann = {"params": {"a0": ENUM}, "examples": [["pinned", "p2"], ["pinned", "p3"]]}
    ok, err = _recording(
        seen,
        "_udf_param_0",
        spark,
        arity=2,
        samples=[["sampled", "s2"]],
        annotations=ann,
        param_names=["a0", "a1"],
    )
    assert ok, err
    assert seen[:2] == [("pinned", "p2"), ("pinned", "p3")]
    assert ("sampled", "s2") in seen[2:] and ("A", None) in seen[2:]


@pytest.mark.spark
def test_example_rows_are_never_cut_by_the_cap(spark, seen):
    rows = [[f"row-{i}"] for i in range(200)]
    ok, err = _recording(seen, "_udf_param_0", spark, annotations={"examples": rows}, max_examples=1)
    assert ok, err
    assert seen[:200] == [tuple(r) for r in rows]


@pytest.mark.spark
def test_unannotated_strings_get_the_default_draws(spark, seen):
    # No annotation: NULL and plain random text, as for any string param.
    ok, err = _recording(seen, "_udf_param_0", spark, max_examples=20)
    assert ok, err
    assert (None,) in seen and any(isinstance(s[0], str) for s in seen)


AGE = "def age(s: str) -> int:\n    import json\n    return json.loads(s)['age'] if s else None\n"
PAYLOAD = {
    "params": {
        "s": {
            "format": "json",
            "nullable": True,
            "fields": {"age": {"type": "int", "presence": "always"}},
        }
    }
}


def _age(sql, spark, annotations=None):
    return hypothesis_check(
        source_text=AGE,
        captures={},
        result=TranspileResult(kind=KIND_CATALYST, sql=sql),
        input_types=["string"],
        return_type="bigint",
        spark=spark,
        max_examples=20,
        annotations=annotations,
        param_names=["s"],
    )


WRONG_AGE = "CAST(get_json_object(_udf_param_0, '$.agee') AS BIGINT)"
RIGHT_AGE = "CAST(get_json_object(_udf_param_0, '$.age') AS BIGINT)"


@pytest.mark.spark
def test_wrong_rewrite_passes_vacuously_without_annotations(spark):
    ok, err = _age(WRONG_AGE, spark)
    assert ok, err


@pytest.mark.spark
def test_annotations_expose_the_wrong_rewrite(spark):
    ok, err = _age(WRONG_AGE, spark, PAYLOAD)
    assert not ok
    assert "mismatch" in (err or "")


@pytest.mark.spark
def test_correct_rewrite_passes_with_annotations(spark):
    ok, err = _age(RIGHT_AGE, spark, PAYLOAD)
    assert ok, err


# -- the prompt -------------------------------------------------------------


def _job(annotations):
    return TranspileJob(
        udf_key="k",
        source_text=AGE,
        param_names=["s"],
        input_types=["string"],
        input_categories=["string"],
        return_type="bigint",
        annotations=annotations,
    )


def test_prompt_and_types_carry_annotations_only_when_set(tmp_path):
    bare = write_sandbox(tmp_path / "bare", _job({}))
    assert "annotations" not in (bare / "PROMPT.md").read_text()
    assert "annotations" not in json.loads((bare / "types.json").read_text())

    annotated = write_sandbox(tmp_path / "ann", _job(PAYLOAD))
    assert json.loads((annotated / "types.json").read_text())["annotations"] == PAYLOAD
    prompt = (annotated / "PROMPT.md").read_text()
    assert "tested against values of that shape" in prompt
    assert '"agee"' not in prompt and '"age"' in prompt


@pytest.mark.spark
def test_a_non_nullable_annotation_never_sees_none_in_any_param_position(spark, seen):
    ok, err = _recording(
        seen,
        "_udf_param_0",
        spark,
        arity=2,
        annotations={"params": {"a0": ENUM, "a1": ENUM}},
        param_names=["a0", "a1"],
    )
    assert ok, err
    assert seen and all(None not in row for row in seen), [r for r in seen if None in r]
