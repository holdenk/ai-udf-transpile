# SPDX-License-Identifier: Apache-2.0
"""Structured-string detection, shape inference and generation (no JVM)."""

from __future__ import annotations

import json
import re

from hypothesis import HealthCheck, given, settings

from ai_udf_transpile.structured import detect_format, infer_shape, strategy_for_format

JSON_SAMPLES = ['{"plan": "pro", "seats": 3}', '{"plan": "free", "meta": {"a": 1}}']
QUERY_SAMPLES = ["utm_source=google&utm_medium=cpc", "utm_medium=email&utm_source=news"]
QUERY_SHAPE = re.compile(r"[^=&\s]+=[^&]*(?:&[^=&\s]+=[^&]*)*")
NO_HEALTH_CHECKS = settings(max_examples=200, deadline=None, suppress_health_check=list(HealthCheck))


def _draws(strategy, count=300):
    """Collect ``count`` draws from ``strategy``; Hypothesis seeds them derandomized."""
    drawn = []

    @settings(
        max_examples=count,
        deadline=None,
        derandomize=True,
        database=None,
        suppress_health_check=list(HealthCheck),
    )
    @given(strategy)
    def collect(value):
        drawn.append(value)

    collect()
    return drawn


# JSON objects are detected, and None values are ignored.
def test_detect_json():
    assert detect_format([*JSON_SAMPLES, None]) == "json"


# key=value&key=value strings are detected as a query string.
def test_detect_query():
    assert detect_format([*QUERY_SAMPLES, "a=1", None]) == "query"


# A column that mixes shapes, holds non-objects, or holds plain text is not structured.
def test_detect_mixed_and_plain_text_is_none():
    assert detect_format([JSON_SAMPLES[0], QUERY_SAMPLES[0]]) is None
    assert detect_format(["[1, 2]", "3"]) is None
    assert detect_format(["hello world"]) is None
    assert detect_format(["a=1", 5]) is None


# With no non-None value there is nothing to detect.
def test_detect_empty_is_none():
    assert detect_format([]) is None
    assert detect_format([None, None]) is None


# JSON shape holds the keys, the value types per key, and the keys of nested objects.
def test_infer_shape_json():
    shape = infer_shape([*JSON_SAMPLES, None], "json")
    assert shape.keys == ["plan", "seats", "meta"]
    assert shape.types["plan"] == {"str"}
    assert shape.types["seats"] == {"int"}
    assert shape.types["meta"] == {"dict"}
    assert shape.children["meta"].keys == ["a"]


# Nested keys are described to depth 2 only.
def test_infer_shape_json_depth_is_bounded():
    shape = infer_shape(['{"a": {"b": {"c": 1}}}'], "json")
    assert shape.children["a"].keys == ["b"]
    assert shape.children["a"].children == {}


# Query shape holds the keys seen across rows.
def test_infer_shape_query():
    assert infer_shape(QUERY_SAMPLES, "query").keys == ["utm_source", "utm_medium"]


# Every JSON draw parses to an object.
@NO_HEALTH_CHECKS
@given(strategy_for_format("json", infer_shape(JSON_SAMPLES, "json")))
def test_json_draws_are_objects(text):
    assert isinstance(json.loads(text), dict)


# Every query draw matches the key=value(&key=value)* shape.
@NO_HEALTH_CHECKS
@given(strategy_for_format("query", infer_shape(QUERY_SAMPLES, "query")))
def test_query_draws_match_the_shape(text):
    assert QUERY_SHAPE.fullmatch(text) is not None


# With no samples (an explicit format) JSON draws are still objects.
@NO_HEALTH_CHECKS
@given(strategy_for_format("json", infer_shape([], "json")))
def test_json_draws_without_samples_are_objects(text):
    assert isinstance(json.loads(text), dict)


# JSON draws leave the sampled shape: missing key, null, list, nested object, extra key.
def test_json_draws_leave_the_sample_shape():
    parsed = [
        json.loads(text) for text in _draws(strategy_for_format("json", infer_shape(JSON_SAMPLES, "json")))
    ]
    known = {"plan", "seats", "meta"}
    values = [value for obj in parsed for value in obj.values()]
    assert any(len(known - set(obj)) > 0 for obj in parsed)
    assert any(value is None for value in values)
    assert any(isinstance(value, list) for value in values)
    assert any(isinstance(obj.get("plan"), dict) for obj in parsed)
    assert any(len(set(obj) - known) > 0 for obj in parsed)


def _conforms(obj):
    """Every sampled key present, each value of a type the samples show, nested ``meta`` too."""
    return (
        isinstance(obj["plan"], str)
        and isinstance(obj["seats"], int)
        and not isinstance(obj["seats"], bool)
        and isinstance(obj["meta"], dict)
        and set(obj["meta"]) == {"a"}
        and isinstance(obj["meta"]["a"], int)
        and not isinstance(obj["meta"]["a"], bool)
    )


# Many JSON draws keep every top-level sampled key, so a parser that indexes them
# does not just raise; some of those also keep every observed type, nested keys too.
def test_json_draws_keep_the_sample_keys():
    parsed = [
        json.loads(text) for text in _draws(strategy_for_format("json", infer_shape(JSON_SAMPLES, "json")))
    ]
    keyed = [obj for obj in parsed if set(obj) == {"plan", "seats", "meta"}]
    assert len(keyed) >= len(parsed) // 3
    assert any(_conforms(obj) for obj in keyed)
    assert any(not isinstance(obj["plan"], str) for obj in keyed)


# A structured string parameter still draws plain random text and NULL beside its documents.
def test_structured_parameter_mixes_in_plain_text():
    from ai_udf_transpile.verify import _structured_string_strategy

    samples = [(text,) for text in JSON_SAMPLES]
    drawn = _draws(_structured_string_strategy("json", samples, 0, 1))
    assert any(value is None for value in drawn)
    assert any(isinstance(value, str) and _is_object(value) for value in drawn)
    assert any(isinstance(value, str) and len(value) > 0 and not _is_object(value) for value in drawn)


def _is_object(text):
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


# Query draws leave the sampled shape: missing key, prefixed key, repeated key, empty value.
def test_query_draws_leave_the_sample_shape():
    drawn = _draws(strategy_for_format("query", infer_shape(QUERY_SAMPLES, "query")))
    pairs = [[pair.split("=", 1) for pair in text.split("&")] for text in drawn]
    assert any("utm_source" not in {k for k, _ in row} for row in pairs)
    assert any(k == "xutm_source" for row in pairs for k, _ in row)
    assert any(len({k for k, _ in row}) < len(row) for row in pairs)
    assert any(v == "" for row in pairs for _, v in row)
