# SPDX-License-Identifier: Apache-2.0
"""Structured-string detection and mutation (no JVM)."""

from __future__ import annotations

import json

from ai_udf_transpile.structured import detect_format, mutate_json, mutate_query
from ai_udf_transpile.verify import _structured_mutants

JSON_TEXT = '{"plan": "pro", "seats": 3}'
QUERY_TEXT = "utm_source=google&utm_medium=cpc"


# JSON objects are detected, and None values are ignored.
def test_detect_json():
    assert detect_format([JSON_TEXT, None, '{"plan": "free"}']) == "json"


# key=value&key=value strings are detected as a query string.
def test_detect_query():
    assert detect_format([QUERY_TEXT, "a=1", None]) == "query"


# A column that mixes shapes, holds non-objects, or holds plain text is not structured.
def test_detect_mixed_and_plain_text_is_none():
    assert detect_format([JSON_TEXT, QUERY_TEXT]) is None
    assert detect_format(["[1, 2]", "3"]) is None
    assert detect_format(["hello world"]) is None
    assert detect_format(["a=1", 5]) is None


# With no non-None value there is nothing to detect.
def test_detect_empty_is_none():
    assert detect_format([]) is None
    assert detect_format([None, None]) is None


# JSON mutants include a dropped key, a nested value, other types, and a duplicate key.
def test_json_mutants_cover_the_failure_shapes():
    mutants = mutate_json(JSON_TEXT)
    parsed = [json.loads(m) for m in mutants]
    assert {"seats": 3} in parsed
    assert {"plan": {"tier": "pro"}, "seats": 3} in parsed
    assert {"plan": None, "seats": 3} in parsed
    assert {"plan": True, "seats": 3} in parsed
    assert {"plan": "", "seats": 3} in parsed
    assert {"plan": ["pro"], "seats": 3} in parsed
    assert any("zz_unknown" in p for p in parsed)
    assert '{"plan": "pro", "seats": 3, "plan": "dup"}' in mutants
    assert JSON_TEXT not in mutants
    assert len(mutants) == len(set(mutants))


# Query mutants include a dropped pair, a prefixed key, an empty value, a repeated key and a reversal.
def test_query_mutants_cover_the_failure_shapes():
    mutants = mutate_query(QUERY_TEXT)
    assert "utm_medium=cpc" in mutants
    assert "xutm_source=google&utm_medium=cpc" in mutants
    assert "utm_source=&utm_medium=cpc" in mutants
    assert "utm_source=google&utm_medium=cpc&utm_source=dup" in mutants
    assert "utm_medium=cpc&utm_source=google" in mutants
    assert QUERY_TEXT not in mutants
    assert len(mutants) == len(set(mutants))


# Mutation uses no randomness: two calls return the same list.
def test_mutation_is_deterministic():
    assert mutate_json(JSON_TEXT) == mutate_json(JSON_TEXT)
    assert mutate_query(QUERY_TEXT) == mutate_query(QUERY_TEXT)


# Text that is not in the expected shape yields no mutants.
def test_mutate_unparseable_text_is_empty():
    assert mutate_json("not json") == []
    assert mutate_json("[1]") == []
    assert mutate_query("no pairs here") == []


# Row mutants change only the structured parameter and are capped.
def test_row_mutants_keep_other_params_and_respect_cap():
    rows = [(QUERY_TEXT, 7), ("a=1&b=2&c=3", 8), ("k=v", 9), ("m=n&o=p", 10)]
    mutants = _structured_mutants(rows, 0)
    assert 0 < len(mutants) <= 40
    assert {row[1] for row in mutants} <= {7, 8, 9}
    assert all(row[0] not in {r[0] for r in rows} for row in mutants)
    assert _structured_mutants([("plain text", 1)], 0) == []


# Row mutation of JSON leaves out duplicate keys, which no get_json_object rewrite can match.
def test_row_mutants_of_json_have_no_duplicate_keys():
    mutants = _structured_mutants([(JSON_TEXT,)], 0)
    assert len(mutants) > 0
    assert all(row[0].count('"plan"') <= 1 for row in mutants)
