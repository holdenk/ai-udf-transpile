# SPDX-License-Identifier: Apache-2.0
"""Learn the shape of structured string columns and generate more of it.

A string parameter often holds JSON or a ``k=v&k=v`` query string. Random
text makes the parser raise, and a row where Python raises is never
compared. ``detect_format`` and ``infer_shape`` read the format and the keys
off sampled values; ``strategy_for_format`` draws valid documents of that
format that drift from the sample (a missing key, a value of another type,
a nested value, a prefixed key) so a wrong rewrite has a chance to differ.
For JSON, half the draws keep every top-level sampled key, so a parser that
indexes those keys does not just raise and the row is actually compared.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from hypothesis import strategies as st
from hypothesis.strategies import SearchStrategy

FORMAT_JSON = "json"
FORMAT_QUERY = "query"
STRING_FORMATS = (FORMAT_JSON, FORMAT_QUERY)

# Nested objects are described two levels deep: top-level keys and their children.
_MAX_SHAPE_DEPTH = 2

_QUERY_PAIR = r"[^=&\s]+=[^&]*"
_QUERY_SHAPE = re.compile(rf"{_QUERY_PAIR}(?:&{_QUERY_PAIR})*")
_URL_SAFE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._~-"


@dataclass
class Shape:
    """Keys seen in sampled values, and per key the JSON value types seen.

    ``children`` holds the same description for the keys of nested objects
    (JSON only, bounded depth). A query string has keys and no types.
    """

    types: dict[str, set[str]] = field(default_factory=dict)
    children: dict[str, "Shape"] = field(default_factory=dict)

    @property
    def keys(self) -> list[str]:
        """Known keys in first-seen order."""
        return list(self.types)


def detect_format(values: Iterable[Any]) -> Optional[str]:
    """Return ``"json"`` or ``"query"`` when every non-None value has that shape, else None.

    ``"json"`` means each value parses to a JSON object. ``"query"`` means
    each value is ``key=value`` pairs joined by ``&``. No non-None value
    returns None, as does a column that mixes shapes.
    """
    present = [value for value in values if value is not None]
    if len(present) == 0 or not all(isinstance(value, str) for value in present):
        return None
    if all(_is_json_object(value) for value in present):
        return FORMAT_JSON
    if all(_QUERY_SHAPE.fullmatch(value) is not None for value in present):
        return FORMAT_QUERY
    return None


def _is_json_object(text: str) -> bool:
    """True when ``text`` parses to a top-level JSON object."""
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def _type_name(value: Any) -> str:
    """JSON type name of a parsed value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    return "list" if isinstance(value, list) else "dict"


def _shape_of_objects(objects: list[dict], depth: int) -> Shape:
    """Merge the keys and value types of parsed JSON objects, ``depth`` levels deep."""
    shape = Shape()
    nested: dict[str, list[dict]] = {}
    for obj in objects:
        for key, value in obj.items():
            shape.types.setdefault(key, set()).add(_type_name(value))
            if isinstance(value, dict):
                nested.setdefault(key, []).append(value)
    if depth < _MAX_SHAPE_DEPTH:
        shape.children = {key: _shape_of_objects(inner, depth + 1) for key, inner in nested.items()}
    return shape


def infer_shape(values: Iterable[Any], format_name: str) -> Shape:
    """Describe the keys (and for JSON the value types) of the non-None ``values``."""
    present = [value for value in values if isinstance(value, str)]
    if format_name == FORMAT_JSON:
        parsed = []
        for text in present:
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if isinstance(obj, dict):
                parsed.append(obj)
        return _shape_of_objects(parsed, 1)
    shape = Shape()
    for text in present:
        for pair in text.split("&"):
            key = pair.split("=", 1)[0]
            if len(key) > 0:
                shape.types.setdefault(key, set())
    return shape


def random_text(max_size: int = 16) -> SearchStrategy[str]:
    """Plain random text that a Spark string can hold.

    Excludes surrogates (invalid in Spark strings) and codepoints
    unassigned in this Python's Unicode: the JVM may run a newer Unicode
    and case-map them (e.g. U+A7D5 -> U+A7D4 on JDKs with Unicode 16 vs
    Python 3.13's 15.1), a version skew no rewrite can control.
    Assigned-char mappings are stable per Unicode policy.
    """
    return st.text(alphabet=st.characters(blacklist_categories=("Cs", "Cn")), max_size=max_size)


def _key() -> SearchStrategy[str]:
    """A short random object key."""
    return st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1, max_size=6)


def _scalar_by_type() -> dict[str, SearchStrategy[Any]]:
    """One strategy per scalar JSON type name."""
    return {
        "null": st.none(),
        "bool": st.booleans(),
        "int": st.integers(min_value=-1000, max_value=1000),
        "float": st.floats(allow_nan=False, allow_infinity=False),
        "str": random_text(6),
    }


def _any_json_value() -> SearchStrategy[Any]:
    """Any small JSON value: scalars, lists and nested objects (via ``st.recursive``)."""
    scalar = st.one_of(*_scalar_by_type().values())
    nested = st.recursive(
        scalar,
        lambda inner: st.one_of(
            st.lists(inner, max_size=3),
            st.dictionaries(_key(), inner, max_size=3),
        ),
        max_leaves=4,
    )
    return st.one_of(
        *_scalar_by_type().values(),
        st.lists(nested, max_size=3),
        st.dictionaries(_key(), nested, max_size=3),
    )


def _observed_value(
    types: set[str],
    children: Optional[Shape],
    depth: int,
    nested: Callable[[Shape, int], SearchStrategy[dict]],
) -> SearchStrategy[Any]:
    """A value of one of the observed ``types``; a nested object is drawn by ``nested``."""
    observed: list[SearchStrategy[Any]] = []
    scalars = _scalar_by_type()
    for name in sorted(types):
        if name in scalars:
            observed.append(scalars[name])
        elif name == "list":
            observed.append(st.lists(_any_json_value(), max_size=3))
        elif children is not None:
            observed.append(nested(children, depth + 1))
        else:
            observed.append(st.dictionaries(_key(), _any_json_value(), max_size=3))
    if len(observed) == 0:
        return _any_json_value()
    return st.one_of(*observed)


def _value_for(
    types: set[str],
    children: Optional[Shape],
    depth: int,
    nested: Optional[Callable[[Shape, int], SearchStrategy[dict]]] = None,
) -> SearchStrategy[Any]:
    """A value for a key: about half the draws use an observed type, the rest anything.

    An observed nested object is drawn by ``nested`` (default ``_object_for``).
    """
    anything = _any_json_value()
    if len(types) == 0:
        return anything
    return st.one_of(_observed_value(types, children, depth, nested or _object_for), anything)


def _object_with_known_keys(shape: Shape, depth: int) -> SearchStrategy[dict]:
    """An object with every known key; values as in ``_object_for``.

    A parser that indexes the sampled keys does not raise ``KeyError`` on
    these, so Python returns a value and the row is actually compared,
    while each value still leaves its observed type about half the time.
    A nested object keeps its own known keys only when its value is drawn
    from the observed object type; the other half may be any JSON value,
    ``{}`` included.
    """
    if len(shape.types) == 0:
        return st.dictionaries(_key(), _any_json_value(), max_size=3)
    return st.fixed_dictionaries(
        {
            key: _value_for(types, shape.children.get(key), depth, _object_with_known_keys)
            for key, types in shape.types.items()
        }
    )


def _object_for(shape: Shape, depth: int) -> SearchStrategy[dict]:
    """An object whose known keys are each present or missing, sometimes with one extra key."""
    missing = object()
    if len(shape.types) == 0:
        return st.dictionaries(_key(), _any_json_value(), max_size=3)
    fields = {
        key: st.one_of(
            _value_for(types, shape.children.get(key), depth),
            _value_for(types, shape.children.get(key), depth),
            st.just(missing),
        )
        for key, types in shape.types.items()
    }
    extra = st.one_of(st.none(), st.tuples(_key(), _any_json_value()))

    def build(drawn: dict, added: Optional[tuple]) -> dict:
        """Drop the missing keys and add the extra key if it is new."""
        obj = {key: value for key, value in drawn.items() if value is not missing}
        if added is not None and added[0] not in shape.types:
            obj[added[0]] = added[1]
        return obj

    return st.builds(build, st.fixed_dictionaries(fields), extra)


def _query_strategy(shape: Shape) -> SearchStrategy[str]:
    """Query strings from the known keys plus prefixed and random keys, with repeats."""
    known = shape.keys
    keys: SearchStrategy[str] = _key()
    if len(known) > 0:
        keys = st.one_of(
            st.sampled_from(known),
            st.sampled_from(known),
            st.sampled_from(["x" + key for key in known]),
            _key(),
        )
    value = st.text(alphabet=_URL_SAFE, max_size=8)
    pairs = st.lists(st.tuples(keys, value), min_size=1, max_size=4)
    return pairs.map(lambda items: "&".join(f"{key}={val}" for key, val in items))


def strategy_for_format(format_name: str, shape: Shape) -> SearchStrategy[str]:
    """Strings of ``format_name`` that start from ``shape`` and often leave it.

    JSON: each value is of an observed type about half the time and any
    JSON value (null, bool, number, text, list, nested object) otherwise.
    Half the draws keep every top-level known key (a nested object keeps its
    keys when its value takes the observed type); in the other half each
    known key is independently present or missing and sometimes one extra
    key is added.
    Query: pairs of known, prefixed and random keys, with repeated keys and
    empty values.
    """
    if format_name == FORMAT_JSON:
        return st.one_of(_object_with_known_keys(shape, 1), _object_for(shape, 1)).map(json.dumps)
    if format_name == FORMAT_QUERY:
        return _query_strategy(shape)
    raise ValueError(f"unknown string format: {format_name}")
