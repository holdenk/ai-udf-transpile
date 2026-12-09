# SPDX-License-Identifier: Apache-2.0
"""Detect structured string columns and derive deterministic variants of sampled rows.

A string parameter often holds JSON or a ``k=v&k=v`` query string. Real
sampled rows are usually all the same shape, so the inputs that expose a
wrong rewrite (a missing key, a nested value, a prefixed key, a duplicate
key) never run. The mutators here produce those inputs from the rows that
were sampled. They use no randomness: a mutant that kills a rewrite kills it
on every run.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

FORMAT_JSON = "json"
FORMAT_QUERY = "query"

# Bound the work per row: a sampled payload with hundreds of keys would
# otherwise flood the explicit-example budget.
_MAX_MUTATED_KEYS = 5

_QUERY_PAIR = r"[^=&\s]+=[^&]*"
_QUERY_SHAPE = re.compile(rf"{_QUERY_PAIR}(?:&{_QUERY_PAIR})*")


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


def mutate(text: str, format_name: str) -> list[str]:
    """Variants of ``text`` for the detected ``format_name``."""
    if format_name == FORMAT_JSON:
        # Python's json.loads keeps the last duplicate key and get_json_object
        # the first, so a duplicate key rejects every correct get_json_object
        # rewrite. Real payloads do not repeat keys.
        return mutate_json(text, duplicate_keys=False)
    if format_name == FORMAT_QUERY:
        return mutate_query(text)
    return []


def _unique(original: str, candidates: Iterable[str]) -> list[str]:
    """Candidates in order, without repeats and without the original text."""
    seen = {original}
    out: list[str] = []
    for candidate in candidates:
        if candidate not in seen:
            seen.add(candidate)
            out.append(candidate)
    return out


def mutate_json(text: str, duplicate_keys: bool = True) -> list[str]:
    """Variants of a top-level JSON object, grouped by kind so a cut keeps every kind.

    For each of the first few keys: the key dropped, set to null, nested as
    ``{"tier": value}``, set to ``true``, set to a number, set to ``""``,
    wrapped in a list, and duplicated with a different value (placed after
    and before the real one, as raw text; only when ``duplicate_keys``).
    Also one added unknown key.
    """
    try:
        parsed = json.loads(text)
    except ValueError:
        return []
    if not isinstance(parsed, dict):
        return []
    keys = list(parsed)[:_MAX_MUTATED_KEYS]

    def with_value(key: str, value: Any) -> str:
        return json.dumps({**parsed, key: value})

    def duplicated(key: str, after: bool) -> str:
        pairs = [f"{json.dumps(name)}: {json.dumps(value)}" for name, value in parsed.items()]
        extra = f"{json.dumps(key)}: {json.dumps('dup')}"
        pairs = pairs + [extra] if after else [extra] + pairs
        return "{" + ", ".join(pairs) + "}"

    out: list[str] = []
    out += [json.dumps({name: value for name, value in parsed.items() if name != key}) for key in keys]
    out += [with_value(key, None) for key in keys]
    out += [with_value(key, {"tier": parsed[key]}) for key in keys]
    out += [with_value(key, True) for key in keys]
    out += [with_value(key, 42) for key in keys]
    out += [with_value(key, "") for key in keys]
    out += [with_value(key, [parsed[key]]) for key in keys]
    if duplicate_keys:
        out += [duplicated(key, after=True) for key in keys]
        out += [duplicated(key, after=False) for key in keys]
    out.append(json.dumps({**parsed, "zz_unknown": "x"}))
    return _unique(text, out)


def mutate_query(text: str) -> list[str]:
    """Variants of a ``k=v&k=v`` string, grouped by kind so a cut keeps every kind.

    For each pair: the pair dropped, the value emptied (``k=``), the key
    prefixed (``x`` + key), and the pair repeated at the end with a different
    value. Also the pair order reversed.
    """
    pairs = text.split("&")
    if any("=" not in pair for pair in pairs):
        return []
    split = [pair.split("=", 1) for pair in pairs]

    def joined(items: list[list[str]]) -> str:
        return "&".join(f"{key}={value}" for key, value in items)

    out: list[str] = []
    out += [joined(split[:i] + split[i + 1 :]) for i in range(len(split))]
    out += [joined(split[:i] + [[key, ""]] + split[i + 1 :]) for i, (key, _) in enumerate(split)]
    out += [joined(split[:i] + [["x" + key, value]] + split[i + 1 :]) for i, (key, value) in enumerate(split)]
    out += [joined(split + [[key, "dup"]]) for key, _ in split]
    out.append(joined(split[::-1]))
    return [mutant for mutant in _unique(text, out) if len(mutant) > 0]
