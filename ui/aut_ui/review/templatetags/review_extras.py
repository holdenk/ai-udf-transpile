import json

from django import template

from ai_udf_transpile.catalog import parse_iso
from ai_udf_transpile.review import APPROVE, REJECT

register = template.Library()


@register.filter
def pretty(value):
    return json.dumps(value, indent=2, sort_keys=True, default=str)


@register.filter
def stamp(value):
    """A catalog timestamp (UTC, maybe with microseconds) to the second; anything else as it is."""
    parsed = parse_iso(value) if isinstance(value, str) else None
    return parsed.strftime("%Y-%m-%d %H:%M:%S UTC") if parsed else (value or "")


@register.filter
def decided(decision):
    """``approve`` / ``reject`` as a past tense: "approved", "rejected"."""
    return {APPROVE: "approved", REJECT: "rejected"}.get(decision, decision)
