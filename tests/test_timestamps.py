# SPDX-License-Identifier: Apache-2.0
"""Catalog timestamps order rows stamped within the same second."""

from __future__ import annotations

from datetime import datetime, timezone

import ai_udf_transpile.catalog as catalog_mod
from ai_udf_transpile.catalog import iso_now, parse_iso


def test_same_second_stamps_are_ordered(monkeypatch):
    times = iter(
        [
            datetime(2026, 12, 10, 10, 0, 0, 100_000, tzinfo=timezone.utc),
            datetime(2026, 12, 10, 10, 0, 0, 200_000, tzinfo=timezone.utc),
        ]
    )
    monkeypatch.setattr(catalog_mod, "utc_now", lambda: next(times))
    first, second = iso_now(), iso_now()
    assert first < second


def test_stamps_sort_after_older_second_resolution_rows():
    # Rows written before sub-second stamps keep sorting where they belong.
    assert "2026-12-10T10:00:00" < "2026-12-10T10:00:00.000001" < "2026-12-10T10:00:01"
    assert "2026-12-10T09:59:59.999999" < "2026-12-10T10:00:00"


def test_parse_iso_reads_both_formats():
    assert parse_iso("2026-12-10T10:00:00") == datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    assert parse_iso("2026-12-10T10:00:00.250000") == datetime(
        2026, 12, 10, 10, 0, 0, 250_000, tzinfo=timezone.utc
    )
    assert parse_iso(iso_now()) is not None
    assert parse_iso("not a time") is None
