# SPDX-License-Identifier: Apache-2.0
"""Shared setup for the payload-digest and dashboard tests."""

from __future__ import annotations

from ai_udf_transpile import conf
from ai_udf_transpile.backends.fake import FakeBackend, plus_one
from ai_udf_transpile.catalog import AWAITING_APPROVAL
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.worker import process_row


def parked_row(path, key="k"):
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(path)
    cat.insert_pending(
        udf_key=key,
        source_text=canonical_source_from_func(plus_one),
        param_names=["x"],
        input_types=["bigint"],
        input_categories=["numeric"],
        return_type="bigint",
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    assert cat.claim(key, "fake")
    process_row(cat, cat.get(key), FakeBackend(), spark=None, verify_fn=lambda **k: (True, None))
    assert cat.get(key).status == AWAITING_APPROVAL
    return cat


def swap_payload(path, key="k", sql="_udf_param_0 + 2"):
    other = SqliteCatalog(path)  # a second connection, like another process
    other._conn.execute("UPDATE cache SET catalyst_sql = ? WHERE udf_key = ?", (sql, key))
    other.close()
