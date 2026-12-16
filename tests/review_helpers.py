# SPDX-License-Identifier: Apache-2.0
"""Shared setup for the review-store, review-worker and review-CLI tests."""

from __future__ import annotations

from ai_udf_transpile import conf, review
from ai_udf_transpile.backends.fake import FakeBackend, greet
from ai_udf_transpile.catalog import AWAITING_APPROVAL
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.targets import TranspileResult
from ai_udf_transpile.worker import process_row

OK = lambda **k: (True, None)  # noqa: E731


class ScriptedBackend:
    """Answers every job with one catalyst SQL and remembers the jobs it saw."""

    name = "scripted"

    def __init__(self, sql: str = "concat('hi ', _udf_param_0)"):
        self.sql = sql
        self.jobs: list = []

    def run(self, job, sandbox):
        self.jobs.append(job)
        return TranspileResult(kind="catalyst", sql=self.sql)


def pending(cat, key="k", func=greet, types=("string",), ret="string"):
    cat.insert_pending(
        udf_key=key,
        source_text=canonical_source_from_func(func),
        param_names=[f"p{i}" for i in range(len(types))],
        input_types=list(types),
        input_categories=["string" if t == "string" else "numeric" for t in types],
        return_type=ret,
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    return cat.get(key)


def run(cat, key="k", backend=None, verify_fn=OK):
    assert cat.claim(key, "fake")
    process_row(cat, cat.get(key), backend or FakeBackend(), spark=None, verify_fn=verify_fn)
    return cat.get(key)


def parked(path, key="k", **kw):
    """A catalog holding one row parked in awaiting_approval (requireApproval=all)."""
    conf.set_value(conf.REQUIRE_APPROVAL, "all")
    cat = SqliteCatalog(path)
    pending(cat, key, **kw)
    assert run(cat, key).status == AWAITING_APPROVAL
    return cat


def decision_on(cat, row, project="default"):
    """The latest decision on ``row``'s tests in ``project`` ("approve"/"reject"), or None."""
    found = [
        a
        for a in cat.approvals_for(row.code_digest, project)
        if a.scope == review.SCOPE_TESTS and a.test_digest == row.test_digest
    ]
    latest = review.latest_decision(found)
    return latest.decision if latest else None


def review_tests(cat, key, decision, project="default", reviewer="alice", **kw):
    """Decide the tests of ``key`` as the reviewer saw them (the row's current digests)."""
    row = cat.get(key)
    kw.setdefault("expected_test_digest", row.test_digest)
    return cat.review_tests(key, reviewer, decision, project=project, **kw)
