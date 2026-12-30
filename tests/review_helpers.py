# SPDX-License-Identifier: Apache-2.0
"""Shared setup: pending and parked catalog rows, jobs, gate runs and review decisions."""

from __future__ import annotations

import typing

from ai_udf_transpile import conf, review
from ai_udf_transpile.backends.fake import FakeBackend, greet
from ai_udf_transpile.catalog import AWAITING_APPROVAL
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.keys import canonical_source_from_func
from ai_udf_transpile.targets import KIND_CATALYST, TranspileJob, TranspileResult
from ai_udf_transpile.verify import hypothesis_check
from ai_udf_transpile.worker import process_row

_SPARK_TYPES = {int: "bigint", str: "string", float: "double", bool: "boolean"}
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


def _source(func) -> str:
    return func if isinstance(func, str) else canonical_source_from_func(func)


def pending(cat, key="k", func=greet, types=None, ret=None):
    """Seed a pending row. ``func`` may be source text; types default to its annotations."""
    if types is None or ret is None:
        *hinted, returned = [_SPARK_TYPES[t] for t in typing.get_type_hints(func).values()]
        types, ret = types or hinted, ret or returned
    cat.insert_pending(
        udf_key=key,
        source_text=_source(func),
        param_names=[f"p{i}" for i in range(len(types))],
        input_types=list(types),
        input_categories=["string" if t == "string" else "numeric" for t in types],
        return_type=ret,
        spark_version="test",
        closure_fingerprint="",
        captures={},
    )
    return cat.get(key)


def job_for(func, **overrides) -> TranspileJob:
    """A bigint -> bigint job for ``func``, with any field overridden."""
    params = list(func.__code__.co_varnames[: func.__code__.co_argcount])
    fields = dict(
        udf_key="k",
        source_text=canonical_source_from_func(func),
        param_names=params,
        input_types=["bigint"] * len(params),
        input_categories=["numeric"] * len(params),
        return_type="bigint",
        captures={},
    )
    return TranspileJob(**{**fields, **overrides})


def check_sql(func, sql, spark, input_types, return_type, *, max_examples=20, **opts):
    """Run the gate on a SQL rewrite of ``func`` (a function or its source text)."""
    return hypothesis_check(
        source_text=_source(func),
        captures={},
        result=TranspileResult(kind=KIND_CATALYST, sql=sql),
        input_types=input_types,
        return_type=return_type,
        spark=spark,
        max_examples=max_examples,
        **opts,
    )


def approval_of_tests(row, decision, reviewer="alice", project="default", created_at=None):
    return review.Approval(
        project=project,
        code_digest=row.code_digest,
        scope=review.SCOPE_TESTS,
        decision=decision,
        reviewer=reviewer,
        test_digest=row.test_digest,
        created_at=created_at,
    )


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
