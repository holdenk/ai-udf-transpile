# SPDX-License-Identifier: Apache-2.0
"""Real-row sampling: captured values reach Hypothesis and catch vacuous passes."""

from __future__ import annotations

import time
from functools import partial

import pytest
from review_helpers import check_sql

pytest.importorskip("pyspark")

from pyspark.sql.types import StringType
from pyspark.sql.udf import UserDefinedFunction

from ai_udf_transpile import conf, enable, sampling
from ai_udf_transpile.catalog.sqlite import SqliteCatalog
from ai_udf_transpile.sampling import wrap_for_sampling, wrap_for_sampling_accumulator
from ai_udf_transpile.transpiler import get_catalog

pytestmark = pytest.mark.spark

WIDGET = (
    "def widget_name(doc: str) -> str:\n"
    "    import json\n"
    "    if doc is None:\n"
    "        return None\n"
    "    return json.loads(doc).get('widget')\n"
)

# Wrong key: '$.gadget' never exists, so SQL returns NULL everywhere.
WRONG_KEY_SQL = "get_json_object(_udf_param_0, '$.gadget')"
RIGHT_KEY_SQL = "get_json_object(_udf_param_0, '$.widget')"

REAL_SAMPLE = [['{"widget": "real-value", "other": 1}']]


_check = partial(check_sql, WIDGET, input_types=["string"], return_type="string")


def test_wrong_key_passes_vacuously_without_samples(spark):
    # Random/built-in strings never contain "widget", so python raises or
    # returns None and the wrong SQL agrees. This is the vacuous pass.
    ok, err = _check(WRONG_KEY_SQL, spark)
    assert ok, err


def test_real_sample_exposes_wrong_key(spark):
    ok, err = _check(WRONG_KEY_SQL, spark, samples=REAL_SAMPLE)
    assert not ok
    assert "mismatch" in (err or "")
    assert "real-value" in (err or "")


def test_right_key_passes_with_samples(spark):
    # Structured draws are off: they add non-string values, which this UDF
    # returns raw where get_json_object returns text.
    ok, err = _check(RIGHT_KEY_SQL, spark, samples=REAL_SAMPLE, structured_strings=False)
    assert ok, err


# With structured draws on, a non-string value exposes the raw-value UDF vs the text rewrite.
def test_right_key_rejected_on_structured_draws(spark):
    ok, err = _check(RIGHT_KEY_SQL, spark, samples=REAL_SAMPLE)
    assert not ok
    assert "mismatch on" in (err or "")


def _sampled(spark, cat, key, func, max_samples, names=("x",)):
    return wrap_for_sampling_accumulator(func, key, list(names), cat.path, max_samples, spark.sparkContext)


def test_direct_sampler_records_and_caps(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    seen = []

    def func(x):
        seen.append(x)
        return x

    wrapped = wrap_for_sampling(func, "key1", cat.path, 3)
    for value in ["a", None, "b", "c", "d", "e"]:
        wrapped(value)
    assert seen == ["a", None, "b", "c", "d", "e"]  # passthrough, all calls run
    assert cat.samples_for("key1") == [["c"], ["b"], ["a"]]  # newest first; None-only skipped; capped


def test_direct_sampler_maps_kwargs_to_positional(tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    wrapped = wrap_for_sampling(lambda a, b=None: (a, b), "key_kw", cat.path, 8)
    assert wrapped("x", b="y") == ("x", "y")
    assert wrapped(b="q", a="p") == ("p", "q")
    assert sorted(cat.samples_for("key_kw")) == [["p", "q"], ["x", "y"]]


def test_accumulator_sampler_records_and_caps(spark, tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    seen = []

    def func(x):
        seen.append(x)
        return x

    wrapped = _sampled(spark, cat, "key1", func, 3)
    for value in ["a", None, "b", "c", "d", "e", "a"]:
        wrapped(value)
    assert seen == ["a", None, "b", "c", "d", "e", "a"]  # passthrough, all calls run
    samples = cat.samples_for("key1")  # flushes the accumulator first
    assert sorted(samples) == [["a"], ["b"], ["c"]]  # None-only skipped, deduped, capped


def test_accumulator_sampler_maps_kwargs_to_positional(spark, tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    wrapped = _sampled(spark, cat, "key_kw", lambda a, b=None: (a, b), 8, names=("a", "b"))
    assert wrapped("x", b="y") == ("x", "y")
    assert wrapped(a="p", b="q") == ("p", "q")
    assert sorted(cat.samples_for("key_kw")) == [["p", "q"], ["x", "y"]]


def test_accumulator_sampler_rows_cross_executor_processes(spark, tmp_path):
    cat = SqliteCatalog(tmp_path / "c.sqlite")
    wrapped = _sampled(spark, cat, "key_job", lambda x: x, 8)
    out = spark.sparkContext.parallelize(["u", "v", "w", None], 2).map(wrapped).collect()
    assert out == ["u", "v", "w", None]
    assert sorted(cat.samples_for("key_job")) == [["u"], ["v"], ["w"]]


def test_accumulator_sampler_quota_is_per_wrapper_not_per_key(spark, tmp_path):
    cats = [SqliteCatalog(tmp_path / f"c{i}.sqlite") for i in range(2)]
    for cat in cats:
        _sampled(spark, cat, "key_twice", lambda x: x, 8)("same")
    assert [cat.samples_for("key_twice") for cat in cats] == [[["same"]], [["same"]]]


def test_accumulator_failed_write_is_retried(spark, tmp_path, monkeypatch):
    from ai_udf_transpile import sampling

    cat = SqliteCatalog(tmp_path / "c.sqlite")
    _sampled(spark, cat, "key_retry", lambda x: x, 8)("r")
    real = sampling.record_samples
    monkeypatch.setattr(sampling, "record_samples", lambda *a: False)
    sampling.flush_samples()
    monkeypatch.setattr(sampling, "record_samples", real)
    assert cat.samples_for("key_retry") == [["r"]]


def test_accumulator_sampler_pickles_without_this_package(spark, tmp_path):
    """The wrapper must unpickle and run on a worker that lacks ai_udf_transpile."""
    import subprocess
    import sys

    from pyspark import cloudpickle

    cat = SqliteCatalog(tmp_path / "c.sqlite")

    def func(x):
        return x

    payload = cloudpickle.dumps(_sampled(spark, cat, "key_pk", func, 2))
    script = (
        "import sys, pickle\n"
        "sys.modules['ai_udf_transpile'] = None\n"
        "sys.modules['ai_udf_transpile.sampling'] = None\n"
        f"w = pickle.loads({payload!r})\n"
        "assert w('s') == 's' and w('t') == 't' and w('u') == 'u'\n"
        "import pyspark.accumulators as a\n"
        "assert len(a._accumulatorRegistry) == 1\n"
        "(acc,) = a._accumulatorRegistry.values()\n"
        "assert acc._value == [['s'], ['t']], acc._value\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("accumulator", [False, True], ids=["direct", "accumulator"])
def test_samples_captured_end_to_end(spark, sqlite_path, accumulator):
    def greet(name: str) -> str:
        if name is None:
            return "hi ?"
        return "hi " + name

    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    conf.set_value(conf.SAMPLING, "true")  # opt-in
    conf.set_value(conf.PARTY_ON_STRINGS, "true")  # the hook only samples a UDF it accepts
    conf.set_value(conf.SAMPLING_ACCUMULATOR, "true" if accumulator else "false")
    sinks_before = len(sampling._sinks)
    udf = UserDefinedFunction(greet, StringType())  # cache miss -> func wrapped
    df = spark.createDataFrame([("bo",), ("holden",), (None,)], ["name"])
    assert (len(sampling._sinks) > sinks_before) == accumulator  # only the accumulator path registers a sink
    rows = [r[0] for r in df.select(udf("name")).collect()]
    assert rows == ["hi bo", "hi holden", "hi ?"]
    catalog = get_catalog()
    # Accumulator updates reach the driver just after collect() returns; direct writes are immediate.
    deadline = time.monotonic() + 10
    (key,) = catalog._conn.execute("SELECT udf_key FROM cache").fetchone()
    values: list = []
    while time.monotonic() < deadline and not values:
        values = catalog.samples_for(key)
        time.sleep(0.1)
    assert ["bo"] in values and ["holden"] in values, f"no real samples captured: {values}"
