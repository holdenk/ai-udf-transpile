# SPDX-License-Identifier: Apache-2.0
"""A served rewrite computes in the types it was verified in.

Python's ``int`` and ``float`` key a UDF as bigint and double, and the gate
binds exactly those columns. Spark binds the call's actual argument, which
can be a narrower column of the same kind. Unpinned, ``x + 1`` verified on
bigint raised ARITHMETIC_OVERFLOW on an int column at 2^31 - 1 (python
returns 2^31), ``x * x`` on a float column silently computed in float32, and
a Java UDF casting its argument to Long got an Integer. These are Spark's own
SPARK-55210 and SPARK-59089, reached through our rewrites.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pyspark")

from pyspark.sql.types import (
    ByteType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    ShortType,
    StructField,
    StructType,
)
from pyspark.sql.udf import UserDefinedFunction

from ai_udf_transpile import enable, register_impl

pytestmark = pytest.mark.spark


def plus_one(x: int) -> int:
    return x + 1


def square(x: float) -> float:
    return x * x


PLUS_ONE_JAVA = """package ai_udf;

import org.apache.spark.sql.api.java.UDF1;

public class PinnedPlusOne implements UDF1<Object, Object> {
    @Override
    public Object call(Object x) {
        return x == null ? null : ((Long) x) + 1L;
    }
}
"""


def _stored(column_type, value):
    """``value`` as the column stores it, which is what the python UDF receives."""
    from pyspark.sql import SparkSession

    spark = SparkSession.getActiveSession()
    df = spark.createDataFrame([(value,)], StructType([StructField("x", column_type)]))
    return df.collect()[0][0]


def _served_answer(spark, func, return_type, column_type, value):
    udf = UserDefinedFunction(func, return_type)
    assert udf.transpiled, "the registered rewrite was not served"
    df = spark.createDataFrame([(value,)], StructType([StructField("x", column_type)]))
    query = df.select(udf("x"))
    plan = query._jdf.queryExecution().executedPlan().toString()
    assert "Python" not in plan, plan
    return query.collect()[0][0]


@pytest.mark.parametrize(
    "column_type, value",
    [(IntegerType(), 2**31 - 1), (ShortType(), 2**15 - 1), (ByteType(), 2**7 - 1)],
    ids=["int", "smallint", "tinyint"],
)
def test_bigint_rewrite_served_on_a_narrower_int_column(spark, sqlite_path, column_type, value):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    register_impl(spark, plus_one, catalyst_sql="_udf_param_0 + 1", return_type=LongType(), verify=True)
    served = _served_answer(spark, plus_one, LongType(), column_type, value)
    # Python's int does not overflow; unpinned, int + int raised here.
    assert served == plus_one(value)


def test_double_rewrite_served_on_a_float_column(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    register_impl(
        spark, square, catalyst_sql="_udf_param_0 * _udf_param_0", return_type=DoubleType(), verify=True
    )
    served = _served_answer(spark, square, DoubleType(), FloatType(), 0.1)
    # Python squares the stored float32 in double: 0.010000000298023226.
    # Unpinned, float * float gave 0.010000000707805157.
    assert served == square(_stored(FloatType(), 0.1)) == 0.010000000298023226


def test_java_rewrite_served_on_an_int_column(spark, sqlite_path):
    enable(spark, sqlite_path=sqlite_path, backend="fake", inline_worker=False)
    spark.conf.set("spark.sql.experimental.optimizer.pyTranspilers", "ai")
    register_impl(
        spark,
        plus_one,
        kind="java_udf",
        impl_source=PLUS_ONE_JAVA,
        impl_class="ai_udf.PinnedPlusOne",
        return_type=LongType(),
        verify=True,
    )
    # Unpinned, the UDF got an Integer and failed the query casting it to Long.
    served = _served_answer(spark, plus_one, LongType(), IntegerType(), 2**31 - 1)
    assert served == 2**31
