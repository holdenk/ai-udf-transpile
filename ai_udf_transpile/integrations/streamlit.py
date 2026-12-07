# SPDX-License-Identifier: Apache-2.0
"""Streamlit reruns the script on every interaction, on a fresh thread each time.

``init()`` is safe to call at the top of every rerun: the catalog and worker are
registered once per server process.
"""

from __future__ import annotations

from typing import Any

import streamlit as st


@st.cache_resource(show_spinner=False)
def _enable(_spark: Any, **kwargs: Any) -> Any:
    import ai_udf_transpile

    if _spark is None:
        from pyspark.sql import SparkSession

        _spark = SparkSession.builder.getOrCreate()
    return ai_udf_transpile.enable(_spark, **kwargs)


def init(spark: Any = None, **kwargs: Any) -> Any:
    """``ai_udf_transpile.enable(spark, **kwargs)`` once per server process; returns the catalog.

    The first call wins: a later call with a different session or kwargs gets the first one's catalog.
    """
    return _enable(spark, **kwargs)
