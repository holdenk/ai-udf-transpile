# SPDX-License-Identifier: Apache-2.0
"""Streamlit dashboard for the catalog: inspect rewrites, review parked ones.

pip install 'ai-udf-transpile[dashboard]'
python -m ai_udf_transpile.dashboard --sqlite-path /tmp/ai_udf_transpile.sqlite
"""

# How __main__ hands the catalog path to the Streamlit script.
SQLITE_ENV = "AI_UDF_TRANSPILE_DASHBOARD_SQLITE"
