# SPDX-License-Identifier: Apache-2.0
"""``python -m ai_udf_transpile.dashboard``: launch the app on localhost."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

from ai_udf_transpile.dashboard import SQLITE_ENV


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Catalog and approval dashboard")
    parser.add_argument("--sqlite-path", default=os.environ.get("AI_UDF_TRANSPILE_SQLITE"))
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args(argv)
    if not args.sqlite_path:
        parser.error("--sqlite-path (or $AI_UDF_TRANSPILE_SQLITE) is required")
    try:
        from streamlit.web import cli as stcli
    except ImportError:
        parser.error("streamlit is not installed: pip install 'ai-udf-transpile[dashboard]'")
    os.environ[SQLITE_ENV] = args.sqlite_path
    app = str(Path(__file__).with_name("app.py"))
    sys.argv = [
        "streamlit", "run", app,
        "--server.address", args.host,
        "--server.port", str(args.port),
        "--browser.gatherUsageStats", "false",
    ]  # fmt: skip
    stcli.main()  # a click group: exits the process itself
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
