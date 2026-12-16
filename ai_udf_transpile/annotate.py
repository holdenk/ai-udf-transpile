# SPDX-License-Identifier: Apache-2.0
"""Tell the verifier that a string parameter holds JSON or a query string.

  python -m ai_udf_transpile.annotate --sqlite-path /tmp/ai_udf_transpile.sqlite list
  python -m ai_udf_transpile.annotate --sqlite-path ... set 3fa2c1 0 json
  python -m ai_udf_transpile.annotate --sqlite-path ... clear 3fa2c1 0

Verification normally learns a string parameter's format from sampled rows
(``ai_udf_transpile.structured``). An annotation names it instead, so a
UDF with no samples, or samples of one odd shape, still gets valid JSON or
``k=v&k=v`` documents drawn for that parameter. Formats: ``json``, ``query``.

An annotation applies the next time the UDF is verified. It does not requeue
a row that is already verified; a rewrite that passed earlier stays served.

Keys may be given as any unique prefix of the full udf_key.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Optional, TextIO

from ai_udf_transpile.approve import resolve
from ai_udf_transpile.structured import STRING_FORMATS


def _string_indexes(input_types: list[str]) -> list[int]:
    """Indexes of the string parameters in ``input_types``."""
    return [i for i, t in enumerate(input_types) if t.strip().lower() == "string"]


def list_annotations(catalog: Any, out: TextIO) -> int:
    """Print every UDF with a string parameter and the format annotated on each. Returns the row count."""
    rows = [row for row in catalog.list_rows(limit=sys.maxsize) if len(_string_indexes(row.input_types)) > 0]
    if len(rows) == 0:
        print("no UDF with a string parameter in the catalog", file=out)
        return 0
    for row in rows:
        formats = catalog.string_formats_for(row.udf_key)
        params = ", ".join(
            f"[{i}] {name}: " + formats.get(i, "-")
            for i, name in enumerate(row.param_names)
            if i in _string_indexes(row.input_types)
        )
        print(f"{row.udf_key}  {row.status:<18} {params}", file=out)
    return len(rows)


def main(argv: Optional[list[str]] = None, *, out: TextIO = sys.stdout) -> int:
    """Command line entry point. Returns the exit status."""
    parser = argparse.ArgumentParser(
        description="Annotate the format (json or query) of a UDF's string parameter for verification",
    )
    parser.add_argument("--sqlite-path", default=os.environ.get("AI_UDF_TRANSPILE_SQLITE"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show string parameters and their annotated formats")
    set_parser = commands.add_parser("set", help="annotate a string parameter")
    set_parser.add_argument("key", help="udf_key or a unique prefix")
    set_parser.add_argument("index", type=int, help="parameter index (0-based)")
    set_parser.add_argument("format", choices=STRING_FORMATS)
    clear_parser = commands.add_parser("clear", help="remove an annotation")
    clear_parser.add_argument("key", help="udf_key or a unique prefix")
    clear_parser.add_argument("index", type=int, help="parameter index (0-based)")
    args = parser.parse_args(argv)
    if not args.sqlite_path:
        parser.error("--sqlite-path (or $AI_UDF_TRANSPILE_SQLITE) is required")

    from ai_udf_transpile.catalog.sqlite import SqliteCatalog

    catalog = SqliteCatalog(args.sqlite_path)
    try:
        if args.command == "list":
            list_annotations(catalog, out)
            return 0
        try:
            row = resolve(catalog.list_rows(limit=sys.maxsize), args.key, kind="catalog row")
            if args.command == "set":
                catalog.set_string_format(row.udf_key, args.index, args.format)
                print(f"set {row.udf_key} parameter {args.index} to {args.format}", file=out)
                return 0
            if catalog.clear_string_format(row.udf_key, args.index):
                print(f"cleared {row.udf_key} parameter {args.index}", file=out)
                return 0
            print(f"unchanged {row.udf_key}: parameter {args.index} had no annotation", file=out)
            return 1
        except (KeyError, ValueError) as exc:
            print(f"error: {exc.args[0]}", file=out)
            return 1
    finally:
        catalog.close()


if __name__ == "__main__":
    raise SystemExit(main())
