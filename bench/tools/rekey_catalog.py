"""Copy a replay catalog and add each row under the key for another Spark version.

The plugin keys rows by spark.version, so rewrites gated on 4.3.0 miss on a Spark build with another version
(e.g. a 5.0.0-SNAPSHOT branch build).
The rewrite text is unchanged; the copy is labeled (origin suffix '+rekeyed-from-<v>') so results can say so.

  python tools/rekey_catalog.py SRC.sqlite DST.sqlite 5.0.0-SNAPSHOT
"""

import os
import shutil
import sqlite3
import sys

# the plugin checkout this harness lives in (bench/ sits at its root)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from ai_udf_transpile.catalog.sqlite import loads_list  # noqa: E402
from ai_udf_transpile.keys import udf_key  # noqa: E402


def main(src: str, dst: str, version: str) -> int:
    s = sqlite3.connect(src)
    s.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    s.close()
    shutil.copy(src, dst)
    c = sqlite3.connect(dst)
    c.row_factory = sqlite3.Row
    cols = [r[1] for r in c.execute("PRAGMA table_info(cache)")]
    n = bad = 0
    for raw in c.execute("SELECT * FROM cache").fetchall():
        old = udf_key(
            raw["source_text"],
            loads_list(raw["param_names"]),
            loads_list(raw["input_types"]),
            raw["return_type"],
            raw["spark_version"],
            raw["closure_fingerprint"] or "",
        )
        if old != raw["udf_key"]:
            bad += 1  # key scheme mismatch: do not guess
            continue
        new = dict(raw)
        new["udf_key"] = udf_key(
            raw["source_text"],
            loads_list(raw["param_names"]),
            loads_list(raw["input_types"]),
            raw["return_type"],
            version,
            raw["closure_fingerprint"] or "",
        )
        new["spark_version"] = version
        new["origin"] = f"{raw['origin'] or ''}+rekeyed-from-{raw['spark_version']}"
        c.execute(
            f"INSERT OR REPLACE INTO cache ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [new[k] for k in cols],
        )
        n += 1
    c.commit()
    print(f"rekeyed {n} rows to {version}; {bad} rows skipped (key mismatch)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:4]))
