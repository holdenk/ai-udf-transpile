"""Fill AI rewrite catalogs with a real backend, resumable, one UDF at a time.

  python -m aibench.fill --repr source --kind catalyst --model MODEL [--only f ...] [--limit N]

This is the only module that calls a model; it uses the plugin's own backend (``--backend``, default
``claude``; the CLI must be installed and logged in). Runs never call it: the arms replay a finished
catalog (``ai.catalog_dir``). Spark comes from $SPARK_HOME (or --spark-home).

Catalog: <catalogs>/<repr><tag>/<kind>.sqlite. Per-fill record (status, attempts, wall time):
<catalogs>/<repr><tag>/fill-<kind>.jsonl. tools/breakeven.py reads those records.
A row that already settled (success/failed) is skipped, so an interrupted fill can be resumed.
"""

import argparse
import json
import os
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", default="source", choices=["source", "bytecode", "source+bytecode"])
    ap.add_argument("--kind", default="catalyst", choices=["catalyst", "java_udf"])
    ap.add_argument("--backend", default="claude", choices=["claude", "codex", "cursor", "coco", "pi"])
    ap.add_argument("--model", required=True, help="model id passed to the backend")
    ap.add_argument("--binary", default="", help="backend CLI binary (default: the plugin's)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--only-file")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new fills (budget check)")
    ap.add_argument("--tag", default="", help="catalog dir suffix, e.g. -haiku")
    ap.add_argument("--catalogs", default=os.path.join(HERE, "catalogs"), help="catalog root dir")
    ap.add_argument("--spark-home", default="")
    args = ap.parse_args()

    from aibench.config import load
    from aibench.runner import _setup_paths

    cfg = load(None, [f'spark.home="{args.spark_home}"'] if args.spark_home else [])
    _setup_paths(cfg)
    from pyspark.sql import SparkSession
    from pyspark.sql.udf import UserDefinedFunction

    from ai_udf_transpile import conf, enable
    from ai_udf_transpile.backends import get_backend
    from ai_udf_transpile.keys import canonical_source_from_func
    from ai_udf_transpile.transpiler import _spark_version
    from ai_udf_transpile.worker import process_row
    from aibench.corpus import corpus

    funcs = corpus()
    names = sorted(funcs)
    if args.only_file:
        names = [n.strip() for n in open(args.only_file) if n.strip() in funcs]
    if args.only:
        names = [n for n in names if n in args.only]

    cat_dir = os.path.join(args.catalogs, args.repr + args.tag)
    os.makedirs(cat_dir, exist_ok=True)
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("aibench-fill")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.ansi.enabled", "true")
        .config("spark.sql.experimental.optimizer.transpilePyUDFs", "true")
        .config("spark.sql.experimental.optimizer.pyTranspilers", "ai")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    catalog = enable(
        spark,
        sqlite_path=os.path.join(cat_dir, f"{args.kind}.sqlite"),
        backend=args.backend,
        inline_worker=False,
    )
    settings = [
        (conf.TARGETS, args.kind),
        (conf.AI_REPRESENTATION, args.repr),
        (conf.PARTY_ON_STRINGS, "true"),
    ]
    settings.append((getattr(conf, f"MODEL_{args.backend.upper()}"), args.model))
    if args.binary:
        settings.append((getattr(conf, f"BINARY_{args.backend.upper()}"), args.binary))
    for k, v in settings:
        conf.set_value(k, v, spark)
    backend = get_backend(spark=spark)
    version = _spark_version(spark)

    def one(cols, src, key=None):  # the row for this Spark version's key (or just-queued udf_key)
        where, args_ = (
            ("udf_key = ?", (key,)) if key else ("source_text = ? AND spark_version = ?", (src, version))
        )
        with catalog._lock:
            return catalog._conn.execute(f"SELECT {cols} FROM cache WHERE {where}", args_).fetchone()

    log = open(os.path.join(cat_dir, f"fill-{args.kind}.jsonl"), "a")
    new = 0
    for name in names:
        fn, rt = funcs[name][0], funcs[name][1]
        key_src = canonical_source_from_func(fn)
        row = one("status", key_src)
        if row is not None and row[0] in ("success", "failed"):
            continue
        if args.limit and new >= args.limit:
            break
        tag = f"{args.repr}{args.tag}/{args.kind}/{name}"
        os.environ["AIBENCH_FILL_TAG"] = tag
        t0 = time.time()
        key = None
        try:
            UserDefinedFunction(fn, rt)  # queues the pending row
            queued = one("udf_key", key_src)
            key = queued[0] if queued else None
            err = "not queued (the plugin hook declined this UDF)"
            if key:
                catalog.reclaim_stale(
                    conf.get_int(conf.CLAIM_TIMEOUT, spark, int(conf.DEFAULTS[conf.CLAIM_TIMEOUT])),
                    conf.get_int(conf.MAX_RETRIES, spark, int(conf.DEFAULTS[conf.MAX_RETRIES])),
                )
                token = catalog.claim(key, backend.name)
                err = "" if token else "row not claimable (running or parked)"
                if token:
                    process_row(catalog, catalog.get(key), backend, spark, claim_token=token)
        except Exception as e:
            err = f"{type(e).__name__}: {e}"[:300]
        wall = time.time() - t0
        row = one("status, error, model, attempt_count, target_kind", key_src, key)
        rec = {
            "tag": tag,
            "function": name,
            "repr": args.repr,
            "kind": args.kind,
            "model": args.model,
            "status": row[0] if row else "no_row",
            "error": (row[1] if row else err) or err,
            "catalog_model": row[2] if row else None,
            "attempts": row[3] if row else None,
            "target_kind": row[4] if row else None,
            "wall_s": round(wall, 2),
            "t0": t0,
        }
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec)[:300], flush=True)
        new += 1
    spark.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
