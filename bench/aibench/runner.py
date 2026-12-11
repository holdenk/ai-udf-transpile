"""Runner: config -> data -> arms -> plan check -> warmup -> timed repeats -> JSONL."""

import argparse
import gc
import json
import os
import statistics
import sys
import threading
import time

from aibench import config as cfgmod
from aibench import env as envmod


def _setup_paths(cfg):
    home = cfg["spark"]["home"] or os.environ.get("SPARK_HOME", "")
    if not home:
        raise SystemExit('spark.home (--set spark.home="/path") or $SPARK_HOME required')
    os.environ["SPARK_HOME"] = home
    sys.path.insert(0, os.path.join(home, "python"))
    for z in os.listdir(os.path.join(home, "python", "lib")):
        if z.startswith("py4j") or z == "pyspark.zip":
            sys.path.insert(0, os.path.join(home, "python", "lib", z))
    sys.path.insert(0, cfg["plugin"]["path"])
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")  # the hostname may not resolve
    # Python workers unpickle the fixture functions by reference: they need the plugin on the path.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [cfg["plugin"]["path"]] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    )
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ["PYSPARK_SUBMIT_ARGS"] = f"--driver-memory {cfg['spark']['driver_memory']} pyspark-shell"
    return home


def _gc(spark, enabled: bool):
    if enabled:
        gc.collect()
        spark._jvm.System.gc()


def _timed(spark, df, group: str, do_gc: bool, timeout_s: float = 0):
    """One noop write, cancelled after timeout_s (0 = no limit). Returns (wall s, executor run s, cpu s)."""
    sc = spark.sparkContext
    _gc(spark, do_gc)
    sc.setJobGroup(group, group, interruptOnCancel=True)
    fired = threading.Event()

    def expire():
        fired.set()
        sc.cancelJobGroup(group)

    timer = threading.Timer(timeout_s, expire) if timeout_s > 0 else None
    if timer:
        timer.start()
    t = time.perf_counter()
    try:
        df.write.format("noop").mode("overwrite").save()
    except Exception as e:
        if fired.is_set():  # report the deadline, not Spark's cancel text
            raise TimeoutError(f"exceeded run.timeout_s={timeout_s}") from e
        raise
    finally:
        if timer:
            timer.cancel()
            timer.join()  # a callback already running must not cancel the next job in this group
    secs = time.perf_counter() - t
    return (secs, *_executor_times(spark, group))


def _failure(e: Exception) -> tuple[str, str]:
    return (
        "timeout" if isinstance(e, TimeoutError) else "runtime_error"
    ), f"{type(e).__name__}: {str(e)[:250]}"


def _executor_times(spark, group: str):
    """Sum executorRunTime / executorCpuTime (ns -> s) over the stages of the group's jobs.

    Reads Spark's own status store (task metrics aggregated per stage); no driver time included.
    """
    try:
        sc = spark.sparkContext
        sc._jsc.sc().listenerBus().waitUntilEmpty()
        store = sc._jsc.sc().statusStore()
        run = cpu = 0
        for jid in sc.statusTracker().getJobIdsForGroup(group):
            for sid in sc.statusTracker().getJobInfo(jid).stageIds:
                sd = store.lastStageAttempt(sid)
                run += sd.executorRunTime()  # ms
                cpu += sd.executorCpuTime()  # ns
        return run / 1e3, cpu / 1e9
    except Exception as e:
        print(f"executor metrics unavailable: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
        return None, None


def _cluster_evidence(spark, sp, parts: int) -> dict:
    """Standalone mode: executor ids/hosts from Spark's status store, plus a probe of the Python workers.

    A worker's parent pid is its executor JVM, so distinct parent pids that differ from the driver JVM
    pid show the executors are separate processes (not the driver, as in local mode).
    """
    sc = spark.sparkContext

    def probe(_):
        import os
        import socket

        yield (os.getpid(), os.getppid(), socket.gethostname())

    rows = spark.sparkContext.parallelize(range(parts * 4), parts * 4).mapPartitions(probe).collect()
    sc._jsc.sc().listenerBus().waitUntilEmpty()
    it = sc._jsc.sc().statusStore().executorList(True).iterator()
    execs = []
    while it.hasNext():
        e = it.next()
        execs.append(
            {"id": e.id(), "host_port": e.hostPort(), "cores": e.totalCores(), "active": e.isActive()}
        )
    drv = int(spark._jvm.ProcessHandle.current().pid())
    exec_jvm_pids = sorted({r[1] for r in rows})
    ev = {
        "mode": "standalone",
        "master": sp["master_url"],
        "app_id": sc.applicationId,
        "executors_requested": int(sp["executors"]),
        "executor_cores": int(sp["executor_cores"]),
        "executor_memory": sp["executor_memory"],
        "executor_ids": sorted(e["id"] for e in execs if e["id"] != "driver"),
        "executors": [e for e in execs if e["id"] != "driver"],
        "driver_jvm_pid": drv,
        "executor_jvm_pids": exec_jvm_pids,
        "python_worker_pids": len({r[0] for r in rows}),
        "worker_hosts": sorted({r[2] for r in rows}),
    }
    ev["separate_jvms"] = (
        len(ev["executor_ids"]) == int(sp["executors"])
        and len(exec_jvm_pids) == int(sp["executors"])
        and drv not in exec_jvm_pids
    )
    print("cluster:", json.dumps(ev), file=sys.stderr)
    if not ev["separate_jvms"]:
        raise RuntimeError(f"standalone executors are not the requested separate JVMs: {ev}")
    return ev


def _median(xs):
    return statistics.median(xs) if xs else None


def main(argv) -> int:
    ap = argparse.ArgumentParser(prog="aibench run")
    ap.add_argument("-c", "--config")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    args = ap.parse_args(argv)
    cfg = cfgmod.load(args.config, args.set)
    home = _setup_paths(cfg)
    chash = cfgmod.config_hash(cfg)

    from pyspark.sql import SparkSession

    from aibench import arms as armmod
    from aibench import data as datamod
    from aibench.functions import registry

    run, d, sp = cfg["run"], cfg["data"], cfg["spark"]
    standalone = sp["master"] == "standalone"
    master_n = sp["master"].partition("[")[2].rstrip("]")
    if standalone:
        parts = int(sp["executors"]) * int(
            sp["executor_cores"]
        )  # fixed partition count = total executor cores
    else:
        parts = int(master_n) if master_n.isdigit() else (os.cpu_count() or 2)  # fixed partition count = N

    # ---- phase 1: session start, data generation, cache + materialize
    t_setup = time.perf_counter()
    b = (
        SparkSession.builder.master(sp["master_url"] if standalone else sp["master"])
        .appName("aibench")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", str(sp["shuffle_partitions"] or parts))
        .config("spark.default.parallelism", str(parts))
        .config("spark.sql.ansi.enabled", str(sp["ansi"]).lower())
    )
    if standalone:
        b = (
            b.config("spark.executor.cores", str(sp["executor_cores"]))
            .config("spark.executor.memory", str(sp["executor_memory"]))
            .config("spark.cores.max", str(parts))
            # executors are launched by the worker, not by the driver: pass what Python workers need
            .config("spark.executorEnv.PYTHONPATH", os.environ["PYTHONPATH"])
            .config("spark.executorEnv.PYSPARK_PYTHON", sys.executable)
            # block the first job until every executor registered, so none is missing from the run
            .config("spark.scheduler.minRegisteredResourcesRatio", "1.0")
            .config("spark.scheduler.maxRegisteredResourcesWaitingTime", "120s")
        )
    for k, v in sp["conf"].items():
        b = b.config(k, str(v))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    session_s = time.perf_counter() - t_setup
    meta = envmod.collect(chash, home, cfg["plugin"]["path"], spark.version, sp["tarball_sha512_file"])
    meta["config"] = cfg

    reg = registry()
    from aibench.corpus import corpus

    corp = corpus()
    names = run["functions"]
    if names == ["@corpus"]:  # every corpus UDF the data generator can feed
        names = sorted(corp)
    elif len(names) == 1 and names[0].startswith("@file:"):
        names = [n.strip() for n in open(names[0][6:]) if n.strip()]
    funcs = {}
    skipped = {}
    for n in names:
        f = reg.get(n) or corp.get(n)
        if f is None or f[2] is None:
            skipped[n] = "no data generator for its input types" if f else "unknown function"
            continue
        funcs[n] = f
    t_data = time.perf_counter()
    inputs = {n: datamod.build(spark, d, f[2], f[3], parts) for n, f in funcs.items()}
    data_s = time.perf_counter() - t_data
    if standalone:  # after setup timing, before any arm; fails the run if executors are not separate JVMs
        meta["cluster"] = _cluster_evidence(spark, sp, parts)

    # ---- phase 2: per-arm prep (UDF definition, fill/lookup, plan build, plan check)
    t_prep = time.perf_counter()
    built = armmod.build(spark, cfg, funcs, inputs)
    prep_total_s = time.perf_counter() - t_prep
    # baseline arm: same cached df, trivial select of the first input column
    for n, (df, cols) in inputs.items():
        built[(n, "baseline")] = armmod.Arm(df.select(cols[0]), plan_ok=True)

    out_dir = os.path.join(run["out_dir"], run["name"] or time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "results.jsonl")
    rows_n = int(d["rows"])
    do_gc = bool(run["gc"])
    timeout_s = float(run["timeout_s"])
    records: list[dict] = []

    def rec(kind, bench, fn, arm, rep, a=None, **kw):
        r = {
            "kind": kind,
            "bench": bench,
            "function": fn,
            "arm": arm,
            "repeat": rep,
            "rows": rows_n,
            "status": a.status if a else "ok",
            "plan_ok": a.plan_ok if a else None,
            "plan_note": a.note if a else "",
            "udf_type": a.udf_type if a else None,
            **kw,
        }
        records.append(r)
        return r

    for n, why in skipped.items():
        rec("prep", run["benches"][0], n, "*", -1, armmod.Arm(status="skipped", note=why))
    rec(
        "setup",
        "-",
        "",
        "",
        -1,
        session_s=session_s,
        data_s=data_s,
        setup_s=session_s + data_s,
        prep_total_s=prep_total_s,
        partitions=parts,
    )
    for bench in run["benches"]:
        for fn in funcs:
            live = [(k[1], a) for k, a in built.items() if k[0] == fn]
            live.sort(key=lambda x: x[0] != "baseline")  # baseline first, then build order
            for arm, a in live:
                rec("prep", bench, fn, arm, -1, a, prep_s=a.prep_s, fill_s=a.fill_s, lookup_s=a.lookup_s)
            runnable = [(arm, a) for arm, a in live if a.df is not None and a.status == "ok"]
            # ---- phase 3: warmup (not recorded)
            for w in range(int(run["warmup"])):
                for arm, a in list(runnable):
                    try:
                        _timed(spark, a.df, f"warmup-{bench}-{fn}", do_gc, timeout_s)
                    except Exception as e:  # e.g. the Python body raises on generated input
                        a.status, a.note = _failure(e)
                        rec("prep", bench, fn, arm, -1, a)
                        runnable.remove((arm, a))
            # ---- phase 4: timed execution only
            reps = int(run["repeats"])
            if run["interleave"] == "blocked":
                order = [(arm, a, r) for arm, a in runnable for r in range(reps)]
            else:
                order = [(arm, a, r) for r in range(reps) for arm, a in runnable]
            for arm, a, r in order:
                if a.status != "ok":
                    continue
                try:
                    secs, ex_run, ex_cpu = _timed(spark, a.df, f"t-{bench}-{fn}-{arm}-{r}", do_gc, timeout_s)
                except Exception as e:
                    a.status, a.note = _failure(e)
                    rec("prep", bench, fn, arm, -1, a)
                    continue
                rec("timed", bench, fn, arm, r, a, seconds=secs, executor_run_s=ex_run, executor_cpu_s=ex_cpu)

    # net = raw - baseline median (per bench+function); rows/s and speedups use net
    base = {}
    for r in records:
        if r["kind"] == "timed" and r["arm"] == "baseline":
            base.setdefault((r["bench"], r["function"]), []).append(r["seconds"])
    base_med = {k: _median(v) for k, v in base.items()}
    for r in records:
        if r["kind"] != "timed":
            continue
        bm = base_med.get((r["bench"], r["function"]))
        r["baseline_median_s"] = bm
        r["seconds_raw"] = r["seconds"]
        r["rows_per_s_raw"] = rows_n / r["seconds"]
        if r["arm"] == "baseline" or bm is None or r["seconds"] - bm <= 0:
            r["net_seconds"], r["rows_per_s"] = None, None
        else:
            r["net_seconds"] = r["seconds"] - bm
            r["rows_per_s"] = rows_n / r["net_seconds"]
    for r in records:
        r.setdefault("env", meta)
    with open(path, "w") as out:
        for r in records:
            out.write(json.dumps(r) + "\n")
    print(f"wrote {path}")
    spark.stop()
    return 0
