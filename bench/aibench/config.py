"""TOML config with dotted CLI overrides (--set section.key=value)."""

import copy
import hashlib
import json
import os
import tomllib

DEFAULTS = {
    "spark": {
        "home": "",  # empty = $SPARK_HOME (a Spark binary release or build)
        "tarball_sha512_file": "",  # published .sha512 of a binary release, recorded in env
        "master": "local[2]",  # local[N] | standalone
        # standalone only: scripts/run_standalone.sh starts a master + worker (spark://127.0.0.1:7077)
        "executors": 2,
        "executor_cores": 2,
        "executor_memory": "2g",
        "master_url": "spark://127.0.0.1:7077",
        "driver_memory": "4g",
        "shuffle_partitions": 0,  # 0 = number of local cores
        "ansi": True,
        "conf": {},
    },
    "data": {
        "rows": 1_000_000,
        "seed": 42,
        "int_max": 1_000_000_000,
        "int_dist": "uniform",  # uniform | skewed
        "skew": 3.0,  # exponent for skewed: larger = more small values
        "null_fraction": 0.0,  # applied only to null-tolerant functions
        "string_len": 16,  # max length
        "string_len_dist": "uniform",  # uniform | fixed
    },
    "run": {
        "benches": ["micro"],
        "functions": ["plus_one"],
        "warmup": 3,
        "repeats": 5,
        "udf_types": ["plain"],  # plain | arrow | pandas (pandas only for element-wise functions)
        "interleave": "round_robin",  # round_robin | blocked
        "timeout_s": 600,
        "sink": "noop",
        "gc": True,  # System.gc() + gc.collect() before each timed run
        "out_dir": "out",
        "name": "",
    },
    "arms": {
        "list": ["python", "arrow", "static", "bytecode_sql"],
    },
    "ai": {
        "representation": "source",  # source | bytecode | source+bytecode
        "backend": "",  # empty = no backend (never calls a model)
        "model": "",
        "catalog": "",  # sqlite path with cached rewrites
        "catalog_dir": "",  # <dir>/{catalyst,java_udf,rust}.sqlite, one per target kind
        "replay_only": True,
        "fork_adapter": False,  # unmerged PR build only: see arms.fork_adapter
    },
    # the plugin checkout this harness lives in (bench/ sits at its root)
    "plugin": {"path": os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))},
}


def _merge(base, over):
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict) and k != "conf":
            _merge(base[k], v)
        else:
            base[k] = v


def _parse_value(text: str):
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def load(path: str | None, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path, "rb") as f:
            _merge(cfg, tomllib.load(f))
    for item in overrides:
        key, _, val = item.partition("=")
        parts = key.split(".")
        if key.startswith("spark.conf."):  # the suffix is one Spark property name, dots included
            parts = ["spark", "conf", key[len("spark.conf.") :]]
        node = cfg
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(val)
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def standalone_resources(cfg: dict) -> tuple[int, str]:
    """(total cores, memory) the single in-container worker must offer for the requested executors."""
    sp = cfg["spark"]
    n = int(sp["executors"])
    mem = str(sp["executor_memory"])
    unit = mem[-1].lower()
    return n * int(sp["executor_cores"]), f"{n * int(mem[:-1])}{unit}"
