"""Seeded synthetic data. Column kinds: int, int_pos (1..99), float (0.001..1000), bool, str."""

from pyspark.sql import functions as F


def _int_col(d: dict, seed: int):
    u = F.rand(seed)
    if d["int_dist"] == "skewed":
        u = F.pow(u, F.lit(1.0 + float(d["skew"])))
    return F.floor(u * d["int_max"]).cast("long")


def _str_col(d: dict, seed: int):
    # >=64 chars of hex derived from a random key, cut to a per-row length
    key = F.floor(F.rand(seed) * 1e12).cast("string")
    base = F.concat(
        *[F.sha2(F.concat(key, F.lit(str(i))), 256) for i in range(max(1, d["string_len"] // 64 + 1))]
    )
    n = int(d["string_len"])
    if d["string_len_dist"] == "uniform":
        ln = (F.floor(F.rand(seed + 1) * n) + 1).cast("int")
    else:
        ln = F.lit(n)
    return F.substring(base, 1, ln)


def build(spark, d: dict, kinds: list[str], nullable: bool, partitions: int):
    """Cached DataFrame with one column per kind; returns (df, column names)."""
    names = [f"c{i}" for i in range(len(kinds))]
    cols = []
    for i, (name, kind) in enumerate(zip(names, kinds)):
        seed = int(d["seed"]) + 10 * i
        if kind == "int":
            c = _int_col(d, seed)
        elif kind == "int_pos":
            c = (F.floor(F.rand(seed) * 99) + 1).cast("long")
        elif kind == "float":
            c = (F.rand(seed) * 1000 + 0.001).cast("double")  # positive: log/sqrt-style bodies stay in domain
        elif kind == "bool":
            c = F.rand(seed) < 0.5
        elif kind == "str":
            c = _str_col(d, seed)
        else:
            raise ValueError(kind)
        if nullable and d["null_fraction"] > 0:
            c = F.when(F.rand(seed + 7) < d["null_fraction"], F.lit(None)).otherwise(c)
        cols.append(c.alias(name))
    df = spark.range(0, int(d["rows"]), numPartitions=partitions).select(*cols).cache()
    df.count()
    return df, names
