"""Environment metadata recorded on every result row."""

import datetime
import os
import platform
import re
import subprocess
import sys


def _git(path: str, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", path, *args], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except Exception:
        return ""


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith(("model name", "cpu part")):
                    return line.split(":", 1)[1].strip()
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        m = re.search(r"Model name:\s*(.+)", out)
        return m.group(1).strip() if m else ""
    except Exception:
        return ""


def _cgroup_cpus() -> float | None:
    """CPU limit from cgroup v2 cpu.max (containers); None when unlimited or not present."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        return None if quota == "max" else round(int(quota) / int(period), 2)
    except (OSError, ValueError):
        return None


def _java_version() -> str:
    try:
        r = subprocess.run(["java", "-version"], capture_output=True, text=True)
        return (r.stderr or r.stdout).splitlines()[0]
    except Exception:
        return ""


def _release(spark_home: str, sha_file: str) -> dict:
    """Binary release: RELEASE line and the published tarball sha512 (no git SHA)."""
    out = {"spark_release": "", "spark_tarball_sha512": ""}
    try:
        with open(os.path.join(spark_home, "RELEASE")) as f:
            out["spark_release"] = f.readline().strip()
        if sha_file:
            with open(sha_file) as f:
                out["spark_tarball_sha512"] = f.read().split()[0]
    except OSError:
        pass
    return out


def collect(
    cfg_hash: str, spark_home: str, plugin_path: str, spark_version: str = "", sha_file: str = ""
) -> dict:
    return {
        "host": platform.node(),
        "cpu": _cpu_model(),
        "arch": platform.machine(),
        "cores": os.cpu_count(),
        "cpus_affinity": len(os.sched_getaffinity(0)),
        "cpus_cgroup_limit": _cgroup_cpus(),
        "spark_version": spark_version,
        "spark_home": spark_home,
        "spark_sha": _git(spark_home, "rev-parse", "HEAD"),  # empty for a binary release
        "spark_branch": _git(spark_home, "branch", "--show-current"),
        **_release(spark_home, sha_file),
        # a git checkout records itself; an exported tarball gets it from the environment
        "plugin_sha": _git(plugin_path, "rev-parse", "HEAD") or os.environ.get("AIBENCH_PLUGIN_SHA", ""),
        "plugin_dirty": bool(_git(plugin_path, "status", "--porcelain")),
        "python": sys.version.split()[0],
        "java": _java_version(),
        "config_hash": cfg_hash,
        # set by a job script when not running on a workstation
        "infra": os.environ.get("AIBENCH_INFRA", "local"),
        "image": os.environ.get("AIBENCH_IMAGE", ""),
        "framework_sha": os.environ.get("AIBENCH_FRAMEWORK_SHA", "")
        or _git(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rev-parse", "HEAD"),
        "mem_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1),
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
