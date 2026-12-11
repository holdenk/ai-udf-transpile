#!/usr/bin/env bash
# Run one config against a throwaway standalone master + worker on this machine.
# The worker offers exactly executors x executor_cores cores and memory from the config.
#
# Usage: scripts/run_standalone.sh CONFIG.toml [extra `aibench run` args, e.g. --set data.rows=2000000]
# Needs: SPARK_HOME, and python (3.13) on PATH or in $PYTHON.
set -u -o pipefail
CFG=$1; shift
PY=${PYTHON:-python}
: "${SPARK_HOME:?set SPARK_HOME to a Spark binary release or build}"
CFG=$(realpath "$CFG") || exit 2  # before the cd below
cd "$(dirname "$0")/.."

read -r mode cores mem < <("$PY" -m aibench standalone-args -c "$CFG" "$@")
[ "$mode" = standalone ] || { echo "$CFG is not a standalone config (spark.master)" >&2; exit 2; }

WORK=$(mktemp -d)
export SPARK_LOCAL_IP=127.0.0.1 SPARK_MASTER_HOST=127.0.0.1 SPARK_MASTER_PORT=7077
export SPARK_LOG_DIR=$WORK/logs SPARK_PID_DIR=$WORK/pids SPARK_WORKER_DIR=$WORK/work
mkdir -p "$SPARK_LOG_DIR" "$SPARK_PID_DIR" "$SPARK_WORKER_DIR"
stop() { "$SPARK_HOME/sbin/stop-worker.sh"; "$SPARK_HOME/sbin/stop-master.sh"; }
trap stop EXIT
"$SPARK_HOME/sbin/start-master.sh" -h 127.0.0.1 -p 7077
"$SPARK_HOME/sbin/start-worker.sh" -c "$cores" -m "$mem" spark://127.0.0.1:7077
sleep 8
echo "standalone up: worker cores=$cores memory=$mem (logs: $SPARK_LOG_DIR)"
"$PY" -m aibench run -c "$CFG" "$@"
