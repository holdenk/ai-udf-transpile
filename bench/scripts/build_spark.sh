#!/usr/bin/env bash
# Build a Spark binary distribution (.tgz) from a git branch, tag, commit or pull request, to benchmark
# the plugin against an unreleased Spark (set SPARK_HOME to the unpacked result).
#
# Usage: scripts/build_spark.sh REF NAME [OUT_DIR]
#   REF      a branch/tag/commit of the repo, or "pr:<number>" for an Apache Spark pull request
#   NAME     distribution name suffix, e.g. pr59724 -> spark-<version>-bin-pr59724.tgz
#   OUT_DIR  where the .tgz and its .sha512 are copied (default: ./spark-builds)
# Env: SPARK_REPO (default https://github.com/apache/spark.git), MAVEN_OPTS (a sane default is set),
#      BUILD_THREADS (default 4), PYTHON (default python3).
# Needs: git, a JDK, and a Python with `venv` (a clean venv supplies setuptools for the --pip step).
set -euo pipefail
REF=$1; NAME=$2; OUT=${3:-$PWD/spark-builds}
REPO=${SPARK_REPO:-https://github.com/apache/spark.git}
PY=${PYTHON:-python3}
WORK=$(mktemp -d)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)  # absolute: the build cd's away
exec > >(tee -a "$WORK/build.log") 2>&1

git init -q "$WORK/src" && cd "$WORK/src"
if [[ $REF == pr:* ]]; then
  git fetch -q --depth 1 "$REPO" "pull/${REF#pr:}/head"
else
  git fetch -q --depth 1 "$REPO" "$REF"
fi
git checkout -q FETCH_HEAD
echo "building $(git rev-parse HEAD) as $NAME"

# make-distribution's --pip step runs `python setup.py sdist`: it needs setuptools on PATH
"$PY" -m venv "$WORK/py" && "$WORK/py/bin/pip" -q install setuptools wheel
export PATH=$WORK/py/bin:$PATH
# make-distribution also calls `zip -d <jar> <member>...`; stand in for it when zip is not installed
if ! command -v zip >/dev/null; then
  cat > "$WORK/py/bin/zip" <<'PYZIP'
#!/usr/bin/env python
import os, shutil, sys, tempfile, zipfile
args = sys.argv[1:]
if not args or args[0] != "-d":
    sys.exit("zip shim supports only: zip -d archive member...")
archive, members = args[1], set(args[2:])
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(archive)))
os.close(fd)
with zipfile.ZipFile(archive) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
    for item in src.infolist():
        if item.filename not in members:
            dst.writestr(item, src.read(item.filename))
shutil.move(tmp, archive)
PYZIP
  chmod +x "$WORK/py/bin/zip"
fi
export MAVEN_OPTS=${MAVEN_OPTS:--Xss128m -Xmx8g -XX:ReservedCodeCacheSize=1g}

./dev/make-distribution.sh --name "$NAME" --pip --tgz -Phadoop-3 -T "${BUILD_THREADS:-4}"
for f in spark-*-bin-"$NAME".tgz; do
  sha512sum "$f" > "$f.sha512"
  cp "$f" "$f.sha512" "$OUT/"
  echo "built $OUT/$f"
done
cp "$WORK/build.log" "$OUT/build-$NAME.log"
