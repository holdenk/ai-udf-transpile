# Official Apache Spark image plus CPython 3.13 and the benchmark's Python dependencies.
# No plugin or harness code is baked in: mount or copy the repo and run `python -m aibench` from bench/.
#
#   docker build -t aibench:local bench/docker
#   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v /etc/passwd:/etc/passwd:ro \
#       -v /etc/group:/etc/group:ro -v "$PWD":/work -w /work/bench aibench:local \
#       python -m aibench run -c configs/smoke.toml
# (--user lets the container write results into the checkout; Spark needs the passwd entry for that uid.)
FROM apache/spark:4.3.0-scala2.13-java21-python3-ubuntu

USER root
# uv fetches a standalone CPython 3.13 for the image's architecture (amd64 or arm64)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
RUN uv venv --python 3.13 /opt/venv \
 && uv pip install --python /opt/venv/bin/python pyarrow "pandas<3" numpy hypothesis matplotlib \
 && chmod -R a+rX /opt/uv-python /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    SPARK_HOME=/opt/spark \
    PYSPARK_PYTHON=/opt/venv/bin/python \
    PYSPARK_DRIVER_PYTHON=/opt/venv/bin/python
USER spark
