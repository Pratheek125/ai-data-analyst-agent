# syntax=docker/dockerfile:1
# Image that runs LLM-generated code (see app/executor/runners.py, DockerRunner).
#
# Build:  docker build -f docker/sandbox.Dockerfile -t ai-analyst-sandbox:latest .
# (docker-compose builds it for you.) Behind a TLS-intercepting proxy, add
#   --secret id=pip_ca,src=/path/to/ca.pem
#
# Deliberately minimal: only the data libraries the code may use. The harness
# script is NOT baked in; it is copied into each run's folder, so changing
# harness.py doesn't require rebuilding the image.
FROM python:3.13-slim

COPY docker/requirements-sandbox.txt /tmp/requirements-sandbox.txt
RUN --mount=type=secret,id=pip_ca,required=false \
    if [ -f /run/secrets/pip_ca ]; then export PIP_CERT=/run/secrets/pip_ca; fi; \
    pip install --no-cache-dir -r /tmp/requirements-sandbox.txt \
    && rm /tmp/requirements-sandbox.txt

# One thread per numeric library: predictable CPU use inside the CPU quota.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

# Run as the unprivileged "nobody" user (also enforced with --user at run time).
USER 65534:65534
WORKDIR /job
