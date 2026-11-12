# Image that runs LLM-generated code (see app/executor/docker_runner.py).
#
# Build:  docker build -f docker/sandbox.Dockerfile -t ai-analyst-sandbox:latest .
#
# Deliberately minimal: only the data libraries the code may use. The harness
# script is NOT baked in; it is mounted read-only at run time, so changing
# harness.py doesn't require rebuilding the image.
FROM python:3.13-slim

COPY docker/requirements-sandbox.txt /tmp/requirements-sandbox.txt
RUN pip install --no-cache-dir -r /tmp/requirements-sandbox.txt \
    && rm /tmp/requirements-sandbox.txt

# One thread per numeric library: predictable CPU use inside the CPU quota.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

# Run as the unprivileged "nobody" user (also enforced with --user at run time).
USER 65534:65534
WORKDIR /job
