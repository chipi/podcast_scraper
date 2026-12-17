# GitHub #659: FastAPI viewer API (no bundled SPA — Nginx serves static + proxies /api/*).
#
# Preflight: the HTTP stack alone is not enough for ``create_app`` (routers import LanceDB / embeddings).
# This image hand-installs the FastAPI/uvicorn/prometheus/apscheduler server-runtime pins (kept
# in sync with the same pins in ``[dev]`` in pyproject.toml — they MUST match; they drifted to a
# wrong prometheus major once, #1019) plus ``.[search]`` (CPU torch, lancedb, sentence-transformers)
# and ``.[sentry]`` (this image inits Sentry; the SDK is an opt-in o11y extension, not a base dep).
# Installed directly rather than via ``.[dev]`` to avoid pytest/black in production, and without the
# full ``.[ml]`` stack (Whisper/spaCy/llama-cpp). See docs/guides/DOCKER_SERVICE_GUIDE.md.
#
# Build from repository root: docker build -f docker/api/Dockerfile .

# syntax=docker/dockerfile:1

FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PODCAST_STACK_OUTPUT_DIR=/app/output

# Cap native math thread pools to 1. The digest route fans out up to 8 concurrent
# semantic searches (server/routes/corpus_digest.py), each running a torch/BERT
# query embedding AND a LanceDB hybrid search whose score-normalize calls native
# pyarrow.compute. With the default (each pool sizes to the full CPU count) the
# 8 workers oversubscribe torch/OpenMP + BLAS + pyarrow's C++ pool and the native
# layers race — observed as a hard SIGSEGV in pyarrow.compute while torch runs in
# a sibling thread (stack-test, api container). Request-level parallelism (the 8
# workers) is retained; only per-thread native oversubscription is removed. These
# MUST be set as env before import — the pools initialise at import time, so a
# runtime set_num_threads() call is too late. Heavy pipeline ML is unaffected: it
# runs in separate containers via PODCAST_PIPELINE_EXEC_MODE=docker, not in-process.
ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# Pull latest Debian security patches on top of whatever the base image
# was built with. Closes the lag between python:3.12-slim-bookworm's last
# rebuild and the latest Debian advisories. Won't fix CVEs Debian hasn't
# patched yet (those are dismissed separately via reachability analysis;
# see docs/ci/CODEQL_DISMISSALS.md Type 2). Adds ~30s on cold builds.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends curl util-linux \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Docker CLI + Compose v2 for ``PODCAST_PIPELINE_EXEC_MODE=docker`` (mount ``/var/run/docker.sock`` at runtime).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gnupg \
    && install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
    && chmod a+r /etc/apt/keyrings/docker.asc \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian bookworm stable" > /etc/apt/sources.list.d/docker.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends docker-ce-cli docker-compose-plugin \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip \
    && pip install 'torch<2.16' --index-url https://download.pytorch.org/whl/cpu \
    && pip install \
         "fastapi>=0.141.1,<0.142.0" \
         "uvicorn[standard]>=0.48.0,<1.0.0" \
         "prometheus-fastapi-instrumentator>=8.0.1,<9.0.0" \
         "apscheduler>=3.11.2,<4.0.0" \
         "mcp>=1.2.0,<2.0.0" \
         ".[search,sentry]" "numpy>=1.24.0" \
    && pip install --force-reinstall --no-deps 'torch<2.16' --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-deps . \
    && python -c "from podcast_scraper.server.app import create_app; print('create_app import ok')" \
    && python -c "import mcp.server.fastmcp; print('mcp sdk import ok')"

# OTEL distributed tracing (ADR-119 "traces" signal). ``opentelemetry-instrument``
# (see CMD) auto-wraps the process; ``opentelemetry-bootstrap -a install`` adds the
# per-library instrumentations (fastapi, requests, …). Runtime no-op unless
# OTEL_TRACES_EXPORTER=otlp + an OTLP endpoint are set (see compose env) — so this
# is inert in stack-test / local runs that don't point at VictoriaTraces.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install ".[otel]" \
    && opentelemetry-bootstrap -a install

# Make the "inert unless configured" claim above ACTUALLY TRUE.
#
# With OTEL_TRACES_EXPORTER unset, opentelemetry-distro does not fall back to a no-op — it
# defaults to `otlp`, which resolves to the *gRPC* exporter. We declare only
# `opentelemetry-exporter-otlp-proto-http`, so every container start raised
#   RuntimeError: Requested component 'otlp_proto_grpc' not found in entry point
#   'opentelemetry_traces_exporter'
# from the auto-instrumentation configurator, twice, before the app came up. Compose hid this
# because every compose service sets `OTEL_TRACES_EXPORTER: ${OTEL_TRACES_EXPORTER:-none}`; the
# bare `docker run` in `app-e2e-api-up` sets no OTEL vars, so the e2e API ate the traceback and
# a slower, noisier startup on every boot.
#
# All THREE signals need it, not just traces: metrics and logs default to `otlp` the same way,
# and setting only OTEL_TRACES_EXPORTER left `opentelemetry_metrics_exporter` still raising.
# `compose/docker-compose.stack.yml` already pins all three to `none` unconditionally, which is
# the intent this image should have carried on its own. Note the prod deployment's overlay
# overrides only TRACES (to `otlp`), so before this, prod inherited the broken gRPC default for
# metrics too.
#
# Compose still overrides these, so this only changes the UNCONFIGURED default — from "crash the
# configurator" to what the comment above always said it was.
ENV OTEL_TRACES_EXPORTER=none \
    OTEL_METRICS_EXPORTER=none \
    OTEL_LOGS_EXPORTER=none

# Preload the sentence-transformers embedding model used by ``GET
# /api/search``. The endpoint calls ``embedding_loader.encode(...,
# allow_download=False)`` so the model MUST be cached on disk before
# runtime — otherwise queries fail with ``embed_failed`` even though
# the LanceDB index is present. ``HF_HOME`` is shared across users via
# ``/opt/podcast_hf``; the entrypoint chowns it for the runtime user.
ENV HF_HOME=/opt/podcast_hf
# Baked AT THE PINNED REVISION the code loads (``get_pinned_revision_for_model``): with the Hub
# offline below, a snapshot that is not the pinned one cannot be found. MiniLM (search) is the
# only HF model the api container loads: pipeline jobs and their enrichers run in the
# pipeline-llm image, which bakes its own (docker/pipeline/Dockerfile).
RUN mkdir -p "$HF_HOME" \
    && python -c "from sentence_transformers import SentenceTransformer; \
from podcast_scraper.config_constants import get_pinned_revision_for_model as pin; \
m = 'sentence-transformers/all-MiniLM-L6-v2'; SentenceTransformer(m, revision=pin(m))"
# ...and from here on the container never asks the Hub for it. A model that is NOT baked fails
# loudly at load instead of being fetched behind our back -- bake it above.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Ship packaged pipeline profiles so the operator-config endpoint can
# enumerate them via ``GET /api/operator-config``. Profiles live
# outside the Python package (``config/profiles/``) so they can't ride
# along in the wheel — copy them into the working dir at the cwd-
# relative path the resolver checks first
# (``server.profile_presets._profile_directories``).
COPY config/profiles/ ./config/profiles/

# Ship the packaged ``viewer_operator.example.yaml`` so the operator-config
# auto-seed can populate ``viewer_operator.yaml`` on a fresh corpus. Same
# story as profiles — the file lives under ``config/examples/`` (outside
# the Python package), so it can't ride along in the wheel.
COPY config/examples/ ./config/examples/

# Ship the search backend/serving config so hybrid retrieval (RFC-090 Phase 2) is
# togglable in the container via ``serving.hybrid_enabled`` — it lives outside the
# wheel like the profiles above, and ``search.hybrid_search`` reads it at this
# cwd-relative path (or via the PODCAST_SEARCH_CONFIG / PODCAST_HYBRID_SEARCH envs).
COPY config/search.yaml ./config/search.yaml

COPY docker/api/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
# ADR-115 (not in this repository) C1: secret shim wraps the entrypoint — exports /run/secrets/* file
# mounts as env, then execs the real entrypoint. Tolerant of an absent secrets
# dir, so this is non-breaking pre-cutover.
COPY docker/secrets-shim.sh /secrets-shim.sh
RUN chmod +x /secrets-shim.sh
ENV WRAPPED_ENTRYPOINT=/entrypoint.sh

# #666 review item #5: run as a non-root user, consistent with
# ``docker/pipeline/Dockerfile``. The entrypoint chowns ``/app/output``
# so the user can write corpus artifacts and LanceDB lock files on a
# fresh named volume (root-owned on first mount). When
# ``PODCAST_PIPELINE_EXEC_MODE=docker`` is enabled, the entrypoint also
# adds ``podcast`` to the group that owns the host-mounted
# ``/var/run/docker.sock`` so ``docker compose`` works without root.
ARG PODCAST_UID=1000
ARG PODCAST_GID=1000
RUN groupadd -g "${PODCAST_GID}" podcast \
    && useradd -u "${PODCAST_UID}" -g "${PODCAST_GID}" -m -s /bin/bash podcast \
    && mkdir -p /app/output \
    && chown -R podcast:podcast /app

# What this image is, readable by the running process (``podcast_scraper.build_info`` serves it on
# ``GET /api/version``). Last, so a new commit rebuilds only this layer.
ARG GIT_SHA=""
ARG BUILD_TIME=""
RUN python -c "import datetime, json, os; from podcast_scraper import __version__; \
json.dump({'component': 'api', 'version': __version__, 'git_sha': os.environ.get('GIT_SHA') or None, \
'built_at': os.environ.get('BUILD_TIME') or datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}, \
open('/app/VERSION.json', 'w'), indent=2)"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:8000/api/health" >/dev/null || exit 1

ENTRYPOINT ["/secrets-shim.sh"]
# Default to per-corpus operator-config mode (the API writes
# ``<corpus>/viewer_operator.yaml`` for each corpus root, no static
# ``--config-file``). Operators that want single-config mode can
# override the CMD to add ``--config-file <path>`` and bind-mount their
# YAML on top.
# Wrapped in ``opentelemetry-instrument`` — auto-instruments FastAPI/HTTP spans and
# exports OTLP when OTEL_TRACES_EXPORTER=otlp (else a no-op passthrough).
CMD ["opentelemetry-instrument", \
     "python", "-m", "podcast_scraper.cli", "serve", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--no-static", \
     "--output-dir", "/app/output", \
     "--enable-feeds-api", \
     "--enable-operator-config-api", \
     "--enable-jobs-api"]
