# Quick Reference

One-page cheat sheet for common podcast_scraper commands.

---

## Setup

```bash

# Initial setup

git clone https://github.com/chipi/podcast_scraper.git && cd podcast_scraper
python3 -m venv .venv && source .venv/bin/activate
make init                    # Install all dependencies (auto-uses wheels/spacy if *.whl present)
# Slow ML downloads once: make download-spacy-wheels  →  then make init picks it up

# ML model preloading (for tests)

make preload-ml-models       # Download Whisper, spaCy, transformers models

# Cache management

make backup-cache            # Backup .cache directory (saves to ~/podcast_scraper_cache_backups/)
make restore-cache           # Restore cache from backup (interactive)
make backup-cache-list       # List available backups
```

**Polyglot repo:** Python and `Makefile` at the root; Workbench UI under `web/workbench/`
(npm). See [Polyglot repository guide](POLYGLOT_REPO_GUIDE.md) for env file locations and viewer
commands.

**Twelve-factor style config:** Prefer **environment variables** for secrets and deploy-specific
values; use **YAML/JSON** for shared defaults. See [Configuration API — Twelve-factor alignment](../api/CONFIGURATION.md#twelve-factor-app-alignment-config).

---

## Pipeline run (profile + operator + feeds)

```bash
python -m podcast_scraper.cli \
  --profile cloud_balanced \
  --config config/examples/config.example.yaml \
  --feeds-spec config/examples/feeds.spec.example.yaml
```

Copy the two example files and edit them for your corpus: the config file sets `output_dir` and overrides, and the feeds spec lists your feeds. Replace the example feed URLs first.

Details: [Installation guide — A typical run](INSTALLATION_GUIDE.md#typical-run-profile-operator-config--feed-list), [CLI.md — Quick Start](../api/CLI.md#quick-start), [CONFIGURATION.md — Multi-feed compose](../api/CONFIGURATION.md#multi-feed-compose).

---

## Diagnostic Commands (Issue #379)

```bash
# Run diagnostic checks
python -m podcast_scraper.cli doctor

# Include network connectivity check
python -m podcast_scraper.cli doctor --check-network

# LLM pricing YAML: show path, metadata, staleness (see docs/api/CLI.md)
python -m podcast_scraper.cli pricing-assumptions
make check-pricing-assumptions
```

## Daily Development

```bash

# Before coding

source .venv/bin/activate

# After making changes

make format                  # Auto-format code (black + isort)
make lint                    # Check style (flake8)
make type                    # Type check (mypy)
make quality                 # Code quality (complexity, docstrings, dead code, spelling)

# Before committing

make gates-changed           # Gates for what changed vs origin/main (STAGED=1: staged files); includes the change-record check; ends GATES: PASS|FAIL
make ci-fast                 # Fast CI gate (~6-10 min, default before push)
make ci                      # Full CI suite (+ Playwright, coverage enforce)
make ci-local                # this repository's Python suites as CI runs them (SUITES=unit|integration|e2e|all); ends CI-LOCAL: PASS|FAIL
```

---

## Testing

| Command | What it does | Time |
| ------- | ------------ | ---- |
| `make test-unit` | Unit tests (parallel, network blocked) | ~30s |
| `make test-integration` | Integration tests (serial) | ~2min |
| `make test-e2e` | E2E tests (serial, real ML) | ~5min |
| `make test-fast` | Critical path only | ~1min |
| `make test` | All tests | ~8min |
| `make test-nightly` | Nightly tests (production models) | ~4hrs |
| `make test-ui` | Vitest unit tests for `web/workbench` TS utils (no browser) | ~1s |
| `make test-ui-e2e` | Playwright E2E for `web/workbench` (Chrome; installs browsers) | ~1–3 min |
| `make test-acceptance-fixtures-fast` | Full-pipeline acceptance **fast matrix** + E2E fixtures (materializes **`MAIN_ACCEPTANCE_CONFIG.yaml`** rows) | slow (CI-scale) |

Full-pipeline acceptance presets: **`make test-acceptance CONFIGS="…"`** or **`FROM_FAST_STEMS=1`** **`USE_FIXTURES=1`** — see [Testing Guide — E2E Acceptance Tests](TESTING_GUIDE.md#e2e-acceptance-tests) and **`scripts/acceptance/README.md`**.

```bash

# Run specific test file

pytest tests/unit/test_config.py -v

# Run specific test

pytest tests/unit/test_config.py::test_config_validation -v

# Run with output visible

pytest tests/ -v --no-header

# Debug failing test

pytest tests/path/to/test.py -x -v --tb=short
```

---

## Documentation

```bash
make docs                    # Build docs site
make fix-md                  # Auto-fix markdown issues
make lint-markdown           # Check markdown style

# Local preview

mkdocs serve                 # http://localhost:8000 (docs site; same default port as `podcast serve` — use `-a 127.0.0.1:8001` for one of them if both run)
```

---

## CI workflows

| Doc | Use when |
| --- | --- |
| [CI/CD Overview](../ci/OVERVIEW.md) | Workflow file names and triggers |

---

## Workbench (RFC-062)

| Command | What it does |
| ------- | ------------ |
| `make serve SERVE_OUTPUT_DIR=…` | FastAPI + Vite dev (API **8000**, UI **5173**) |
| `make serve-api SERVE_OUTPUT_DIR=…` | API only on **8000** |
| `make serve-ui` | Vite only on **5173** (proxies `/api` → 8000) |
| `make test-ui` | Vitest unit tests for TS utils (fast, no browser) |
| `make test-ui-e2e` | Playwright tests (Chrome; Vite on **5174** inside config) |

**Prerequisites:** `pip install -e ".[dev]"`; once per clone, `cd web/workbench && npm install && npm run build` to serve the built SPA from `serve`.

**Docs:**
[Server Guide](SERVER_GUIDE.md) (`/api/*`, **`/docs`**)
· [web/workbench/README.md](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md)
· [Development Guide](DEVELOPMENT_GUIDE.md#gi-kg-browser-viewer-local-prototype)

---

## Provider Selection

| Need | Guide |
| ---- | ----- |
| Per-provider specs, benchmarks, magic quadrant | [Provider Deep Dives](PROVIDER_DEEP_DIVES.md) |
| Implement a new provider | [Provider Implementation](PROVIDER_IMPLEMENTATION_GUIDE.md) |
| Quick provider config | [Provider Configuration](PROVIDER_CONFIGURATION_QUICK_REFERENCE.md) |
| Ollama setup | [Ollama Provider Guide](OLLAMA_PROVIDER_GUIDE.md) |

---

## Evaluation and Profiles

The experiment, run-promote, profile-freeze and profile-diff commands are retired
from this repository ([#2134](https://github.com/chipi/podcast_scraper/issues/2134)).
The deployment profiles you pass with `--profile` are described in
[Pipeline profiles](https://github.com/chipi/podcast_scraper/blob/main/config/profiles/README.md).

---

## CLI Usage

```bash

# Basic transcript download

python3 -m podcast_scraper.cli https://example.com/feed.xml

# With Whisper transcription

python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --transcribe-missing --whisper-model base

# Full processing

python3 -m podcast_scraper.cli https://example.com/feed.xml \
  --transcribe-missing \
  --generate-metadata \
  --generate-summaries \
  --output-dir ./output

# From config file

python3 -m podcast_scraper.cli --config config.yaml
```

---

## Git Workflow

```bash

# Create feature branch

git checkout -b feature/my-feature

# Make changes, then:

make format && make gates-changed && make ci-fast  # Format, check what changed, then the default gate

# Commit

git add <specific-files>
git commit -m "feat: add my feature"

# Push and create PR

git push -u origin feature/my-feature
```

---

## Debugging

```bash

# Enable debug logging

export LOG_LEVEL=DEBUG

# Check test coverage

make test-unit
open htmlcov/index.html

# Check for linting issues

make lint 2>&1 | head -50

# Validate config file

python -c "import yaml; yaml.safe_load(open('config.yaml'))"
```

---

## Grounded Insights

Grounded insights are key takeaways linked to verbatim quotes (evidence). The GI stage comes from an installed extension: without one, `generate_gi: true` writes nothing. When the extension is installed and GI is enabled:

- **Config**: `generate_gi: true`; optional evidence stack: `embedding_model`, `extractive_qa_model`, `nli_model` (and `*_device`).
- **Output**: One `gi.json` per episode (co-located with transcript/summary) on a file corpus; a corpus served from rows holds the insights as rows instead.
- **CLI**: with an [installed extension](INSTALLATION_GUIDE.md#extensions-and-a-public-only-install), `gi inspect`, `gi show-insight`, `gi explore` (see Grounded Insights Guide). A public-only install answers "no command named 'gi'".
- **Browser viewer (v2):** `python -m podcast_scraper.cli serve --output-dir …` with built `web/workbench/dist/` — or `make serve` for dev ([Development Guide](DEVELOPMENT_GUIDE.md#gi-kg-browser-viewer-local-prototype)).

See the [GIL Ontology](../architecture/gi/ontology.md).

---

## Corpus

```bash
make upgrade-status   CORPUS_DIR=<corpus>   # pending migrations (exit 2 if pending)
make upgrade-check    CORPUS_DIR=<corpus>   # same, as JSON
make upgrade-dry-run  CORPUS_DIR=<corpus>   # preview, write nothing
make upgrade-corpus   CORPUS_DIR=<corpus>   # apply (non-interactive)
make upgrade-verify   CORPUS_DIR=<corpus>   # verify applied migrations
python -m podcast_scraper.cli db check-corpus      # rows corpus: every SQL invariant, exit 0 only if all pass
make index-two-tier CORPUS_DIR=<corpus>     # build the search index from the corpus rows
```

**See:** [Corpus Upgrade](CORPUS_UPGRADE.md), [Corpus Change Method](CORPUS_CHANGE_METHOD.md)

---

## Key Files

| File | Purpose |
| ---- | ------- |
| `pyproject.toml` | Dependencies, pytest config |
| `Makefile` | Development commands |
| `.pre-commit-config.yaml` | Pre-commit hooks |
| `tests/conftest.py` | Shared test fixtures |
| `.markdownlint.json` | Markdown linting rules |

---

## Key Directories

| Directory | Purpose |
| --------- | ------- |
| `src/podcast_scraper/` | Main source code |
| `tests/unit/` | Unit tests |
| `tests/integration/` | Integration tests |
| `tests/e2e/` | End-to-end tests |
| `docs/` | Documentation |
| `config/examples/` | Config examples |

---

## Common Issues

| Issue | Fix |
| ----- | --- |
| spaCy wheels re-download often | `make download-spacy-wheels` then `export PIP_FIND_LINKS="$(pwd)/wheels/spacy"` (see [Dependencies Guide](DEPENDENCIES_GUIDE.md#optional-local-wheel-cache-for-spacy-models)) |
| Tests skip "model not cached" | `make preload-ml-models` |
| Import errors | `pip install -e ".[dev,ml,llm]"` |
| Whisper fails | `brew install ffmpeg` |
| `make visualize` / dependency graphs fail | `brew install graphviz` (macOS) or `apt install graphviz` (Linux) |
| CI fails locally | `make ci` |

**See:** [Troubleshooting Guide](TROUBLESHOOTING.md)

---

## Docker

```bash
# Build variants
make docker-build-llm      # LLM-only variant (cloud SDKs, CPU torch, LanceDB)
make docker-build          # ML-enabled variant (~1-3GB)
make docker-build-fast     # ML variant, no model preloading

# Test both variants
make docker-test

# Run container
docker run -v ./config.yaml:/app/config.yaml \
           -v ./output:/app/output \
           podcast-scraper:latest

# Docker Compose (recommended end-to-end stack: viewer + API + on-demand pipeline)
make stack-test-build      # build api + viewer + pipeline (ml) images
make stack-test-up         # bring up the stack on http://127.0.0.1:8090
make stack-test-seed       # seed the corpus volume (default ml variant)
make stack-test-down       # tear down (STACK_TEST_DOWN_VOLUMES=1 also drops the corpus)
make stack-test-reap       # after any stack-test work: tear down and kill this repo's orphan build/Playwright processes
```

On **`main`**, GitHub Actions runs **`stack-test.yml`** against the same topology ([ADR-085](../adr/ADR-085-ephemeral-stack-test-integration-gate.md)). A deployment uses the same compose stack with its own overlays.

**See:** [Docker Compose Guide](DOCKER_COMPOSE_GUIDE.md) (recommended), [Docker Service Guide](DOCKER_SERVICE_GUIDE.md) (single-container), [Docker Variants Guide](DOCKER_VARIANTS_GUIDE.md) (image tiers)

---

## Links

- [Development Guide](DEVELOPMENT_GUIDE.md) - Full development workflow
- [Testing Guide](TESTING_GUIDE.md) - Detailed test information
- [Provider Deep Dives](PROVIDER_DEEP_DIVES.md) - Per-provider benchmarks
- [Docker Service Guide](DOCKER_SERVICE_GUIDE.md) - Docker usage and deployment
- [Docker Variants Guide](DOCKER_VARIANTS_GUIDE.md) - LLM-only vs ML-enabled
- [CLI Reference](../api/CLI.md) - All CLI options
- [Configuration](../api/CONFIGURATION.md) - Config file options
