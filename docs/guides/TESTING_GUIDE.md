# Testing Guide

> **Document Structure:**
>
> - **[Testing Strategy](../architecture/TESTING_STRATEGY.md)** - High-level philosophy, test pyramid, decision criteria; **Browser UI E2E (Playwright)** as an additive layer
> - **This document** - Quick reference, test execution commands
> - **[Unit Testing Guide](UNIT_TESTING_GUIDE.md)** - Unit test mocking patterns and isolation
> - **[Integration Testing Guide](INTEGRATION_TESTING_GUIDE.md)** - Integration test mocking guidelines
> - **[RSS and feed ingestion](RSS_GUIDE.md)** - How RSS is fetched and parsed (helps when testing scraping vs transcript download)
> - **[E2E Testing Guide](E2E_TESTING_GUIDE.md)** - E2E server, real ML models, OpenAI mocking; **E2E feeds and server options** (feeds per mode, error injection, URLs); chaos tests (e.g. 404 audio) assert run index records failed episodes; **download vs multi-feed resilience** split ([Download resilience E2E](E2E_TESTING_GUIDE.md#download-resilience-e2e)); **browser E2E** for the GI/KG Vue viewer (`make test-ui-e2e`)
> - **[Critical Path Testing Guide](CRITICAL_PATH_TESTING_GUIDE.md)** - What to test and prioritization

## Quick Reference

| Layer | Speed | Scope | ML/AI | Mocking |
| ------- | ------- | ------- | ------ | --------- |
| **Unit** | < 100ms | Single function | Mocked | All dependencies mocked |
| **Integration** | < 5s | Component interactions | Mocked | External services + ML/AI mocked |
| **E2E** | < 60s | Complete workflow | Real | No mocking (real everything) |
| **Browser UI E2E** | ~1-3 min (suite) | Vue viewer in Chrome (Playwright; Firefox in CI) | N/A | Vite + route/API mocks in specs |

**Unit tests and `pyproject` extras:** `tests/unit/` must **only** depend on **`[dev]`** — never on `[ml]` or `[llm]` (and keep FastAPI route tests out of `tests/unit/` per policy). CI `test-unit` installs `.[dev]` only, so any test requiring a non-`[dev]` extra will be silently skipped and never validated. If a test needs real torch, spaCy, lancedb, etc., move it to `tests/integration/` (where CI installs `.[dev,ml,llm]`). Do **not** use `pytest.importorskip()` in `tests/unit/` to work around missing extras. See [Unit Testing Guide -- Pyproject extras](UNIT_TESTING_GUIDE.md#pyproject-extras-what-unit-tests-may-depend-on) and [Testing Strategy -- Unit tests and optional extras](../architecture/TESTING_STRATEGY.md#unit-tests-and-optional-extras-pyproject).

**Automated policy enforcement:** Two scripts run in `make ci` and `make ci-fast` to
catch testing-policy violations before they reach CI:

| Script | Make target | What it checks |
| ------ | ----------- | -------------- |
| `check_unit_test_imports.py` | `make check-unit-imports` | Library modules import without ML deps at import time |
| `check_test_policy.py` | `make check-test-policy` | 3-tier ML/AI boundary rules (see table below) |

`check_test_policy.py` enforces four rules:

| Rule ID | Scope | Violation |
| ------- | ----- | --------- |
| U1-importorskip | `tests/unit/` | `pytest.importorskip()` -- move to `integration/` or mock |
| U2-available-guard | `tests/unit/` | `*_AVAILABLE` skip guards -- mock ML deps instead of skipping |
| I1-ml-models-marker | `tests/integration/` | `@pytest.mark.ml_models` -- real ML belongs in `tests/e2e/` |
| G1-empty-test-file | all `tests/` | Zero `test_` methods -- delete or add tests |

Run `make check-test-policy` locally after adding or moving tests. Pass `--fix-hint`
for remediation suggestions. Both scripts live in `scripts/tools/`.

### Known gaps neither script catches

Findings from the 2026-08-18 audit, re-verified 2026-09-27. Recorded here because both
cost real time to re-discover.

**Markers that select nothing.** These are declared in `pyproject.toml` and applied to zero
tests, so `pytest -m <name>` silently runs an empty suite instead of erroring — a selector
that looks like it worked:

```text
analysis, app, chaos, data_quality, golden, infrastructure, module_cache,
module_exceptions, module_groq_providers, multi_episode, offline
```

Verified by `git grep -c "pytest.mark.<name>" -- tests/` returning zero files for each.
Either wire one to real tests or drop the declaration; do not leave a selector advertising
a suite that does not exist.

**Tests that cannot fail.** One wraps the call in `try/except`, swallows the exception and
asserts nothing — it passes whether the code works or not:

| Test | Location |
| ---- | -------- |
| `test_pipeline_handles_invalid_config_gracefully` | `tests/e2e/test_pipeline_error_recovery_e2e.py:448` |

Each needs a decision about what it was meant to prove before it can be strengthened —
which is why they are listed rather than deleted.

**`check_doc_structure.py` and IETF RFCs.** The citation checker flags RFC-1918, 7636, 8058,
8252, 8259, 8414, 8707 and 9728 as missing internal RFCs. They are IETF internet standards
cited correctly. Zero real drift — do not re-investigate.

**Decision Tree:**

1. Testing the **Workbench UI** in a real browser (graph, search shell, keyboard, theme)? --> **`make test-ui-e2e`** (Playwright). See [Browser E2E (Workbench](#browser-e2e-workbench) and [Testing Strategy -- Browser UI E2E](../architecture/TESTING_STRATEGY.md#browser-ui-e2e-playwright).
2. Testing a complete **CLI / library / service** workflow? --> **E2E Test** (pytest)
3. Testing component interactions? --> **Integration Test**
4. Testing a single function? --> **Unit Test**

## Running Tests

### Default Commands

```bash

# Unit tests (parallel, network isolated)

make test-unit

# Same dependency set as CI test-unit (.[dev] only) — separate venv, leaves .venv unchanged

make venv-dev-init && make test-unit-dev-venv

# Integration tests (parallel, with reruns)

make test-integration

# E2E tests (parallel, with reruns)

make test-e2e

# All tests

make test
```

### Main's full suites, locally: `make ci-local` {#ci-local}

`make ci-fast` is the standard check before a push: it matches what a pull request runs. A pull
request runs the critical-path subsets of integration and e2e (`test-integration-fast`,
`test-e2e-fast`); the full suites run in GitHub CI only on a push to `main` or a release branch
(the `if:` on the `test-integration` and `test-e2e` jobs in `.github/workflows/python-app.yml`).
That split is by design: fast feedback on the branch, more work on main, which sometimes fails
there. `make ci-local` is the optional, heavier check that runs those three pytest jobs locally,
with CI's commands and flags: to reproduce a failure of main's CI, or before a release PR.

```bash
make ci-local                       # unit, integration, e2e
make ci-local SUITES=integration    # one of unit | integration | e2e | all
```

- **Environment:** this checkout's `.venv` as set up in [CONTRIBUTING](https://github.com/chipi/podcast_scraper/blob/main/CONTRIBUTING.md)
  (`make init`) plus the `search` extra, which is the `.[dev,ml,llm,search]` CI's integration and e2e
  jobs install. No private packages and no pandas: a shared venv that has either passes tests
  CI fails (the core release's `to_pandas()` import, #2485). The script warns when pandas is
  importable, and refuses to run when `.venv`'s Python minor is not the tested tree's
  `.python-version`, which CI's `setup-python` reads.
- **Test database:** this checkout's `postgres:18` from `scripts/tools/test_db.sh`, started when
  `PODCAST_TEST_DATABASE_URL` is unset and removed at the end. The e2e suite runs without it,
  as CI's `test-e2e` job does.
- **Flags:** `-m integration` / `-m "e2e and not nightly"`, `--reruns 2 --reruns-delay 1`,
  `--disable-socket --allow-hosts=127.0.0.1,localhost`, `--cov-fail-under=42` (integration) and
  `37.5` (e2e), and the "at least 50 passed" check CI runs after pytest. The unit suite also runs
  the import check and the KG quality metrics step of CI's `test-unit` job.
- **Workers:** 6 by default (`CI_LOCAL_WORKERS=N`): the machine is shared.
- **Another commit:** `CI_LOCAL_TREE=<worktree>` tests that tree with this checkout's `.venv`
  (the tree's `src/` first on `PYTHONPATH`), for example a detached worktree at an older commit.
- **Result:** one `PASS <suite>` / `FAIL <suite>` line per suite, then `CI-LOCAL: PASS` or
  `CI-LOCAL: FAIL` as the last line, with the exit code to match. Logs:
  `reports/ci-local/<suite>.log`.

What it does not reproduce: CI's unit job installs `.[dev]` only, while `.venv` has the ML extras,
so a unit test that needs an ML extra passes here and fails or skips there (`make venv-dev-init &&
make test-unit-dev-venv` covers that); the private-image integration stack is
not part of it. Tools on the machine change what skips: with `rclone` on PATH (`mise install`) the
two archive offload tests under `tests/integration/archive/` run here and skip in CI, and without
`shellcheck` the shellcheck test in `test_infra_config_validates.py` skips here and runs in CI.
The e2e suite gets `HF_TOKEN` (CI's one e2e secret) from the environment or the checkout's
gitignored `.env`, and nothing else from `.env`. No test under `tests/e2e/` reads it today; it is
passed for parity with CI.

A full run takes about 12 minutes on a shared machine; run it through a detached job (the
`long-job` skill) and watch it.

### Browser E2E (Workbench {#browser-e2e-workbench}

Playwright drives a **real browser** against the Vue SPA. This stack is **orthogonal to pytest**:
specs are not collected by `pytest`, and **`make test` does not run them**. Strategically, it is
documented as an **additive** layer on the test pyramid — see
[Testing Strategy — Browser UI E2E (Playwright)](../architecture/TESTING_STRATEGY.md#browser-ui-e2e-playwright)
and [ADR-066](../adr/ADR-066-playwright-for-ui-e2e-testing.md).

**Where this lives in the repo:** npm commands and `package.json` are under `web/workbench/`;
`make test-ui` / `make test-ui-e2e` run from the root. See
[Polyglot repository guide](POLYGLOT_REPO_GUIDE.md).

**E2E surface map:** the operator viewer's [E2E_SURFACE_MAP.md](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md) lists
the viewer's surfaces, entry paths, and stable selectors. Use them when **debugging** Playwright failures,
manual repros, or **agent-driven** browser tools (same a11y vocabulary as the tests). **Whenever you change viewer UX** (labels,
layout, routes, tokens, a11y names, or E2E flows), update artifacts in this order: **(1)** the
surface map, **(2)** `e2e/*.spec.ts` / `helpers.ts` / `fixtures.ts` and run **`make test-ui-e2e`**,
**(3)** [WORKBENCH_IA.md](../uxs/WORKBENCH_IA.md) if **shell IA** changed, then [UXS-001](../uxs/UXS-001-workbench.md) and/or the relevant [feature UXS](../uxs/index.md) if the **visual** / experience contract changed.
Full checklist: [E2E Testing Guide — When you change viewer UX](E2E_TESTING_GUIDE.md#when-you-change-viewer-ux-required-workflow)
([GitHub #509](https://github.com/chipi/podcast_scraper/issues/509)). Agent-browser loop:
[Agent-Browser Closed Loop Guide](AGENT_BROWSER_LOOP_GUIDE.md).

#### How it fits next to pytest

| Concern | Tool | Location |
| -------- | ---- | -------- |
| Viewer **TS utility logic** (parsing, merge, metrics, formatting) | **Vitest** | `web/workbench/src/utils/*.test.ts` |
| Viewer **HTTP API** (`/api/*`) -- pure logic helpers | pytest **unit** tests (no FastAPI needed) | `tests/unit/podcast_scraper/server/` (catalog, index staleness, pathutil) |
| Viewer **HTTP API** — wired app + real files | pytest **integration** | `tests/integration/server/` (`test_server_api.py`, `test_viewer_corpus_library.py`, `test_index_rebuild.py`, …) |
| Viewer **UI** (render, click, keyboard, graph container) | **Playwright** | `web/workbench/e2e/*.spec.ts` |
| Full **pipeline** / CLI / providers | pytest **E2E** | `tests/e2e/` |

#### Commands

```bash
make test-ui          # Vitest unit tests (fast, no browser)
make test-ui-e2e      # Playwright browser E2E (Chrome; CI runs Firefox)
```

**`make test-ui`** runs `npm run test:coverage` (Vitest with a coverage gate, #914) in `web/workbench`. Tests cover pure
TypeScript logic: artifact parsing, GI+KG merge, bridge-aware dedupe where implemented, metrics,
formatting, colors, visual groups,
and search-focus mapping. No browser or DOM required — runs in ~150 ms.

**`make test-ui-e2e`** runs `npm install` in `web/workbench`, installs the **Chromium** browser
for Playwright (the suite runs Chrome locally and Firefox under `CI`), and runs `npm run test:e2e`. Playwright’s **`webServer`** starts **Vite** on
**127.0.0.1:5174** so it does not collide with `npm run dev` on **5173**.

**What CI proves vs full stack:** That setup exercises the **Vue UI** in a real browser with
**Vite**; many specs **mock** `fetch` or rely on **offline** fixtures so the job stays fast.
It does **not** prove **`python -m podcast_scraper.cli serve`** (FastAPI + mounted **`dist/`** +
live **`/api/*`** on corpus files). Use **`serve`** / **`make serve`** for manual smoke of the
combined server, and **`tests/integration/server/`** (e.g. **`test_server_api.py`**) for pytest
coverage of a wired `create_app` and temp corpus.

For interactive debugging: `cd web/workbench && npx playwright test --ui` (see
[viewer README](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md)).

#### CI

GitHub Actions jobs:

- **`viewer-unit`** — runs `npm run test:coverage` (Vitest + coverage gate, #914; thresholds in `vite.config.ts`).
- **`viewer-e2e`** — runs `npm run test:e2e` (Playwright + Firefox, which the config selects under `CI`) after the pytest E2E job
  that applies to the event (**`test-e2e-fast`** on PRs, **`test-e2e`** on push to
  `main` / `release/*`). **`coverage-unified`** waits on **`viewer-e2e`** so the merge report
  runs only after browser E2E has passed.

Both viewer jobs are in `.github/workflows/python-app.yml`. Touching `web/workbench/` in a
PR should include green runs for both (see
[CONTRIBUTING.md](https://github.com/chipi/podcast_scraper/blob/main/CONTRIBUTING.md)).

### GIL, KG, CIL, and semantic search validation {#gil-kg-cil-and-semantic-search-validation}

Use this table when you change **GIL**, **KG**, **`bridge.json`**, **CIL HTTP**, **LanceDB
indexing**, or **search response shape**.

| Change area | Suggested checks |
| ----------- | ---------------- |
| GIL pipeline, `gi.json`, `gi` CLI | `make test-unit -k gi` (or scoped paths), `tests/e2e/test_gi_kg_cli_subprocess_e2e.py` (`gi validate` smoke); see [Testing Strategy — GIL Testing](../architecture/TESTING_STRATEGY.md#gil-testing-implemented--prd-017) |
| KG pipeline, `kg` CLI | `tests/unit/kg/`, `tests/e2e/test_gi_kg_cli_subprocess_e2e.py` (`kg validate` / `kg inspect`) |
| CIL query helpers | `tests/integration/server/test_cil_queries.py` |
| Transcript search | `tests/integration/server/test_viewer_search.py` |
| Viewer merge / bridge TS | `make test-ui`; UX changes also `make test-ui-e2e` + [E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md) |

**Corpus-level gate (indexed run only):** `make verify-gil-offsets-strict` runs
`verify-gil-chunk-offsets` with **`--strict`** and **`--min-overlap-rate 0.95`** (override
**`GIL_OFFSET_VERIFY_DIR`**). Use after acceptance or nightly jobs that produce
**`search/metadata.json`** + GI quotes, not as a substitute for pytest on every PR without
such a tree.

**Nightly** (`.github/workflows/nightly.yml`): **`nightly-viewer-unit`** and
**`nightly-viewer-e2e`** run the same Vitest / Playwright commands on every scheduled or
`workflow_dispatch` run (no path filters). Vitest sits in the post–lint+build segment with
**`nightly-test-unit`**; Playwright runs after **`nightly-test-e2e`** completes successfully.

#### Writing and extending tests

- **Vitest specs:** `web/workbench/src/utils/*.test.ts` — co-located with source.
  Add a `.test.ts` file next to any new utility. Config: `vite.config.ts` `test` block.
- **Playwright specs:** `web/workbench/e2e/*.spec.ts` (e.g. offline graph, search mocks,
  dashboard, theme).
- **Playwright config:** `web/workbench/playwright.config.ts` (`testDir: ./e2e`,
  **Desktop Chrome** locally and **Desktop Firefox** under `CI`, `baseURL` / `webServer` on **5174**).
- **Shared helpers:** `e2e/fixtures.ts`, `e2e/helpers.ts`.

More detail: [E2E Testing Guide — Browser E2E (Playwright)](E2E_TESTING_GUIDE.md#browser-e2e-playwright),
[web/workbench/README.md](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md)
(section **Browser E2E (M7)**).

## Fast Variants (Critical Path Only)

```bash
make test-fast              # Unit + critical path integration + e2e
make test-integration-fast  # Critical path integration tests
make test-e2e-fast          # Critical path E2E tests
```

### Sequential (For Debugging)

For debugging test failures, run tests sequentially using pytest directly:

```bash

# Run all tests sequentially

pytest tests/ -n 0

# Run unit tests sequentially

pytest tests/unit/ -n 0

# Run integration tests sequentially

pytest tests/integration/ -n 0

# Run E2E tests sequentially

pytest tests/e2e/ -n 0
```

## Specific Tests

```bash

# Run specific test file

pytest tests/unit/podcast_scraper/test_config.py -v

# Run with marker

pytest tests/integration/ -m "integration and critical_path" -v

# Run with coverage

pytest tests/unit/ --cov=podcast_scraper --cov-report=term-missing
```

## Test Markers

| Marker | Purpose |
| -------- | --------- |
| `@pytest.mark.unit` | Unit tests |
| `@pytest.mark.integration` | Integration tests |
| `@pytest.mark.e2e` | End-to-end tests |
| `@pytest.mark.critical_path` | Critical path tests (run in fast suite) |
| `@pytest.mark.nightly` | Nightly-only tests (excluded from regular CI) |
| `@pytest.mark.flaky` | May fail intermittently (gets reruns) |
| `@pytest.mark.serial` | Must run sequentially (rarely needed) |
| `@pytest.mark.ml_models` | Requires ML dependencies |
| `@pytest.mark.slow` | Slow-running tests |
| `@pytest.mark.network` | Hits external network |
| `@pytest.mark.llm` | Uses LLM APIs (excluded from nightly to avoid costs) |
| `@pytest.mark.openai` | Uses OpenAI specifically (subset of `llm`) |

## Network Isolation

Tests use network isolation appropriate to their layer:

- **Unit tests:** Full socket blocking (`--disable-socket --allow-hosts=127.0.0.1,localhost`)
- **Integration/E2E:** Host allowlist only (`--allow-hosts=127.0.0.1,localhost`)

## Parallel Execution

Tests run in parallel by default using `pytest-xdist`:

All tests run in parallel by default with memory-aware worker calculation. The
`@pytest.mark.serial` marker is registered but currently unused.

The Makefile automatically calculates the optimal number of workers based on:

- Available system memory
- CPU core count
- Test type (unit/integration/e2e have different memory requirements)
- Platform (more conservative on macOS)

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md#memory-issues-with-ml-models) for details on memory-aware worker calculation.

> **Note:** The `@pytest.mark.serial` marker is rarely needed now. Global state cleanup
> fixtures in `conftest.py` reset shared state between tests, allowing most tests to run
> in parallel safely. Only use `serial` for tests with genuine resource conflicts.

### Memory Cleanup Best Practices

**Automatic Cleanup:**

The test suite includes an automatic cleanup fixture (`cleanup_ml_resources_after_test`) that:

- Limits PyTorch thread pools to prevent excessive thread spawning
- Cleans up the global preloaded ML provider
- **Finds and cleans up ALL SummaryModel and provider instances** created during tests (Issue #351)
- Forces garbage collection after integration/E2E tests

**Explicit Cleanup (Recommended):**

While automatic cleanup handles most cases, explicit cleanup is recommended for clarity and immediate memory release:

```python
from tests.conftest import cleanup_model, cleanup_provider

def test_something():
    # Create model directly
    model = summarizer.SummaryModel(...)
    try:
        # test code
    finally:
        cleanup_model(model)  # Explicit cleanup

def test_with_provider():
    # Create provider directly
    provider = create_summarization_provider(cfg)
    try:
        # test code
    finally:
        cleanup_provider(provider)  # Explicit cleanup
```

**Why Explicit Cleanup?**

1. **Immediate memory release** - Models are unloaded as soon as the test completes
2. **Clarity** - Makes it obvious that cleanup is happening
3. **Defensive** - Works even if automatic cleanup has issues
4. **Best practice** - Matches the pattern of resource management (try/finally)

**Helper Functions:**

- `cleanup_model(model)` - Unloads a SummaryModel instance
- `cleanup_provider(provider)` - Cleans up a provider instance (MLProvider, etc.)

Both functions are idempotent (safe to call multiple times) and handle None gracefully.

### Warning: `-s` Flag and Parallel Execution

**Do not use `-s` (no capture) with parallel tests** — it causes hangs due to tqdm
progress bars competing for terminal access.

```bash

# DON'T DO THIS (hangs)

pytest tests/e2e/ -s -n auto

# DO THIS INSTEAD

pytest tests/e2e/ -v -n auto     # Use -v for verbose output
pytest tests/e2e/ -s -n 0        # Or disable parallelism
make test-e2e-sequential         # Or use sequential target
```

See [Issue #176](https://github.com/chipi/podcast_scraper/issues/176) for details.

## Flaky Test Reruns

Integration and E2E tests use reruns:

```bash
pytest --reruns 3 --reruns-delay 1
```

## Flaky Test Markers

Some tests are marked with `@pytest.mark.flaky` to indicate they may fail intermittently
due to inherent non-determinism. These tests get automatic reruns.

### Why Some Tests Are Flaky

| Category | Tests | Root Cause |
| -------- | ----- | ---------- |
| **Whisper Transcription** | 4 | ML inference variability - audio transcription has natural variation |
| **Full Pipeline + Whisper** | 2 | Whisper timing + audio file I/O |
| **OpenAI Mock Integration** | 2 | Mock response parsing timing |
| **Full Pipeline + OpenAI** | 7 | Complex multi-component timing |

### Current Flaky Test Count: 15

| File | Count | Category |
| ---- | ----- | -------- |
| `test_basic_e2e.py` | 7 | Full pipeline with OpenAI mocks |
| `test_whisper_e2e.py` | 4 | Whisper inference variability |
| `test_full_pipeline_e2e.py` | 2 | Whisper transcription |
| `test_openai_provider_e2e.py` | 2 | OpenAI mock responses |

### Tests That Are NOT Flaky

The following categories are now **stable** and don't need flaky markers:

- **Episode selection (GitHub #521)** - `tests/e2e/test_episode_selection_e2e.py` (mock feed `podcast1_episode_selection`, Path 1 transcripts; one test is `critical_path` for fast E2E)
- **Transformers/spaCy model loading** - Uses offline mode (`HF_HUB_OFFLINE=1`)
- **ML model tests** - Explicit `summary_reduce_model` prevents cache misses
- **HTTP integration tests** (`tests/integration/rss/test_http_integration.py`, marker `integration_http`) — Local `http.server` only; autouse fixture resets `configure_http_policy` / `configure_downloader` and closes downloader sessions so urllib3 retry defaults do not stall 5xx tests. See [Integration Testing Guide — Real HTTP client integration](INTEGRATION_TESTING_GUIDE.md#real-http-client-integration-local-server).
- **Parallel execution** - Global state cleanup prevents race conditions

### Reducing Flakiness

If you encounter a flaky test, check these common causes:

1. **Network access** - Should be blocked via pytest-socket
2. **Model cache** - Run `make preload-ml-models` first
3. **Global state** - Ensure cleanup fixtures reset shared state
4. **Progress bars** - `TQDM_DISABLE=1` is set automatically in tests

See [Issue #177](https://github.com/chipi/podcast_scraper/issues/177) for investigation details.

## E2E Test Modes

Set via `E2E_TEST_MODE` environment variable:

| Mode | Episodes | Use Case |
| ------ | ---------- | ---------- |
| `fast` | 1 per test | Quick feedback |
| `multi_episode` | 5 per test | Full validation |
| `nightly` | 15 (p01–p05) | Nightly only |

## ML Model Preloading

Tests require models to be pre-cached:

```bash
make preload-ml-models
```

See [E2E Testing Guide](E2E_TESTING_GUIDE.md) for model defaults.

## E2E Acceptance Tests

Acceptance tests allow you to run multiple configuration files sequentially, collect structured data (logs, outputs, timing, resource usage), and compare results against baselines. This is useful for:

- Running the same configs across different code versions to detect regressions
- Testing multiple configs with different RSS feeds or settings
- Validating system acceptance of different provider/model configurations
- Comparing performance metrics across runs

### Setting up acceptance configs

Optional full-pipeline YAML presets may live under **`config/acceptance/`** beside the tracked matrix. The repo tracks **`config/acceptance/README.md`**, **`config/acceptance/MAIN_ACCEPTANCE_CONFIG.yaml`**, and **`config/acceptance/fragments/*.yaml`**.

1. **Create the folder:** `mkdir -p config/acceptance` (at project root).
2. **Copy example configs:** Use `config/examples/config.example.yaml` (or any example) as a template:
   `cp config/examples/config.example.yaml config/acceptance/config.my.myshow.yaml` (or a name that fits your feeds).
3. **Adjust for your definition of acceptance:** Edit the copied file(s)—RSS feed URLs, providers, model names, output paths, etc.—so they match what you consider “acceptance” for your use case. You can add multiple configs (e.g. one per show or per provider) and run them all with a pattern like `config/acceptance/*.yaml`.

**Multi-feed (GitHub #440):** Use **`feeds:`** / **`rss_urls:`** in operator YAML **or** **`--feeds-spec`** with a feeds document (RFC-077 shape; see **`config/examples/feeds.spec.example.yaml`**). For manual CLI runs, combine **`--feeds-spec`** with **`--config`** and optional **`--profile`** (same as [CLI.md — Quick Start](../api/CLI.md#quick-start)). With **`USE_FIXTURES=1`**, the acceptance runner replaces each external feed URL with a distinct local E2E fixture feed so the run stays offline.

**Append / resume (GitHub #444):** Copy that preset, set **`append: true`**, and re-run (stable **`run_append_*`** per feed). Pytest coverage: `tests/e2e/test_append_resume_e2e.py` (two CLI invocations, stable `run_append_*`, `index.json` 1.1.0). See [CONFIGURATION.md — Append / resume](../api/CONFIGURATION.md#append-resume-github-444).

**Episode selection (GitHub #521):** Pytest E2E regression for `--episode-order`, `--since` / `--until`, `--episode-offset`, and config overrides lives in **`tests/e2e/test_episode_selection_e2e.py`** (mock server feed **`podcast1_episode_selection`**, fixture **`tests/fixtures/rss/p01_episode_selection.xml`**). One test is marked **`critical_path`** so it runs under **`make test-e2e-fast`** / the E2E slice of **`make test-ci-fast`**. Integration coverage includes **`tests/integration/workflow/test_workflow_stages_integration.py`** (`prepare_episodes_from_feed`) and **`tests/integration/infrastructure/test_e2e_server.py`** (`TestE2EEpisodeSelectionFeed`). See [CONFIGURATION.md — Episode selection](../api/CONFIGURATION.md#episode-selection-github-521) and [E2E Testing Guide — E2E Feeds (RSS)](E2E_TESTING_GUIDE.md#e2e-feeds-rss).

**Corpus resolution + CLI (post–#505 / inspect hardening):** Unit tests include **`TestKgSubcommandMultiFeed`** and **`TestGiSubcommand`** multi-feed **`gi inspect` / `kg inspect`** paths in **`tests/unit/podcast_scraper/test_cli.py`**, and viewer **`web/workbench/src/stores/shell.hints.test.ts`** for **`GET /api/artifacts`** `hints`. Playwright **`web/workbench/e2e/corpus-hints.spec.ts`** mirrors the hint banner (requires **`npx playwright install firefox`** locally / in CI). (The earlier dedicated **`test_corpus_episode_paths.py`** / **`test_corpus_lock.py`** modules were removed after their concerns were folded into caller-level tests; grep `PODCAST_SCRAPER_CORPUS_LOCK` / `corpus_search_parent_hint` to locate current coverage.)

**Full fast matrix with fixtures (smoke all acceptance presets offline):** `make test-acceptance-fixtures-fast` materializes each enabled row from **`config/acceptance/MAIN_ACCEPTANCE_CONFIG.yaml`** into **`sessions/session_*/materialized/{id}.yaml`** and runs those configs. Uses **`USE_FIXTURES=1`**, disables auto analyze/benchmark, **900s** subprocess **`TIMEOUT`**, and **600s** post-run wall budget (`PER_RUN_WALL_SECONDS` / `ACCEPTANCE_PER_RUN_WALL_SECONDS`; **`session.json`** records **`wall_clock_seconds`** per run and **`walltime_vs_baseline`** when **`COMPARE_BASELINE=…`**). Same target runs on **main / release** pushes in CI (`test-acceptance-fixtures` job in `python-app.yml`).

Optional: use **`config/playground/`** for ad-hoc or one-off configs; run them with e.g. `make test-acceptance CONFIGS="config/playground/config.my.*.yaml"`.

### Running Acceptance Tests

```bash
# Run a single config file
make test-acceptance CONFIGS="config/examples/config.example.yaml"

# Run multiple configs (using glob patterns)
make test-acceptance CONFIGS="config/acceptance/*.yaml"

# Fast matrix from MAIN_ACCEPTANCE_CONFIG.yaml (materialized YAMLs per row) + fixtures
make test-acceptance FROM_FAST_STEMS=1 USE_FIXTURES=1

# Same as above with CI-style defaults (no auto analyze/benchmark; TIMEOUT=900; PER_RUN_WALL_SECONDS=600)
make test-acceptance-fixtures-fast

# Save current runs as a baseline for future comparison
make test-acceptance CONFIGS="config/examples/config.example.yaml" SAVE_AS_BASELINE=baseline_v1

# Compare against an existing baseline
make test-acceptance CONFIGS="config/examples/config.example.yaml" COMPARE_BASELINE=baseline_v1

# Use fixture feeds (mock data) instead of real RSS feeds
make test-acceptance CONFIGS="config/examples/config.example.yaml" USE_FIXTURES=1

# Disable real-time log streaming (only save to files)
make test-acceptance CONFIGS="config/examples/config.example.yaml" NO_SHOW_LOGS=1

# Disable automatic analysis and benchmark reports
make test-acceptance CONFIGS="config/examples/config.example.yaml" NO_AUTO_ANALYZE=1 NO_AUTO_BENCHMARK=1
```

### Understanding Sessions vs Runs

**Session** = One execution of the acceptance test tool

- Triggered by a single command invocation
- Can process multiple config files sequentially
- Has a unique `session_id` (timestamp-based)
- Contains a summary of all runs in that session

**Run** = One execution of a single config file within a session

- Each config file you pass creates one run
- Has its own `run_id`, timing, exit code, logs, and outputs
- Runs execute sequentially within the session

**Example:**

If you run:

```bash
make test-acceptance CONFIGS="config1.yaml config2.yaml config3.yaml"
```

You get:

- **1 Session** (with `session_id = 20260208_101601`)
  - **3 Runs** (one for each config file)
    - `run_20260208_101601_123` (config1.yaml)
    - `run_20260208_101601_456` (config2.yaml)
    - `run_20260208_101601_789` (config3.yaml)

### Output Structure

Results are saved to `.test_outputs/acceptance/` by default:

```text
.test_outputs/acceptance/
├── sessions/
│   └── session_20260208_101601/          ← ONE SESSION
│       ├── session.json                   ← Summary of all runs
│       └── runs/
│           ├── run_20260208_101601_123/  ← RUN #1 (config1)
│           │   ├── config.original.yaml  ← Original config for this run
│           │   ├── config.yaml           ← Modified config used for execution
│           │   ├── run_data.json
│           │   ├── stdout.log
│           │   ├── stderr.log
│           │   └── ... (service outputs)
│           ├── run_20260208_101601_456/  ← RUN #2 (config2)
│           │   ├── config.original.yaml  ← Original config for this run
│           │   ├── config.yaml
│           │   └── ...
│           └── run_20260208_101601_789/  ← RUN #3 (config3)
│               ├── config.original.yaml  ← Original config for this run
│               ├── config.yaml
│               └── ...
└── baselines/
    └── baseline_v1/                       ← Saved baselines
        ├── baseline.json
        └── run_20260208_101601_123/      ← Copied run data
```

### Analyzing Results

Use the analysis script to generate reports:

```bash
# Basic analysis
make analyze-acceptance SESSION_ID=20260208_101601

# Comprehensive analysis with baseline comparison
make analyze-acceptance SESSION_ID=20260208_101601 MODE=comprehensive COMPARE_BASELINE=baseline_v1

# Or use the script directly
python scripts/acceptance/analyze_bulk_runs.py \
    --session-id 20260208_101601 \
    --output-dir .test_outputs/acceptance \
    --mode comprehensive \
    --compare-baseline baseline_v1
```

### Performance Benchmarking

Generate performance benchmarking reports that group runs by provider/model configuration:

The report generator is no longer part of this repo, and
`make benchmark-acceptance` went with it.

The benchmark report includes:

- **Summary table** comparing all provider/model configurations
- **Performance metrics** per configuration (time per episode, throughput, memory)
- **Detailed analysis** for each configuration
- **Performance comparison** (fastest vs. slowest, memory usage)
- **Baseline comparison** (if `--compare-baseline` is provided):
  - Performance changes vs. baseline (time, throughput, memory)
  - Regression detection (20% slower, 100MB more memory)
  - Improvement detection (10% faster, 50MB less memory)
  - Detailed per-configuration comparison

**Baseline Comparison Features:**

- Compares provider/model configurations between current run and baseline
- Detects regressions (performance degradation)
- Detects improvements (performance gains)
- Shows percentage changes for all metrics
- Groups comparisons by provider/model (not just config name)

Reports are generated in both Markdown and JSON formats for easy review and programmatic analysis.

## Test Organization

**Unit tests** mirror the source tree (find the test for any source file mechanically).
**Integration tests** are organized by domain subsystem (providers, workflow, GI/KG, etc.).
**E2E tests** are flat by user scenario.

```text
tests/
├── unit/                    # Unit tests (fast, isolated)
│   ├── conftest.py          # Network/filesystem isolation
│   └── podcast_scraper/     # Per-module tests — mirrors src/ tree
├── integration/             # Integration tests — by domain subsystem
│   ├── conftest.py          # Shared fixtures
│   ├── providers/           # Provider factories, protocols, per-provider
│   │   ├── llm/            # LLM provider integration
│   │   ├── ml/             # ML model loading, embedding, QA, NLI
│   │   └── ollama/         # Ollama model-specific tests
│   ├── workflow/            # Orchestration, stages, metadata, resume
│   ├── gi/                  # GI/KG artifacts, evidence stack
│   ├── server/              # FastAPI app, viewer API
│   ├── search/              # LanceDB indexing, corpus search
│   ├── rss/                 # RSS parsing, HTTP fetching
│   ├── eval/                # Evaluation framework
│   ├── infrastructure/      # Fixture mapping, infra
│   ├── tools/               # CLI tools
│   └── test_*.py            # Cross-cutting (filesystem, retry, cache)
├── e2e/                     # E2E tests — by user scenario
│   ├── fixtures/            # E2E server, HTTP server
│   └── test_*.py            # Complete workflow tests
└── conftest.py              # Shared fixtures, ML cleanup

web/workbench/            # Browser UI E2E (Playwright — not pytest)
├── e2e/                     # *.spec.ts
├── e2e/fixtures.ts          # Shared test fixtures
├── playwright.config.ts     # webServer (Vite :5174), Chrome (Firefox under CI)
└── package.json             # test:e2e and other frontend scripts
```

See [Integration Testing Guide](INTEGRATION_TESTING_GUIDE.md#directory-organization) for
the domain-based layout rationale and per-folder contents.

## Coverage Thresholds

Per-tier thresholds enforced in CI (prevents regression):

| Tier | Threshold | Current |
| ---- | --------- | ------- |
| **Unit** | 70% | ~74% |
| **Integration** | 40% | ~42% |
| **E2E** | 40% | Full `podcast_scraper` tree in denominator; add pytest E2E until this gate passes |
| **Combined** | 70% | ~71%+ |

### Pytest E2E coverage (full package, no subtree omit)

**pytest E2E** jobs use the same **`pyproject.toml`** **`[tool.coverage.run]`** settings as unit and
integration (**`COVERAGE_THRESHOLD_E2E`** in the Makefile; **`--cov-fail-under`** in CI). There is
**no** separate `coverage-e2e.ini` that removes `server/`, `search/`, `gi/`, or other subtrees from
the fraction. The reported percentage is: lines hit by **`tests/e2e/`** divided by **all**
measurable lines under **`podcast_scraper`**.

**Why the E2E percentage is lower than unit/integration:** many modules (FastAPI app, LanceDB
indexer, large GI helpers, eval harness) are **not** exercised on every pytest E2E run. That is
visible in the number: it is a **signal to add pytest E2E** (or subprocess workflows) for **key
capabilities**, not a reason to shrink the denominator.

**pytest E2E vs HTTP integration vs Playwright** (short):

- **pytest E2E** — Python workflows from CLI / pipeline / E2E server client; this is the tier this
  row’s threshold applies to.
- **HTTP integration** — FastAPI and routes via **TestClient** (and similar); fast boundary tests;
  does **not** replace maintainer pytest E2E obligations for capabilities that must be proven from
  the **real user entry point** you care about.
- **Playwright** — Browser UI only; **additive**; **not** an excuse to lower pytest E2E coverage or
  to skip pytest E2E for Python-only surfaces.

Authoritative narrative: [Testing Strategy — Pytest E2E vs HTTP integration vs browser E2E](../architecture/TESTING_STRATEGY.md#pytest-e2e-vs-http-integration-vs-browser-e2e-playwright).

**Note:** Local make targets now run with coverage:

```bash
make test-unit          # includes --cov
make test-integration   # includes --cov
make test-e2e           # includes --cov (E2E config)
```

## Mutation checks: would the tests notice a break? {#mutation-checks}

Coverage says a line **ran** under a test. It does not say any test **checked** what the line did.
A mutation check answers the second question:

1. Make one small, deliberate bug in the code under test: a **mutant**. Typical mutants are a
   threshold moved, a condition removed (`if x` → `if False`), a branch swapped, or a call
   deleted.
2. Run the tests that claim to cover it.
3. If something goes red, the mutant is **killed**: the tests guard that line. If everything stays
   green, the mutant **survives**: nothing would notice if that line broke.

A green suite with surviving mutants is green and blind. This repo has shipped that more than once:

- GI invariants that were never called by the stage;
- a wiring test that grepped for a symbol instead of checking its value;
- two guards that compared a UI bar with itself.

The cases are in [Test corpus fixture ladder](../architecture/TEST_CORPUS_FIXTURE_LADDER.md) §A and
[Agent-navigable codebase](../architecture/AGENT_NAVIGABLE_CODEBASE.md) §6.

### When a mutation check is required

- **Every fix of a real bug.** After the failing test (repro-first) goes green, re-break the fix
  and watch the test go red again. A test that stays green under the original bug is not its
  repro.
- **Every guard, gate and meta-check**: a check nobody exercises by accident (a doc-structure
  check, a policy script, a refusal in a migration). "A guard that has never been red is not
  evidence."
- **Every corpus or naming change** under the
  [corpus change method](CORPUS_CHANGE_METHOD.md): a mutation run at step 6. The tests carry the
  weight the review no longer does.
- **Every assertion added while splitting a surface** into a private repo
  ([checklist](SPLITTING_A_SURFACE_INTO_A_PRIVATE_REPO.md)).

### How to run one here

No mutation tool is installed, and none is needed. Adding one (`mutmut`, `cosmic-ray`) is a new
dependency and needs the operator's approval. Mutants are written by hand, one per condition the
change introduces:

- **A list, not a sweep.** For each mutant record `(file, correct code, broken code, tests to
  run)`. A script writes each mutant into a scratch copy and asserts the original text occurs
  exactly once, so the mutant is the change you meant.
- **Prefer a scratch copy over editing the tree.** Point the harness at the mutant file when it can
  take one (`roster_replay.py --new MODULE=PATH` can). When the file has to be swapped in place,
  back it up first, restore it afterwards, and check the restore byte for byte (`cmp`). Never use
  `git stash` for this.
- **One mutant per condition.** Mutating several lines at once only proves that the set is
  guarded, not that each condition is.
- **Report a table**: each mutant, killed or survived, and by what.

### Two layers: the unit tests, and the measurement over stored data

A change that is measured by replaying stored data (a roster replay, a migration's dry run on a
snapshot clone, a gate's scoreboard) gets its mutants run through **both**:

- **The replay** shows whether a broken version would visibly change real episodes. It kills
  mutants of the conditions that decide something in the stored data.
- **The unit tests** cover the conditions the stored data never reaches.

A mutant that survives the replay and is killed by a unit test is information, not a failure: that
condition decides nothing on today's data, and its only evidence is the synthetic test. Write that
down in the change record.

Worked example (Common record `naming_b3_host_snap_talk_floor`, revision 2, 2026-12-12): a rule
names an unnamed voice after the host when their fingerprints are at least 0.75 alike. Six
mutants were run through a replay of 3,619 stored episodes (expected: 5 voices named), then
through the unit tests:

| mutant | replay | unit tests |
| --- | --- | --- |
| threshold 0.75 → 0.70 | killed: 11 named, one of them a different person | — |
| threshold 0.75 → 0.80 | killed: 0 named | — |
| no "only one named voice alike" check | survived: the same 5 | killed |
| no "must be a host" check | killed: a guest's name put on a voice | — |
| no "never called another name" check | survived: the same 5 | killed |
| no minimum talk time | survived: the same 5 | killed |

Every mutant was killed by one layer or the other. The three replay survivors name three
conditions that never decide anything on today's data, so their unit tests are their only guard.

### What to do with a survivor

- **The condition matters and nothing tests it:** add the test that kills it, and run the mutant
  again to see it go red.
- **The test checks the wrong thing** (a symbol's presence, a mock's call count): do not sharpen the
  assertion. Remove the degree of freedom the guard was policing, so the bug cannot be written
  ([fixture ladder §A](../architecture/TEST_CORPUS_FIXTURE_LADDER.md)).
- **The mutant is equivalent** (the change cannot alter behaviour, for example a threshold moved
  inside a range no input reaches): say so in the report, with the reason. Do not count it as
  killed.
- **The code is dead:** delete it.

Not covered yet: there is no checked-in mutant list or `make mutants` target. Mutants live in each
change's scratch scripts and its record; the fixture ladder's tier 1 proposes the target.

## Test Count Targets

- **Unit tests:** 200+
- **Integration tests:** 50+
- **E2E tests:** 100+

## Layer-Specific Guides

For detailed implementation patterns:

- **[Unit Testing Guide](UNIT_TESTING_GUIDE.md)** - What to mock, isolation enforcement, test structure
- **[Integration Testing Guide](INTEGRATION_TESTING_GUIDE.md)** - Mock vs real decisions, ML model usage
- **[E2E Testing Guide](E2E_TESTING_GUIDE.md)** - E2E server, OpenAI mocking, network guard

## What to Test

- **[Critical Path Testing Guide](CRITICAL_PATH_TESTING_GUIDE.md)** - What to test based on the critical path,
  test prioritization, fast vs slow tests, `@pytest.mark.critical_path` marker

## Domain-Specific Testing

- **[Provider Implementation Guide](PROVIDER_IMPLEMENTATION_GUIDE.md#testing-your-provider)** - Provider testing
  across all tiers (unit, integration, E2E), E2E server mock endpoints, testing checklist
- **[Multi-language behaviour and the language registry](#multi-language)** - deriving the language
  set from `config/languages.yaml`, the per-language vocabulary maps, the scenario registry, and
  the D-44 canonical-vs-source trap
- **[Search and the vector store](INTEGRATION_TESTING_GUIDE.md#search-and-the-vector-store)** - why
  LanceDB is integration-legal while the embedder is not, and which layer a search change belongs in

## Multi-language behaviour and the language registry {#multi-language}

Added 2026-10-03 with the multilingual arc (epic #2169). Two things make language different from
every other axis the suite tests: the set of languages is **configuration**, and almost everything
language-specific is **data** rather than code.

### The registry is the source of truth, and tests must derive from it

`config/languages.yaml` declares every language the pipeline knows, each with `enabled`, a tier,
and a WER figure. Read it through `podcast_scraper.languages`:

| Helper | Use |
| ------ | --- |
| `language_registry()` | every **described** language code |
| `is_language_enabled(code)` | whether it is ingested |
| `normalize_language_tag(raw)` | `es-ES` → `es`; the primary-subtag step is load-bearing |
| `TARGET_LANGUAGE` | the **analysis** language (`"en"`) — the language our prompts, NER and ad patterns are written in, which is NOT the same question as "what language is this episode" |

**Never hardcode the language list in a test.** Derive it:

```python
TIER_1 = sorted(c for c in language_registry() if is_language_enabled(c))
```

A written-down list goes stale silently: the test keeps passing while a newly enabled language is
simply never exercised, which looks identical to coverage. Deriving it makes the suite **fail
closed** — enabling a sixth language breaks the tests until its data exists. There are two copies
of the YAML (`config/` and the wheel-bundled `src/podcast_scraper/data/`) and
`test_packaged_data_files_present.py` enforces that they match, because that pair had already
drifted once.

`enabled` gates **ingest only** (D-43). Turning it off stops new episodes arriving and leaves
published ones served and searchable; withdrawal is a separate operator command. A test asserting
that no read path consults `is_language_enabled` lives in
`tests/unit/podcast_scraper/test_language_withdrawal.py` and is the guard on that decision.

### Language-specific data is a MAP, never a list

Detector vocabularies are keyed by language —
the GI filters' `AD_PATTERNS_BY_LANGUAGE`, the speaker detector's `INTERVIEW_*_BY_LANGUAGE`,
and its `_{HOST,GUEST}_SPEECH_ACTS_BY_LANGUAGE` — because a flat list is a list in
one language wearing no label. Read against another language it matches nothing, and **zero hits
is indistinguishable from "this episode has no ads / no guest"**: a confident wrong answer rather
than a missing one. Lookups return empty/`None` for an unknown language rather than falling back to
English, so a caller can tell the two apart.

**The English rows are measured; the others are translations.** Only English has numbers behind it
(ad patterns hit 11/100 episodes of a real corpus; cue precision 82.6/77.1/75.5% over 1,400
ground-truth episodes). The five tier-1 rows were authored from the English categories and have
never met real non-English speech — tracked per language in #2255–#2259, all blocked on #2187, the
first non-English ASR run of any kind. `TestWhatIsNotMeasured` pins the provenance notes so this
cannot be quietly upgraded to "validated".

### The scenario registry: one row per language, replayed by every test

`tests/_detector_scenarios.py` is the test-side mirror of those maps. One frozen dataclass per
language carries the content each detector needs — a sponsor read, a clean-content counterexample,
a host opening, a guest reply, a guest introduction, a mentioned-only distractor, name particles —
and each test is **one body replayed over the rows**:

```python
@pytest.mark.parametrize("language", TIER_1)
def test_the_sponsor_read_reaches_the_threshold(self, language: str) -> None:
    scenario = scenario_for(language)
    hits = sum(1 for p in ad_patterns_for(language) if p.search(scenario.ad_read))
    assert hits >= _AD_HITS_THRESHOLD
```

Adding a language means adding a row there and a row in each vocabulary map — **no new test code,
and no language named inside a test function**. `scenario_for()` raises on an unknown language
rather than defaulting to English, for the same reason the source-side lookups do.

Rows pair a RECALL half with a GUARD half. Cues without the mentioned-only guard is how a person
an episode is merely *about* becomes a diarized voice's name (#876), so `SPEAKER_CUE_LANGUAGES` is
an **intersection** of all four cue maps: a language half-added is simply not advertised, and a
test asserts the intersection equals each individual key set so the half-add is loud.

### Which layer tests what

| You are testing | Layer |
| --------------- | ----- |
| The committed fixtures actually trigger each detector per language | **unit** — `test_fixture_corpus_exercises_detectors.py` (reads authored transcripts, not the built corpus) |
| Translation, the atomic swap, the completeness gate, the two index tiers | **integration** — `tests/integration/translation/`, `tests/integration/search/` |
| Non-English **ASR** | **E2E** — and it has never run (#2187) |

### The D-44 trap, which has cost real time twice

A translated episode's canonical `<base>.txt` holds the **analysis language** (English); the source
survives at `<base>.<lang>.txt`. So **matching source-language patterns against the canonical body
returns zero, always** — for a reason that has nothing to do with the fixtures. Both times this was
mistaken for a finding ("no non-English fixture triggers any detector"). When a language-specific
scan reports zero, check which body it read before believing it. The same applies to the transcript
path in corpus metadata: it is relative to the **run** directory, not the corpus root.

### Fixture corpus

`p10`–`p14` are deliberate counterparts of `p01` — the same trail-building conversation in es / it
/ fr / de / pt — so a translation can be compared across five languages against one known meaning.
Three episodes each, every one a hand-authored translation of its `p01` counterpart (`e01` of
`p01_e01`, `e02` of `p01_e02`, `e03` of `p01_e03`) — so each language's three episodes carry the
same three conversations, and the ad reads and interview cues are whatever a faithful translation
of the English produces rather than phrases chosen to fire a regex. Because they share `p01`'s authored topics, adding them
shifts corpus-wide topic statistics — expect fixture-pinned numbers in the capability audit and
relational view to move.

`e02`/`e03` joined `app-validation-corpus/v3` on 2026-10-03, which took it from 45 episodes to 55.
They were absent until then for a reason worth knowing, because it is the rule that still applies
to the next language: D-44 requires every non-English corpus episode to have been SWAPPED, the
English body is replayed from a captured translation run, and until that capture exists
`_drop_untranslated_non_english` excludes the episode rather than put source-language text where
every reader is promised English. The builder says so loudly and the audit then refuses the build,
because a feed advertising an episode the corpus lacks is itself a defect.

Two consequences of them landing, both visible in the capability audit: the thinnest feed in the
corpus went from 1 episode to 3, and the recency window (`DEFAULT_FEED_LIMIT * 4` = 48) no longer
swallows the corpus — so the relevance leg of pool reachability is exercised by the fixture for the
first time, which three earlier audit findings had been written around.

## References

- [Testing Strategy](../architecture/TESTING_STRATEGY.md) - Overall testing philosophy (incl. Playwright layer)
- [ADR-066: Playwright for UI E2E](../adr/ADR-066-playwright-for-ui-e2e-testing.md) - Why Playwright for viewer v2
- [Critical Path Testing Guide](CRITICAL_PATH_TESTING_GUIDE.md) - Prioritization
- [Mutation checks](#mutation-checks) - Whether the tests would notice a break; the two-layer
  pattern for changes measured on stored data
- [CI/CD Documentation](../ci/index.md) - GitHub Actions workflows
- [Architecture](../architecture/ARCHITECTURE.md) - Testing Notes section
