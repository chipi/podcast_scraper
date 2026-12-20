# Testing Strategy

> **Document Structure:**
>
> - **This document** - High-level strategy, test pyramid, decision criteria
> - **[Testing Guide](../guides/TESTING_GUIDE.md)** - Quick reference, test execution commands
> - **[Unit Testing Guide](../guides/UNIT_TESTING_GUIDE.md)** - Unit test mocking patterns and isolation
> - **[Integration Testing Guide](../guides/INTEGRATION_TESTING_GUIDE.md)** - Integration test mocking guidelines
> - **[E2E Testing Guide](../guides/E2E_TESTING_GUIDE.md)** - pytest E2E (server, ML, mocks); **browser E2E** (Playwright / viewer v2)
> - **[Critical Path Testing Guide](../guides/CRITICAL_PATH_TESTING_GUIDE.md)** - What to test and prioritization
> - **[Agent-navigable codebases](AGENT_NAVIGABLE_CODEBASE.md)** - Why the docs and fixtures are laid out and governed as they are

## Overview

This document defines the testing strategy for the
podcast scraper codebase. It establishes the test
pyramid approach, decision criteria for choosing test
types, and high-level testing patterns.

The system supports local ML providers (Whisper, spaCy, Transformers, hybrid MAP-REDUCE) and
LLM/API providers (the packages under `src/podcast_scraper/providers/`: OpenAI, Gemini, Anthropic,
Mistral, DeepSeek, Grok, Groq, Ollama, Deepgram, LiteLLM, Qwen, vLLM, Moss, tailnet DGX), with
per-provider unit, integration, and E2E tests. The tables below cover the original nine
providers; later ones follow the same file pattern (for example `test_groq_provider_e2e.py`,
`test_deepgram_provider_e2e.py`). All LLM providers use versioned Jinja2 prompt templates managed
by `PromptStore` (RFC-017).

**GIL**: The Grounded Insight Layer (GIL, PRD-017) extraction, loading and exploration modules ship
in an installed extension, not in this repository (`src/podcast_scraper/builtin_stage_hooks.py`
registers no built-in stages; see [ADR-170](../adr/ADR-170-private-repo-split-platform-common-apps.md)).
This repository tests the seams the extension plugs into and the KG-side artifact checks. See
**GIL Testing** below.

**CIL / bridge / search lift (the cross-layer identity design, #527–528):** Unit tests cover **`bridge.json`**
building, **`cil_queries`**, **transcript chunk lift**, and **GIL–index offset**
verification helpers; FastAPI integration tests cover the corpus routes and extended
**search** responses (the CIL query routes themselves are served by an installed extension, which
reports them through the `cil_queries_api` flag on `/api/health`). The **strict offset gate** is a **Makefile** target
(`make verify-gil-offsets-strict`) run against a **concrete indexed corpus**, not part of
default `make ci-fast` — see [Testing Guide — GIL, KG, CIL, and semantic search](../guides/TESTING_GUIDE.md#gil-kg-cil-and-semantic-search-validation).

For detailed implementation guides per test layer,
see the layer-specific guides linked above.

## Problem Statement

Testing requirements and strategies were previously scattered across individual RFCs, making it difficult to:

- Understand the overall testing approach
- Ensure consistent testing patterns across modules
- Plan new test infrastructure
- Onboard new contributors to testing practices
- Track testing coverage and requirements

This unified testing strategy document provides a single source of truth for all testing decisions and requirements.

## Test Pyramid

The testing strategy follows a three-tier pyramid:

```text
        /\
       /E2E\          ← Few, realistic end-to-end tests
      /------\
     /Integration\    ← Moderate, focused integration tests
    /------------\
   /    Unit      \   ← Many, fast unit tests
  /----------------\
```

| Layer | Scope | Entry Point | HTTP | Fixtures | ML/AI Models |
| ----- | ----- | ----------- | ---- | -------- | ------------ |
| **Unit** | Individual functions/modules | Function/class level | Mocked | Mocked | Mocked |
| **Integration** | Component interactions | Component level | Local test server (or mocked) | Test fixtures | Mocked |
| **E2E** | Complete user workflows | User level (CLI/API) | Real HTTP client (local server) | Real data files | Real (the only place) |
| **Frontend unit** | TypeScript utility logic (parsing, merge, metrics) | Node (Vitest) | N/A | Vitest + inline fixtures | N/A |
| **Browser UI E2E** | Vue Workbench in a real browser | Browser (Playwright, Firefox) | Real API (native or container) behind a Vite dev server | Playwright + a seeded corpus | N/A (no Python ML in UI tests) |

> **"ML/AI Models: Mocked" does not cover the vector store.** The table above predates LanceDB
> search and reads as if every `[search]` dependency were an ML model. It is not: `lancedb` and
> `pyarrow` are **storage and serialisation** — a database in a temp directory, which the
> Filesystem column already says is real at the integration layer — while
> `sentence-transformers`/`torch` are a real **model**. `pyproject` makes the same split
> deliberately, keeping `lancedb` out of `[ml]` because it is "search-only … never by transcription
> / summarization / GI". So: a real LanceDB table is integration-legal behind
> `pytest.importorskip("lancedb")`; computing a real embedding needs
> `@requires("sentence_transformers")` or belongs in E2E. Unit tests touch neither — across 20 unit
> files that reference search, none instantiates a backend, mocked or otherwise. Full rules and the
> CI dependency matrix: [Integration Testing Guide — Search and the vector
> store](../guides/INTEGRATION_TESTING_GUIDE.md#search-and-the-vector-store).

**Frontend unit** tests use **Vitest** (`make test-ui`) to validate TS logic in
`web/workbench/src/**/*.test.ts` (utils, stores, and `.vue` component mounts) under a coverage gate;
no browser.
**Browser UI E2E** is an **additive** layer: it uses **Playwright** under `web/workbench/`, not pytest, and is **not** counted in the pytest E2E tests. See **[Browser UI E2E (Playwright)](#browser-ui-e2e-playwright)** below and [ADR-066](../adr/ADR-066-playwright-for-ui-e2e-testing.md).

### Volume and default bias

**Goal:** Most tests are **unit** tests (~70-80%); **integration** and **E2E** are complementary layers—not copies of the same scenarios.

**Current distribution** (static count of `def test_` in the tree, 2026-11-17; parametrized cases
are not expanded, so collected counts are higher): ~8,300 unit | ~2,200 integration | ~320 E2E
(about 77% / 20% / 3%). Re-count with `grep -rE "^\s*(async )?def test_" tests/<layer>`.

| Layer | Expectation |
| ----- | ----------- |
| **Unit** | **Default for new work.** Cover branches, errors, config, parsing, and provider behavior with mocks. This layer should have the **highest test count** and run on every PR (fast). |
| **Integration** | **Cross-boundary validation.** Integration tests validate cross-module boundaries and provider interactions (factories, stages, HTTP client against a local server). Avoid re-testing every unit case again here. |
| **E2E** | **Non-redundant with integration.** E2E tests are kept non-redundant with integration tests—each covers a distinct full workflow (CLI / `run_pipeline` / critical paths) that proves the stack end-to-end. Do **not** add E2E for every new flag or branch—use unit tests for those. |

**Anti-pattern:** Asserting the same behavior three times (unit + integration + E2E) without a distinct guarantee at each layer. Prefer **one strong unit test** plus integration or E2E only where the layer adds real value (real I/O, multi-component flow, or user entry point).

### Decision Questions

1. **Am I testing a complete user workflow?** (CLI command, library API call, service API call)
   - **YES** → E2E Test (pytest) — unless the workflow is **only** the **Vue viewer in a browser** (graph, search panel, keyboard, theme), in which case → **Playwright** (`make test-ui-e2e`; see [Browser UI E2E (Playwright)](#browser-ui-e2e-playwright))
   - **NO** → Continue to question 2

2. **Am I testing how multiple components work together?** (RSS parser → Episode → Provider → File)
   - **YES** → Integration Test
   - **NO** → Continue to question 3

3. **Am I testing a single function/module in isolation?**
   - **YES** → Unit Test
   - **NO** → Review test scope and purpose

### Common Patterns

- **Component workflow** (RSS → Episode → Provider) → Integration Test
- **Complete CLI command** (`podcast-scraper <url>`) → E2E Test
- **Library API call** (`run_pipeline(config)`) → E2E Test
- **Error handling in pipeline** → Integration Test (if focused) or E2E Test (if complete workflow)
- **HTTP client behavior** → Integration Test (if isolated) or E2E Test (if in workflow)

### Multi-feed corpus, unified index, and corpus artifacts (#440 / #505 / #506)

- **Layout:** Two or more feeds under `<corpus_parent>/feeds/<stable_id>/…`; optional hybrid
  `<corpus_parent>/metadata/` alongside `feeds/` (indexed with per-feed metadata).
- **Unit tests (primary):**
  - `tests/unit/podcast_scraper/search/test_corpus_scope_latest_run.py` — `discover_metadata_files` hybrid merge.
  - `tests/unit/podcast_scraper/search/test_indexer_episode_metadata.py` — nested `feeds/…/metadata` and **hybrid**
    parent + feeds indexing; composite fingerprint keys (`index_fingerprint_scope_key`).
  - `tests/unit/podcast_scraper/workflow/test_corpus_operations_incident_rollup.py` — manifest/summary JSON,
    `finished_at`, `finalize_multi_feed_batch` return value.
  - `tests/unit/podcast_scraper/test_service.py` — `ServiceResult.multi_feed_summary` (success,
    partial failure, **GitHub #559** ``multi_feed_strict`` when failures are soft-only).
  - `tests/unit/podcast_scraper/test_cli.py` — `corpus-status` parse/smoke; multi-feed CLI with
    injected `run_pipeline_fn`; **`gi inspect` / `kg inspect`** multi-feed **`--feed-id`** and
    ambiguous **`episode_id`** error paths (`TestGiSubcommand`, `TestKgSubcommandMultiFeed`).
  - Metadata-driven GI/KG paths (**YAML** metadata, **rglob** fallback,
    **`corpus_search_parent_hint`**) and the advisory
    **`.podcast_scraper.lock`** — both were previously covered by
    dedicated `test_corpus_episode_paths.py` and `test_corpus_lock.py`
    modules; those files were removed as the concerns were consolidated
    into the callers' own tests. Search
    `PODCAST_SCRAPER_CORPUS_LOCK` / `corpus_search_parent_hint` across
    `tests/` to locate current coverage.
  - `tests/unit/podcast_scraper/kg/test_kg_load.py` —
    **`find_*_by_episode_id`** across **`feeds/`** with **`feed_id`** disambiguation.
  - `web/workbench/src/stores/shell.hints.test.ts` (Vitest) — **`GET /api/artifacts`** `hints`;
    `web/workbench/e2e/corpus-hints.spec.ts` (Playwright; requires **`playwright install`**).
- **Integration tests:** `tests/integration/workflow/test_workflow_integration.py` — multi-feed CLI and
  `service.run` happy path (manifest + `corpus_run_summary.json` on disk); **partial feed failure**
  still writes both artifacts with `overall_ok: false` (CLI + service).
- **E2E:** `tests/e2e/test_service_api_e2e.py` — YAML `feeds:` + `multi_feed_summary`;
  `tests/e2e/test_basic_e2e.py` / `test_cli_subprocess_e2e.py` — multi-feed smoke where marked #440.
- **Multi-feed resilience E2E (#559 / #560):** **`multi_feed_strict`** (default lenient) and CLI
  **`--multi-feed-strict`** / **`--no-multi-feed-strict`** are covered in
  **`tests/e2e/test_multi_feed_resilience_e2e.py`** (corpus batch **`corpus_run_summary.json`**,
  per-feed **`failure_kind`**, strict vs lenient exit codes, transient RSS, corpus lock,
  multi-episode transcript skip + per-feed **`run.json`** metrics). HTTP/transcript retry and
  **`failure_summary`** in **`run.json`** where the pipeline records episode failures live in
  **`tests/e2e/test_download_resilience_e2e.py`**. Narrative and fast vs **`multi_episode`** mode:
  [E2E_TESTING_GUIDE.md — Download resilience E2E](../guides/E2E_TESTING_GUIDE.md#download-resilience-e2e).
- **Config note (#559):** Deprecated YAML/JSON key **`multi_feed_soft_fail_exit_zero`** is mapped
  during **`Config.model_validate`** on a dict only. Call **`Config(multi_feed_strict=...)`** in
  code; the legacy name is not a constructor keyword (model **`extra=forbid`**). No env alias.
- **Docs:** [CORPUS_MULTI_FEED_ARTIFACTS.md](../api/CORPUS_MULTI_FEED_ARTIFACTS.md), RFC-063 §5–§7,
  [CONFIGURATION.md](../api/CONFIGURATION.md#rss-and-multi-feed-corpus-github-440),
  [SEMANTIC_SEARCH_GUIDE.md](../guides/SEMANTIC_SEARCH_GUIDE.md).

### Unit Tests

- **Purpose**: Test individual functions/modules in isolation
- **Speed**: Fast (< 100ms each)
- **Scope**: Single module, mocked dependencies
- **Coverage**: High (target: ≥70% code coverage)
- **Examples**: Config validation, filename sanitization, URL normalization

### Integration Tests

- **Purpose**: Test interactions between multiple modules/components (component interactions, data flow)
- **Speed**: Moderate (< 5s each for fast tests)
- **Scope**: Multiple modules working together, real internal implementations
- **Entry Point**: Component-level (functions, classes, not user-facing APIs)
- **I/O Policy**:
  - **Allowed**: Real filesystem I/O (temp directories), real component interactions
  - **Mocked**: External services (HTTP APIs, external APIs) - mocked for speed/reliability
  - **Mocked**: All ML/AI models and APIs (Whisper, spaCy, transformers, OpenAI, Gemini, Ollama, etc.) -- real ML/AI is E2E only
  - **Optional**: Local HTTP server for HTTP client testing in isolation
- **Coverage**: Critical paths and edge cases, component interactions
- **Examples**: Provider factory with mocked ML, RSS parser to Episode to Provider to File output, HTTP client with local test server
- **Key Distinction**: Tests how our components wire together, not complete user workflows. ML/AI boundaries are always mocked. `@pytest.mark.ml_models` must not appear on integration tests.

### End-to-End Tests

- **Purpose**: Test complete user workflows from entry
  point to final output (CLI commands, library API
  calls, service API calls)
- **Speed**: Slow (< 60s each, may be minutes for
  full workflows)
- **Scope**: Full pipeline from entry point to output,
  real HTTP client, real data files, real ML models
- **Entry Point**: User-level (CLI commands,
  `run_pipeline()`, `service.run()`)
- **I/O Policy**:
  - **Allowed**: Real HTTP client with local HTTP
    server (no external network), real filesystem I/O,
    real data files
  - **Real implementations**: Use actual HTTP
    clients (no mocking), real file operations, real
    model loading
  - **Real ML models**: Use real Whisper, spaCy,
    and Transformers models (NO mocks)
  - **Real data files**: RSS feeds, transcripts,
    audio files from `tests/e2e/fixtures/` (`e2e_http_server.py`, `openai_mock.py`, `gemini_mock_client.py`)
  - **No external network**: All HTTP calls go to
    local server (network guard prevents external
    calls)
  - **No mocks**: E2E tests use real
    implementations throughout (no Whisper mocks,
    no ML model mocks)
- **Provider E2E tests**: Dedicated E2E test files
  exist for each provider, among them:
  `test_ml_models_e2e.py`,
  `test_map_reduce_strategies_e2e.py` (MAP-REDUCE reduce strategies),
  `test_openai_provider_e2e.py`,
  `test_gemini_provider_e2e.py`,
  `test_anthropic_provider_e2e.py`,
  `test_mistral_provider_e2e.py`,
  `test_deepseek_provider_e2e.py`,
  `test_grok_provider_e2e.py`,
  `test_ollama_provider_e2e.py`, `test_groq_provider_e2e.py`,
  `test_deepgram_provider_e2e.py`, `test_tailnet_dgx_e2e.py`. LLM providers use
  mock API endpoints served by the E2E HTTP server.
- **Coverage**: Complete user workflows,
  production-like scenarios
- **Examples**: CLI command
  (`podcast-scraper <rss_url>`) → Full pipeline →
  Output files, Library API
  (`run_pipeline(config)`) → Full pipeline →
  Output files
- **Key Distinction**: Tests complete user workflows
  with real implementations. NO mocks allowed — tests
  the system as users would use it.

### Pipeline and provider validation sweeps

Cost-bearing validation (every provider across summary, KG and bridge on a held-out dataset,
transcription sweeps) is not a Makefile target of this repository and does not run in CI. The
research data and harness live in the private eval repository, mounted per
[EVAL_RESEARCH_MOUNT.md](../guides/EVAL_RESEARCH_MOUNT.md). What stays here is the admission
gate in `src/podcast_scraper/enrichment/eval/` (runtime, not research) and the E2E tests.

### Browser UI E2E (Playwright) {#browser-ui-e2e-playwright}

The **Workbench** (`web/workbench/`) adds **browser-level** regression tests using
**Playwright** (TypeScript, Firefox project). This is **not** a fourth pytest marker: specs live in
`web/workbench/e2e/` and run via **`make test-ui-e2e`** (or `npm run test:e2e` in that
directory).

| Aspect | Browser UI E2E (Playwright) | pytest E2E (`tests/e2e/`) |
| ------ | ----------------------------- | ------------------------- |
| **Runner** | `@playwright/test` | pytest |
| **Entry point** | Browser → Vue SPA | CLI, `run_pipeline()`, `service.run()` |
| **Typical proof** | Layout, Cytoscape graph shell, search UI, a11y/keyboard, offline fixtures | Full pipeline, providers, disk artifacts |
| **Local server** | Playwright `webServer` starts a real API (or reuses one already serving, such as the container from `e2e/run-local-stack.sh`) and **Vite** on **127.0.0.1:5174** | `e2e_server` fixture (RSS/audio/transcripts + LLM mocks) |
| **In `make test`?** | No | Yes |
| **CI** | Job **`viewer-e2e`** (`.github/workflows/python-app.yml`, with a Postgres service); runs when the Workbench or what it runs against changes, always on main | `test-e2e`, `test-e2e-fast`, etc. |

The Workbench's **own** (TypeScript) test stack has more layers than this single
browser tier; the operator run-map — every tier, command, and corpus — lives in
**[`web/workbench/TESTING.md`](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/TESTING.md)**.
In short:

- **Vitest unit + component** (`src/**/*.test.ts`; `@vue/test-utils` for `.vue`
  mounts) under a v8 **coverage gate** (#914 — thresholds in `vite.config.ts`,
  enforced by the CI `viewer-unit` job), a UI-coverage track parallel to the
  Python coverage gate.
- **Graph label collision** is covered by unit tests for the `cyGraphLabelCollision` helper
  (`src/utils/cyGraphLabelCollision.test.ts`; labels that would overlap get the `graph-label-collides` class and are hidden).
  The graph handoff state
  machine (ADR-094) has its matrix rows under `e2e/handoff/` and `e2e/handoff-production/`.
- **Tier-3 real-corpus validation walk** (`make ci-ui-validation CORPUS=…` via
  `playwright.validation.config.ts`) — drives a live `make serve` stack against a
  real corpus or the in-repo **synthetic validation corpus**
  (`tests/fixtures/viewer-validation-corpus/`; see
  [VIEWER_VALIDATION_CORPUS.md](https://github.com/chipi/podcast_scraper/blob/main/tests/fixtures/VIEWER_VALIDATION_CORPUS.md)
  and [`e2e/validation/README.md`](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/validation/README.md)).
  Per RFC-086, a bug it surfaces must land a **Tier-2 matrix row** under
  `e2e/handoff-production/` before the fix PR merges.

**Python API for the Workbench** (`GET /api/search`, `/api/corpus/*`,
`POST /api/index/rebuild`, etc.) is validated at two pytest layers:

- **Unit:** `tests/unit/podcast_scraper/server/` -- pure logic tests (`test_corpus_catalog.py`,
  `test_index_staleness.py`, `test_pathutil.py`, etc.) that do **not** import FastAPI or any
  non-`[dev]` package. These run in CI `test-unit` which installs `.[dev]` only.
- **Integration:** `tests/integration/server/` -- wired `create_app` with real filesystem layouts,
  `TestClient`, and no mocking of route internals (e.g. `test_server_api.py`,
  `test_viewer_corpus_library.py`, `test_index_rebuild.py`, `test_index_rebuild_gate.py`,
  `test_viewer_index_stats.py`). CI integration jobs install `.[dev,ml,llm]`.

### Unit tests and optional extras (`pyproject`) {#unit-tests-and-optional-extras-pyproject}

**Contract for `tests/unit/`:**

1. **Never require any non-`[dev]` extra** (`[ml]`, `[llm]`, etc.).
   Real LanceDB, Whisper, spaCy, **FastAPI `TestClient` / `create_app`**, httpx, cloud SDKs, etc. belong in **integration** or
   **E2E** tests (with the workflow installing the right extras). Use **mocks**,
   **`sys.modules` stubs**, or **lazy imports** in unit tests.
2. **`[dev]`** is the **only baseline** for `tests/unit/`. CI `test-unit` installs
   `pip install -e .[dev]` only. Anything declared under `[project.optional-dependencies].dev`
   in `pyproject.toml` (and its transitive wheels) is allowed; nothing else.
3. **Do not use `pytest.importorskip()` in `tests/unit/`** to guard non-`[dev]` imports.
   It causes silent skips in CI, meaning the test never validates anything. If a test needs
   FastAPI, httpx, lancedb, torch, etc., move it to `tests/integration/` where CI installs
   the full extras (`.[dev,ml,llm]`). Do not pull ML into unit tests -- keep
   LanceDB / torch / spacy out of `tests/unit/` except via mocks.

**Verification (two complementary scripts, both in `make ci` / `make ci-fast`):**

- `scripts/tools/check_unit_test_imports.py` (`make check-unit-imports`) -- ensures key
  library modules import without the heavy ML stack at import time.
- `scripts/tools/check_test_policy.py` (`make check-test-policy`) -- enforces the
  3-tier ML/AI boundary policy across the test corpus: no `pytest.importorskip()` in
  unit tests (U1), no `*_AVAILABLE` skip guards in unit tests (U2), no
  `@pytest.mark.ml_models` in integration tests (I1), and no empty test files (G1).
  Run with `--fix-hint` for remediation suggestions.

The same `[dev]`-only assumption applies to the full `pytest tests/unit/` job on CI.

**Detail:** [Unit Testing Guide -- Pyproject extras](../guides/UNIT_TESTING_GUIDE.md#pyproject-extras-what-unit-tests-may-depend-on).
Use **Playwright** when the risk is **client rendering or interaction**, not when a pure JSON
contract change is enough.

**References:** [Polyglot repository guide](../guides/POLYGLOT_REPO_GUIDE.md) (root vs `web/workbench/`),
[Testing Guide — Browser E2E](../guides/TESTING_GUIDE.md#browser-e2e-workbench),
[E2E Testing Guide — Playwright](../guides/E2E_TESTING_GUIDE.md#browser-e2e-playwright),
[ADR-066](../adr/ADR-066-playwright-for-ui-e2e-testing.md),
[Workbench README](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md).

## Decision Criteria

The decision questions above provide a quick way to determine test type. For critical path prioritization, see [Critical Path Testing Guide](../guides/CRITICAL_PATH_TESTING_GUIDE.md). For detailed implementation guidelines, see [Testing Guide](../guides/TESTING_GUIDE.md).

**Quick Reference:**

- **Unit Test**: Single function/module in isolation, all dependencies mocked, `[dev]` only
- **Integration Test**: Multiple components working together, real internal implementations, all ML/AI mocked
- **E2E Test**: Complete user workflow from entry point to output, real HTTP client, real data files, real ML models (the only place for real ML/AI)
- **Browser UI E2E (Playwright)**: Vue Workbench behavior in a real browser; see [Browser UI E2E (Playwright)](#browser-ui-e2e-playwright) and [Testing Guide — Browser E2E](../guides/TESTING_GUIDE.md#browser-e2e-workbench)

**Critical Path Priority**: If your test covers the critical path (RSS → Parse → Download/Transcribe → NER → Summarization → Metadata → Files), prioritize it. See [Critical Path Testing Guide](../guides/CRITICAL_PATH_TESTING_GUIDE.md) for details.

## Test Categories

### 1. Unit Tests

#### Configuration & Validation (`config.py`)

- **RFC-008**: Validate coercion logic, error messages, alias handling
- **RFC-007**: Test argument parsing edge cases (invalid speaker counts, unknown config keys)
- **Test Cases**:
  - Type coercion (string → int, validation failures)
  - Config file loading (JSON/YAML, invalid formats)
  - Default value application
  - Alias resolution (`rss` vs `rss_url`)

#### Filesystem Operations (`filesystem.py`)

- **RFC-004**: Sanitization edge cases, output derivation logic
- **Test Cases**:
  - Filename sanitization (special characters, reserved names)
  - Output directory derivation and validation
  - Run suffix generation
  - Path normalization across platforms

#### RSS Parsing (`rss_parser.py`)

- **RFC-002**: Varied RSS shapes, namespace differences, missing attributes
- **Test Cases**:
  - Namespace handling (Podcasting 2.0, standard RSS)
  - Relative URL resolution
  - Missing optional fields
  - Malformed XML handling
  - Edge cases (uppercase tags, mixed namespaces)

#### Transcript Downloads (`downloader.py`, `episode_processor.py`)

- **RFC-003**: Extension derivation edge cases
- **Test Cases**:
  - URL normalization (encoding, special characters)
  - Extension inference (from URL, Content-Type, declared type)
  - HTTP retry logic (unit test with mocked responses)
  - Transcript type preference ordering

#### Whisper Integration (`providers/ml/whisper_utils.py`)

- **RFC-005**: Mock Whisper library, loading paths, error handling
- **RFC-006**: Screenplay formatting with synthetic segments
- **Test Cases**:
  - Model loading (success, missing dependency, invalid model)
  - Screenplay formatting (gap handling, speaker rotation, aggregation)
  - Language parameter propagation
  - Model selection logic (`.en` variants for English)

#### Progress Reporting (`progress.py`)

- **RFC-009**: Noop factory, `set_progress_factory` behavior
- **Test Cases**:
  - Factory registration and replacement
  - Progress update calls
  - Context manager behavior

#### Speaker Detection - RFC-010

- **RFC-010**: NER extraction scenarios, host/guest distinction
- **Test Cases**:
  - Title-only detection (`"Alice interviews Bob"`)
  - Description-rich detection (multiple guest names)
  - Feed-level host inference
  - CLI override precedence
  - spaCy missing/disabled scenarios
  - Name capping when too many detected

#### Summarization (`summarizer.py`) - RFC-012

- **RFC-012**: Local transformer model integration, summary generation with map-reduce strategy
- **Test Cases**:
  - Model selection (explicit, auto-detection for MPS/CUDA/CPU)
  - Model loading and initialization on different devices
  - **Model integration tests** (marked as `@pytest.mark.slow` and `@pytest.mark.integration`):
    - Verify all models in `DEFAULT_SUMMARY_MODELS` can be loaded when configured
    - Test each model individually: `bart-large`, `bart-small`, `long`, `long-fast`
    - Catch dependency issues (e.g., missing protobuf for PEGASUS models)
    - Verify model and tokenizer are properly initialized
    - Test model unloading after loading
  - **Map-reduce strategy**:

```text
    - Map phase: chunking (word-based and token-based), chunk summarization
    - Reduce phase decision logic: single abstractive (≤800 tokens), mini map-reduce (800-4000 tokens), extractive (>4000 tokens)
    - Mini map-reduce: re-chunking combined summaries into 3-5 sections (650 words each), second map phase (summarize each section), final abstractive reduce
    - Extractive fallback behavior for extremely large combined summaries
```

- Summary generation with various text lengths
- Key takeaways extraction
- Text chunking for long transcripts
- Safe summarization error handling (OOM, missing dependencies)
- Memory optimization (CUDA/MPS)
- Model unloading and cleanup
- Integration with metadata generation pipeline

### Provider System (RFC-013, RFC-029)

- **RFC-013/RFC-029**: Protocol-based provider
  architecture for transcription, speaker detection,
  and summarization with unified providers (the table lists the original nine).
- **Provider Coverage**: Each provider has a
  consistent test structure:

| Provider | Unit Tests | Integration | E2E |
| --- | --- | --- | --- |
| MLProvider | — | `test_ml_provider.py`, `test_ml_provider_lifecycle.py` | `test_ml_models_e2e.py` |
| OpenAIProvider | `test_openai_chat_transport_timeout.py`, `test_openai_kg_json_retry.py`, `test_openai_token_kwarg.py` | `test_openai_provider.py`, `test_openai_factory.py`, `test_openai_provider_lifecycle.py` | `test_openai_provider_e2e.py` |
| GeminiProvider | `test_transcript_prefix_gemini.py` | `test_gemini_factory.py`, `test_gemini_provider_lifecycle.py` | `test_gemini_provider_e2e.py` |
| AnthropicProvider | `test_transcript_prefix_anthropic.py` | `test_anthropic_factory.py`, `test_anthropic_provider_lifecycle.py` | `test_anthropic_provider_e2e.py` |
| MistralProvider | — | `test_mistral_provider.py`, `test_mistral_factory.py`, `test_mistral_provider_lifecycle.py` | `test_mistral_provider_e2e.py` |
| DeepSeekProvider | `test_deepseek_reasoning_budget.py` | `test_deepseek_provider.py` | `test_deepseek_provider_e2e.py` |
| GrokProvider | — | `test_grok_providers.py`, `test_grok_factory.py`, `test_grok_provider_lifecycle.py` | `test_grok_provider_e2e.py` |
| OllamaProvider | — | `test_ollama_providers.py`, `test_ollama_factory.py`, `test_ollama_provider_lifecycle.py` | `test_ollama_provider_e2e.py` |
| TailnetDgxWhisper | `test_tailnet_dgx_whisper.py` | (covered by unit + e2e) | `test_tailnet_dgx_e2e.py` |

- **Provider Capabilities**: `test_capabilities.py`
  (unit) and `test_capabilities_e2e.py` (E2E) test
  `ProviderCapabilities` — which providers support
  which features (JSON mode, tool calls, streaming).

- **Test Cases**:
  - **Unit Tests (Standalone Provider)**: Each
    provider tested directly with all dependencies
    mocked. Tests: creation, initialization, protocol
    method implementation, error handling, cleanup,
    configuration validation.
  - **Unit Tests (Factory)**: Factory tests verify
    correct provider instantiation per config,
    protocol compliance, error handling.
  - **Unit Tests (Lifecycle)**: Provider lifecycle
    tests verify initialization, cleanup,
    resource management.
  - **Integration Tests**: Real provider
    implementations with mocked external services.
    Tests: provider factory, protocol compliance,
    component interactions, provider switching, error
    handling in workflow context.
  - **E2E Tests**: Real providers in full pipeline.
    LLM providers use E2E server mock endpoints.
    MLProvider uses real ML models (Whisper, spaCy,
    Transformers). Tests: complete workflows,
    error scenarios (API failures, rate limits).

#### Cross-cutting provider E2E (ADR-100 / ADR-105)

These suites exercise the provider-cross-cutting
`providers/guardrails/` and `providers/resilience/` layers against the
shared mock server, independent of the per-provider happy-path E2E above.
They exist because the per-provider e2e suites
only cover the happy path and would silently miss regressions in
either the guardrail wiring or the wrap-into-`ProviderRuntimeError`
trap (see [ADR-100 §A](../adr/ADR-100-response-shape-guardrails-for-cloud-llm-providers.md#a-the-except-guardrailviolation-raise-clause)).

| Suite | Coverage |
| --- | --- |
| `tests/e2e/test_cloud_guardrails_e2e.py` | Each cloud provider's `summarize()` against an injected `200 OK + bad-shape` response from the mock server; asserts `GuardrailViolation` propagates raw (not wrapped). Empty content, thinking-prose, `finish_reason=length` per provider. |
| `tests/e2e/test_cloud_resilience_e2e.py` | Each cloud provider's `summarize()` against an injected permanent 5xx; asserts `ProviderRuntimeError` surfaces with the right provider/stage tag. |
| `tests/e2e/test_ollama_guardrails_and_resilience_e2e.py` | The same checks for Ollama's `summarize()`: empty content and thinking-prose raise `GuardrailViolation`, permanent 5xx surfaces `ProviderRuntimeError`, transient 5xx recovers, a tight client timeout surfaces. |
| `tests/e2e/test_cloud_guardrails_fallback_e2e.py` | A guardrail violation on the primary provider reaches `FallbackAwareSummarizationProvider`, and the fallback provider's response is what returns. |
| `tests/e2e/test_tailnet_dgx_e2e.py` | Self-hosted whisper / diarize equivalents: 5xx → cloud-fallback, watchdog-hang → cloud-fallback, guardrail-violation → cloud-fallback. |
| `tests/integration/podcast_scraper/test_e2e_mock_server_guardrail_injection.py` | The `inject_violation` / `_pop_injected_violation` / `clear_violations` class methods on the mock server itself, isolated from any provider. |
| `tests/unit/podcast_scraper/providers/test_cloud_guardrails_wiring.py` | Per-provider wiring smoke-tests for `check_chat_response` at each call site, using fake SDK response objects. Catches a guardrail wired with the wrong `service=` label or wrong content path. |
| `tests/unit/podcast_scraper/providers/test_resilience_and_guardrails.py` | Unit-level coverage of the `providers/resilience/` + `providers/guardrails/` packages themselves: `CircuitBreaker` state machine, `hardened_http_client` socket options, helper return shapes. |

When you wire a new chat-completion provider, add it to
`test_cloud_guardrails_e2e.py` and `test_cloud_resilience_e2e.py` (one
test class per provider, ~15 lines). See
[PROVIDER_IMPLEMENTATION_GUIDE.md — Response-shape guardrails](../guides/PROVIDER_IMPLEMENTATION_GUIDE.md#response-shape-guardrails-adr-105-adr-100)
for the wiring template.

### Prompt Management (RFC-017)

- **Prompt Store**: `test_prompt_store.py` (unit)
  tests versioned Jinja2 prompt template management.
- **Test Cases**:
  - Template loading per provider/task/version
  - Jinja2 variable rendering
  - Missing template error handling
  - Template version selection
  - The LLM providers have prompt directories
    (`prompts/<provider>/ner/`, `summarization/`)
  - Template validation (syntax, required variables)

#### Service API (`service.py`)

- **Public API**: Service interface for daemon/non-interactive use
- **Test Cases**:
  - `ServiceResult` dataclass (success/failure states, attributes)
  - `service.run()` with valid Config (success path)
  - `service.run()` with logging configuration
  - `service.run()` exception handling (returns failed ServiceResult)
  - `service.run_from_config_file()` with JSON config
  - `service.run_from_config_file()` with YAML config
  - `service.run_from_config_file()` with missing file (returns failed ServiceResult)
  - `service.run_from_config_file()` with invalid config (returns failed ServiceResult)
  - `service.run_from_config_file()` with Path objects
  - `service.main()` CLI entry point (success/failure exit codes)
  - `service.main()` version flag handling
  - `service.main()` missing config argument handling
  - Service API importability via `__getattr__`
  - ServiceResult equality and string representation
  - Integration with public API (`Config`, `load_config_file`, `run_pipeline`)

#### Reproducibility & Operational Hardening (Issue #379)

- **Determinism**: Seed-based reproducibility for `torch`, `numpy`, and `transformers`. Test that seeds are set correctly and outputs are consistent across runs.
- **Run Tracking**: Test run manifest creation (system state capture), run summary generation (manifest + metrics), and episode index generation (episode status tracking).
- **Failure Handling**: Test `--fail-fast` and `--max-failures` flags, episode failure tracking in metrics, and exit code behavior.
- **Retry Policies**: Test exponential backoff retry for transient errors (network failures, model loading errors), retry counts and delays, and fallback to cache clearing.
- **Timeout Enforcement**: Test transcription and summarization timeout enforcement, timeout error handling, and timeout configuration.
- **Security**: Test path validation (directory traversal prevention), model allowlist validation, safetensors format preference, and `trust_remote_code=False` enforcement.
- **Structured Logging**: Test JSON log formatting, log aggregation compatibility, and structured log fields.
- **Diagnostics**: Test `doctor` command checks (Python version, ffmpeg, write permissions, model cache, network connectivity).

**For detailed unit test execution commands, test file descriptions, fixtures, requirements, and coverage, see [Unit Testing Guide](../guides/UNIT_TESTING_GUIDE.md).**

### 2. Integration Tests

#### CLI Integration (`cli.py` + `workflow/`)

- **RFC-001**: Success, dry-run, concurrency edge cases, error handling
- **RFC-007**: CLI happy path, invalid args, config file precedence
- **Test Cases**:
  - CLI argument parsing → Config validation → pipeline execution
  - Config file loading and precedence (CLI > config file)
  - Dry-run mode (no disk writes)
  - Error handling and exit codes
  - Dependency injection hooks (`apply_log_level_fn`, `run_pipeline_fn`)

#### Workflow Orchestration (`workflow/`)

- **RFC-001**: End-to-end coordination, concurrency, cleanup
- **Test Cases**:
  - RSS fetch → episode parsing → transcript download → file writing
  - Concurrent transcript downloads (ThreadPoolExecutor)
  - Whisper job queuing and sequential processing
  - Temp directory cleanup
  - Skip-existing and clean-output flags

#### Episode Processing (`episode_processor.py`)

- **RFC-003**: HTTP response simulation with various headers
- **RFC-004**: Directory management interactions
- **Test Cases**:
  - Transcript download with various formats (VTT, SRT, JSON)
  - Media download for Whisper transcription
  - File naming and storage
  - Error handling (network failures, missing files)

#### Config + CLI + Workflow

- **RFC-008**: CLI + config files → Config instantiation
- **Test Cases**:
  - Config file loading → validation → pipeline execution
  - Config override precedence
  - Invalid config error handling

#### Whisper + Screenplay Formatting

- **RFC-006**: Screenplay flags → formatting → file output
- **RFC-010**: Detected speaker names → screenplay formatting
- **Test Cases**:
  - Whisper transcription → screenplay formatting with detected names
  - Speaker name override precedence
  - Language-aware model selection

**For detailed integration test execution commands, test file descriptions, fixtures, requirements,
and coverage, see [Integration Testing Guide](../guides/INTEGRATION_TESTING_GUIDE.md).**

### 3. End-to-End Tests

#### E2E Test Coverage Goals

**Critical Path Priority**: The critical path must have E2E tests for all three entry points
(CLI, Library API, Service API). See
[Critical Path Testing Guide](../guides/CRITICAL_PATH_TESTING_GUIDE.md) for details.

**Every major user-facing entry point should have at least one E2E test:**

1. **CLI Commands** - Each main CLI command should have E2E tests
2. **Library API Endpoints** - Each public API function should have E2E tests
3. **Critical User Scenarios** - Important workflows should have E2E tests

**What Doesn't Need E2E Tests:**

- Not every CLI flag combination needs an E2E test
- Every possible configuration value (tested in integration/unit tests)
- Edge cases in specific components (tested in integration tests)

**Rule of Thumb**: E2E tests should cover "as a user, I want to..." scenarios, not every possible configuration combination.

**For detailed E2E test execution commands and implementation, see [E2E Testing Guide](../guides/E2E_TESTING_GUIDE.md).**

### Pytest E2E vs HTTP integration vs browser E2E (Playwright)

This section is about **roles**, so future changes do not confuse “we have a test” with “we closed
the loop at the right layer.”

| Layer | What it is | What it proves |
| ----- | ---------- | -------------- |
| **pytest E2E** (`tests/e2e/`, `pytest`, `@pytest.mark.e2e`) | Full workflows from **user-facing Python entry points** (CLI subprocess, `run_pipeline`, service-style runs, E2E HTTP **client** against the **E2E fixture server**). | That the **Python product path** from entry to artifacts behaves end-to-end for the scenarios we care about. **Coverage** for this job uses the **full** `podcast_scraper` package (see `pyproject.toml` `[tool.coverage.run]`); there is **no** subtree `omit` file tuned to make the percentage look higher. |
| **HTTP integration** (`tests/integration/server/`, FastAPI **TestClient** or similar) | Request/response and route wiring **in the Python process**, often without a separate long-lived server or browser. | Server modules, auth/middleware shapes, and API contracts **efficiently**. It is **not** a substitute for **pytest E2E** when the requirement is “operator/user ran the real CLI or full pipeline and this capability fired.” |
| **Browser UI E2E (Playwright)** | Real browser against the **Vue** dev server and a real API; specs under `web/workbench/e2e/`. | **UI** behavior (a11y strings, graph shell, client-side merge). It does **not** execute the pytest suite and does **not** give a pass on **pytest E2E** obligations for Python-only capabilities. |

**Policy (Python focus):** **Playwright is not an excuse** to skip pytest E2E or to shrink pytest E2E
coverage expectations for Python packages such as `server/`, `search/`, or `gi/`. If a **key
capability** must be proven at the **pytest E2E** layer, add or extend **`tests/e2e/`** (and expect
the **full-tree** E2E coverage percentage to rise as those paths execute). The **combined**
coverage gate (~70%) and integration jobs still matter; they complement E2E rather than replacing
it for that bar.

See also [Testing Guide — coverage thresholds](../guides/TESTING_GUIDE.md#coverage-thresholds) and
[Browser UI E2E (Playwright)](#browser-ui-e2e-playwright).

### E2E Test Tiers (Code Quality vs Data Quality)

E2E tests are organized into two tiers to balance fast CI feedback with
comprehensive validation. (The previous "Tier 2: Data Quality" tier was
retired — its concerns moved to the private eval repository, with versioned
silver references, byte-for-byte reproducible materialized inputs, and pairwise
LLM judging; see [EVAL_RESEARCH_MOUNT.md](../guides/EVAL_RESEARCH_MOUNT.md).)

| Tier | Purpose | Episodes | Models | When | Makefile Target |
| ---- | ------- | -------- | ------ | ---- | --------------- |
| **Tier 1: Fast** | Code quality, critical path | 1 | Test (tiny/base) | Every PR | `test-e2e-fast` |
| **Tier 2: Nightly Full** | Production validation | 15 (5×3) | Production (base, BART-large, LED-large) | Nightly | `test-nightly` |

**Tier 1: Fast E2E Tests** (`@pytest.mark.e2e` + `@pytest.mark.critical_path`)

- 1 episode per test for fast feedback
- Test models (Whisper tiny.en, BART-base, LED-base)
- Run on every PR and push to main
- Focus: Does the code work correctly?

**Tier 2: Nightly Full Suite** (`@pytest.mark.nightly`)

- 15 episodes across 5 podcasts (p01-p05)
- Production models (Whisper base, BART-large-cnn, LED-large-16384)
- Run in nightly builds only
- Focus: Production-quality validation with real models
- **Memory / CI:** `make test-nightly` runs sequentially (no pytest-xdist). Parallel
  execution was removed because exit-code mismatches triggered a fallback path that
  re-ran the full suite, doubling wall time from ~75 min to ~3 h. Sequential also
  avoids OOM on `ubuntu-latest` where two workers each loading Whisper + large HF
  models exceeded available RAM.

**Key Principle:** Code quality tests (Tier 1) run on every PR. Data quality and nightly tests
(Tiers 2-3) run only in nightly builds to avoid slowing down CI/CD feedback.

**LLM/OpenAI Exclusion:** Tests marked `@pytest.mark.llm` are excluded from nightly builds
(`-m "not llm"`) to avoid API costs. See issue #183.

## Test Infrastructure

### Test Framework

- **Primary**: pytest (with unittest compatibility)
- **Fixtures**: pytest fixtures for test setup and teardown
- **Markers**: pytest markers for test categorization

### Test database (Postgres)

App state (user accounts, ADR-169) lives in Postgres, so suites that touch it read
`PODCAST_TEST_DATABASE_URL` and fail with a "start the test database" message when it is unset.
`make test-db-up` starts one loopback-only `postgres:18` container per checkout
(`scripts/tools/test_db.sh`) and prints the URL to export; `make test-db-down` removes only that
container. `tests/_database.py` gives each pytest process (each xdist worker) its own database,
upgrades every plane to head and empties the kernel tables after every test. CI jobs `test-unit`,
`test-integration` and `test-integration-fast` run a Postgres service container
(`.github/workflows/python-app.yml`). Python is 3.12 (`requires-python = ">=3.12"`).

### Mocking Strategy

- **Unit Tests**: Mock all external dependencies (HTTP, ML models, file system, API clients).
  `[dev]` only -- no non-`[dev]` extras allowed.
- **Integration Tests**: Mock all external services (HTTP APIs, external APIs) and all ML/AI
  models and APIs (Whisper, spaCy, Transformers, OpenAI, Gemini, Ollama, etc.). Use real
  internal implementations (real providers, real Config, real workflow logic). Real ML/AI
  inference never happens at this layer.
- **E2E Tests**: Use real implementations (HTTP client, ML models, file system) with local test
  server. For API providers, use E2E server mock endpoints instead of direct API calls. ML models
  (Whisper, spaCy, Transformers) are REAL -- no mocks allowed. This is the only layer where
  `@pytest.mark.ml_models` is valid.

**Provider Testing Strategy (original nine providers; later ones follow the same pattern):**

- **Unit Tests (Standalone Provider)**: Each of the
  providers tested directly with all dependencies
  mocked (API clients, ML models). Dedicated test
  files: `test_<provider>_provider.py`,
  `_factory.py`, `_lifecycle.py`.
- **Unit Tests (Factory)**: Test factories create
  correct unified providers for each
  `<provider>_provider` config value. Verify protocol
  compliance, test factory error handling.
- **Integration Tests**: Per-provider integration
  files (`test_<provider>_providers.py`) use real
  provider implementations with mocked external
  services. All ML/AI models and APIs are mocked.
- **E2E Tests**: Per-provider E2E files
  (`test_<provider>_provider_e2e.py`) use E2E server
  mock endpoints for LLM providers, real ML models
  for MLProvider. This is the only layer with real ML.
- **Key Principle**: Always verify protocol
  compliance, not class names. All providers
  implement the same protocol interfaces.
- **Prompt Templates**: LLM providers load prompts
  via `PromptStore`. Unit tests mock `PromptStore`;
  integration/E2E tests use real templates.
- **Test Organization**: See
  the historical provider test-strategy WIP doc (removed — consolidated into this doc) for detailed
  test organization and separation.

### Test Organization

The test suite is organized into three main **pytest** categories, plus the **frontend** tree.
Each layer uses a different organizational axis:

- **`tests/unit/`** — Mirrors the `src/` tree 1:1 (find the test for any source file mechanically)
- **`tests/integration/`** — Organized by **domain subsystem** (providers, workflow, GI/KG, server, search, rss, etc.); cross-cutting tests stay in root. See [Integration Testing Guide — Directory Organization](../guides/INTEGRATION_TESTING_GUIDE.md#directory-organization)
- **`tests/e2e/`** — Flat by user scenario (CLI commands, service API, provider pipelines)
- **`web/workbench/src/**/*.test.ts`** — Vitest unit and component tests (`make test-ui`)
- **`web/workbench/e2e/`** — Playwright specs (`*.spec.ts`); **`web/workbench/playwright.config.ts`** — browser UI E2E (not collected by pytest)

### Test Markers

- `@pytest.mark.unit` - Unit tests (fast, isolated)
- `@pytest.mark.integration` - Integration tests (component interactions)
- `@pytest.mark.e2e` - End-to-end workflow tests
- `@pytest.mark.critical_path` - Critical path tests (run in fast suite)
- `@pytest.mark.serial` - Tests that must run sequentially (resource conflicts)
- `@pytest.mark.ml_models` - Requires ML dependencies (whisper, spacy, transformers) or uses real
  ML models

- `@pytest.mark.slow` - Slow-running tests
- `@pytest.mark.network` - Tests that hit external network
- `@pytest.mark.multi_episode` - Multi-episode tests (nightly)
- `@pytest.mark.nightly` - Comprehensive nightly tests (15 episodes, production models)
- `@pytest.mark.llm` - Tests using LLM APIs (excluded
  from nightly to avoid costs)
- `@pytest.mark.openai` - Tests using OpenAI API
  specifically (subset of llm)
- `@pytest.mark.app` - Consumer-app / server-route integration tests (auto-applied to
  `tests/integration/server/test_app_*.py`; part of the fast PR suite)

The full marker list is `[tool.pytest.ini_options].markers` in `pyproject.toml`.

**Execution Pattern**: Unit, integration and E2E runs are parallel with `-n <workers>` (worker count
from `scripts/tools/calculate_test_workers.py`). Unit tests run with
`--disable-socket --allow-hosts=127.0.0.1,localhost`; integration and E2E runs restrict hosts with
`--allow-hosts=127.0.0.1,localhost` (pytest-rerunfailures with xdist needs localhost sockets).

**For detailed test infrastructure information, see [Testing Guide](../guides/TESTING_GUIDE.md).**

## ML Quality Evaluation

Beyond functional testing, the project uses objective
metrics to evaluate the **quality** of ML-generated
outputs. These evaluations are performed using
dedicated scripts and a "golden" dataset.

### Evaluation Layers

| Layer | Focus | Metrics | Tools |
| :--- | :--- | :--- | :--- |
| **Cleaning** | Effective removal of ads/outro | Removal %, Brand detection | Automatic (via experiment runner) |
| **Summarization** | Accuracy and synthesis quality | ROUGE-1/2/L, Compression ratio | Automatic (via experiment runner) |
| **GIL** | Insight/quote extraction quality | Grounding rate, Quote verbatim %, Insight coverage | Per-provider comparison |

### Golden Datasets

Evaluation is performed against human-verified ground
truth data kept in the private eval repository (see
[EVAL_RESEARCH_MOUNT.md](../guides/EVAL_RESEARCH_MOUNT.md)), not in this one. That dataset is
versioned and frozen to provide a stable baseline for
comparison.

**GIL Golden Dataset**: A golden dataset for GIL
evaluation includes human-annotated insights,
quotes, and grounding links for a representative
set of episodes. This enables comparison across
extraction tiers (ML-only, Hybrid, Cloud LLM).

### Continuous Improvement

Quality evaluation is integrated into the
**[AI Quality & Experimentation Platform](../prd/PRD-007-ai-quality-experiment-platform.md)**
(PRD-007), which uses these metrics to gate new model
deployments and configuration changes.

## CI/CD Integration

### Continuous Integration Strategy

The CI/CD pipeline (GitHub Actions) implements a multi-layered validation strategy to balance fast feedback with comprehensive quality control.

#### 1. Every Pull Request (Per-Commit Feedback)

- **lint**: Fast formatting, code linting, markdown
  linting, and type checking (~2 min)
- **test-unit**: All unit tests with coverage,
  verified network isolation (~3-5 min)
- **test-integration-fast**: Critical path integration
  tests using test ML models (~5-8 min)
- **test-e2e-fast**: Critical path E2E tests (Tier 1)
  using test ML models (~8-12 min)
- **viewer-unit**: Vitest unit and component tests for `web/workbench` (`make test-ui`)
- **viewer-e2e**: Playwright tests for `web/workbench` (`make test-ui-e2e`; Firefox; Vite on 5174; Postgres service)
- **build**: Package build validation (~2 min)
- **docs**: Documentation build validation (~3 min)

#### 2. Main Branch & Release Branches (Full Validation)

- **Unified Coverage**: Combines unit, integration,
  and E2E coverage reports into a single artifact.
- **test-integration**: Complete integration test
  suite.
- **test-e2e**: Complete E2E test suite (Tier 1).
- **Automated Metrics**: Collection of test health,
  code quality, and pipeline performance metrics.
- **Unified Dashboard**: Deployment of the
  [Metrics Dashboard](../ci/METRICS.md) to GitHub Pages.

#### 3. Nightly Comprehensive (Deep Analysis)

- **nightly-viewer-unit** / **nightly-viewer-e2e**: Workbench Vitest (parallel with unit) and
  Playwright after pytest E2E — same layout as `python-app.yml`; run on every scheduled/manual
  nightly (no path filters).
- **nightly-only-tests**: Full validation (Tier 3) using production-quality ML models (Whisper base, BART-large, LED-large).
- **Data Quality (Tier 2)**: Volume validation with multiple episodes.
- **Module Dependency Analysis**: Automated graph generation and coupling analysis.
- **Trend Tracking**: Historical metrics accumulation for long-term health monitoring.

#### Test Execution Pattern

- **Parallel Execution**: Most jobs run in parallel with reserved cores for system stability (`auto - 2`).
- **Flaky Test Resilience**: Unit, integration, and E2E jobs in GitHub Actions use automatic reruns (`--reruns 2 --reruns-delay 1`) alongside `pytest-json-report` where JSON is emitted.
- **Network Isolation**: Enforced via `pytest-socket` across all test tiers.
- **LLM Exclusion**: API-based tests (OpenAI) are excluded from nightly runs to avoid costs.

**For detailed test execution commands, parallel execution, and coverage configuration, see [Testing Guide](../guides/TESTING_GUIDE.md).**

## Testing Patterns

### Dependency Injection

- **CLI Testing**: Use `cli.main()` override callables (`apply_log_level_fn`, `run_pipeline_fn`, `logger`)
- **Workflow Testing**: Mock `run_pipeline` for CLI-focused tests
- **Benefit**: Test CLI behavior without executing full pipeline

### Mocking External Dependencies

- **HTTP**: Mock `requests.Session` and responses (unit/integration tests), use E2E server for E2E tests
- **Whisper**: Mock `whisper.load_model()` and `whisper.transcribe()` (unit and integration tests), use real models (E2E tests only)
- **ML Dependencies (spacy, torch, transformers)**:
  - **Unit Tests**: Must **not** require the **`[ml]`** extra -- mock or stub (`sys.modules`) before
    importing dependent modules; see [Unit tests and optional extras](#unit-tests-and-optional-extras-pyproject).
  - **Integration Tests**: Always mocked -- real ML inference is E2E only
  - **Verification**: CI runs `scripts/tools/check_unit_test_imports.py` (import-time check) and `scripts/tools/check_test_policy.py` (3-tier boundary rules) to ensure unit tests stay `[dev]`-only and ML models stay in E2E
- **File System**: Use `tempfile` for isolated test environments
- **API Providers** (OpenAI, Gemini, Anthropic,
  Mistral, DeepSeek, Grok, Ollama):
  - **Unit Tests**: Mock API clients (e.g., `OpenAI`,
    `genai`, `anthropic.Anthropic` classes)
  - **Integration Tests**: Mock API clients or use
    E2E server mock endpoints
  - **E2E Tests**: Use E2E server mock endpoints
    (real HTTP client, mock API responses). Dedicated
    mock fixtures: `openai_mock.py`,
    `gemini_mock_client.py`

### Test Isolation

- Each test uses `tempfile.TemporaryDirectory` for output
- Tests clean up after themselves
- No shared state between tests
- Mock external services (HTTP, file system)
- No network calls in unit tests (enforced by pytest plugin)
- No filesystem I/O in unit tests (enforced by pytest plugin, except tempfile operations)

### Error Testing

- Test validation errors (invalid config, malformed RSS)
- Test network failures (timeouts, connection errors)
- Test missing dependencies (Whisper, spaCy unavailable)
- Test edge cases (empty feeds, missing transcripts, invalid URLs)

## Test Requirements by Module

### `cli.py`

- [ ] Argument parsing (valid, invalid, edge cases)
- [ ] Config file loading and precedence
- [ ] Error handling and exit codes
- [ ] Dependency injection hooks
- [ ] Version flag behavior

### `config.py`

- [ ] Type coercion and validation
- [ ] Default value application
- [ ] Config file loading (JSON/YAML)
- [ ] Alias resolution
- [ ] Error messages

### `workflow/` (`orchestration.py`, `stages/`)

- [ ] Pipeline orchestration
- [ ] Concurrent downloads
- [ ] Whisper job queuing
- [ ] Cleanup operations
- [ ] Dry-run mode

### `rss/` (`parser.py`)

- [ ] RSS parsing (various formats)
- [ ] Namespace handling
- [ ] URL resolution
- [ ] Episode creation
- [ ] Error handling (malformed XML)

### `downloader.py`

- [ ] HTTP session configuration
- [ ] Retry logic
- [ ] URL normalization
- [ ] Streaming downloads
- [ ] Error handling

### `episode_processor.py`

- [ ] Transcript download
- [ ] Media download
- [ ] File naming
- [ ] Whisper job creation
- [ ] Error handling

### `filesystem.py`

- [ ] Filename sanitization
- [ ] Output directory derivation
- [ ] Run suffix generation
- [ ] Path validation

### `providers/ml/whisper_utils.py`

- [ ] Model loading
- [ ] Transcription invocation
- [ ] Screenplay formatting
- [ ] Language handling
- [ ] Error handling (missing dependency)

### Speaker detection (RFC-010)

- [ ] NER extraction
- [ ] Host/guest distinction
- [ ] CLI override precedence
- [ ] Fallback behavior
- [ ] Caching logic

### `progress.py`

- [ ] Factory registration
- [ ] Progress updates
- [ ] Context manager behavior

### `summarizer.py` (RFC-012)

- [x] Model selection logic (explicit, auto-detection for MPS/CUDA/CPU)
- [x] Model loading and initialization
- [x] **Model integration tests** (all models in `DEFAULT_SUMMARY_MODELS` can be loaded)
- [ ] Summary generation
- [ ] Key takeaways generation
- [x] Text chunking for long transcripts
- [ ] Safe summarization with error handling
- [ ] Memory optimization (CUDA/MPS)
- [x] Model unloading
- [ ] Integration with metadata generation

### `service.py` (Public API)

- [x] `ServiceResult` dataclass
- [x] `service.run()` with valid Config
- [x] `service.run()` with logging configuration
- [x] `service.run()` exception handling
- [x] `service.run_from_config_file()` JSON/YAML
- [x] `service.run_from_config_file()` error cases
- [x] `service.main()` CLI entry point
- [x] `service.main()` version/missing config
- [x] Service API importability via `__getattr__`
- [x] ServiceResult equality and string repr
- [x] Integration with public API

### `providers/` (the original nine; later providers follow the same pattern)

- [x] MLProvider: unit, lifecycle, integration, E2E
- [x] HybridMLProvider: unit, lifecycle, integration, E2E
- [x] OpenAIProvider: unit, factory, lifecycle,
  integration, E2E
- [x] GeminiProvider: unit, factory, lifecycle,
  integration, E2E
- [x] AnthropicProvider: unit, factory, lifecycle,
  integration, E2E
- [x] MistralProvider: unit, factory, lifecycle,
  integration, E2E
- [x] DeepSeekProvider: unit, factory, lifecycle,
  integration, E2E
- [x] GrokProvider: unit, factory, lifecycle,
  integration, E2E
- [x] OllamaProvider: unit, factory, lifecycle,
  integration, E2E
- [x] Provider capabilities (`test_capabilities.py`)
- [x] Provider params (`test_provider_params.py`)

### `prompts/store.py` (Prompt Management)

- [x] Template loading per provider/task/version
- [x] Jinja2 variable rendering
- [x] Missing template error handling
- [x] Template version selection

### `schemas/summary_schema.py`

- [x] Summary schema validation
  (`test_summary_schema.py`)

### GIL Modules

The GIL extraction, loading and exploration modules, the `gi` CLI verbs and their tests ship in an
installed extension. This repository tests the seams the extension plugs into and the shared
artifact checks:

- [x] KG artifacts: `scripts/tools/validate_kg_schema.py` and `make validate-kg-schema [ARTIFACTS_DIR=path]`; unit tests `test_kg_pipeline.py`, `test_kg_llm_extract.py`, `test_kg_schema.py`, `test_kg_contracts.py`; integration `test_kg_integration.py` (`tests/integration/gi/`), `tests/integration/workflow/test_metadata_integration.py`; E2E subprocess smoke `test_gi_kg_cli_subprocess_e2e.py` (`kg validate`, `kg inspect`); acceptance via **`make test-acceptance`** (operator YAML paths you choose) and/or **`make test-acceptance-fixtures-fast`** (materialized **`MAIN_ACCEPTANCE_CONFIG.yaml`** matrix rows).

### `search/` (Corpus Search — RFC-090 Hybrid over LanceDB)

- [x] `search/chunker.py` — transcript chunking
  (unit: `test_chunker.py`)
- [x] `search/two_tier_indexer.py` — native two-tier
  (segment + insight + aux) LanceDB build + insight↔segment
  linking (integration: `test_two_tier_indexer.py`; e2e:
  `test_upgrade_cli_e2e.py`)
- [x] `search/backends/lancedb_backend.py` — LanceDB
  BM25 + vector backend (integration: `test_lancedb_backend.py`)
- [x] `search/retrieval.py` — `RetrievalLayer` (signals →
  RRF → compound dedup) (unit: `test_backend.py`)
- [x] `search/hybrid_search.py` — live hybrid bridge
  (missing index → `no_index`, no fallback) (unit:
  `test_hybrid_dispatch.py`, `test_hybrid_helpers.py`)
- [x] `search/indexer.py` — corpus-wide index build,
  nested feeds, hybrid indexing, composite fingerprint
  keys (unit: `test_indexer_episode_metadata.py` (+ related `test_indexer_*.py`))
- [x] `search/corpus_scope.py` — `discover_metadata_files`
  hybrid merge, feed ID normalization
  (unit: `test_corpus_scope_latest_run.py`)
- [x] `search/corpus_search.py` — shared search logic
  for CLI and HTTP
- [x] `search/corpus_similar.py` — episode-level
  similarity (unit: `test_corpus_similar.py`)
- [x] `search/cli_handlers.py` — CLI `podcast search`
  subcommand

### `server/` (Viewer API — RFC-062, RFC-067, RFC-068)

- [x] `server/app.py` — app factory, CORS, static
  mounting (unit: `test_viewer_*.py`)
- [x] `server/corpus_catalog.py` — filesystem-backed
  episode catalog (unit: `test_corpus_catalog.py`;
  integration: `test_viewer_corpus_library.py`)
- [x] `server/corpus_digest.py` — time-window digest
  selection and topic config
- [x] `server/index_rebuild.py` — background LanceDB
  rebuild coordination (unit:
  `test_index_rebuild_gate.py`; integration:
  `test_index_rebuild.py`)
- [x] `server/index_staleness.py` — vector index
  freshness heuristics (unit:
  `test_index_staleness.py`)
- [x] `server/pathutil.py` — safe corpus path
  resolution and traversal prevention
- [x] `server/routes/` — route modules validated via
  FastAPI `TestClient` (unit) and wired `create_app`
  (integration in `tests/integration/server/`)

### `workflow/` Extensions (v2.5–v2.6)

- [x] `workflow/stages/` — stage-specific modules
  (setup, scraping, processing, transcription,
  metadata, summarization)
- [x] `workflow/corpus_operations.py` — multi-feed
  manifest and summary JSON (unit:
  `test_corpus_operations_incident_rollup.py`)
- [x] `workflow/degradation.py` — graceful degradation
  policies for non-critical stage failures
- [x] `workflow/jsonl_emitter.py` — streaming JSONL
  metrics output
- [x] `workflow/run_manifest.py` /
  `workflow/run_summary.py` — run-level manifest
  capture and summary generation

## Test Pyramid Status

> **Note**: Test distribution numbers are a static `def test_` count and should be re-counted
> periodically. Historical progress tracking was documented in
> the historical `TEST_PYRAMID_ANALYSIS.md` and `TEST_PYRAMID_PLAN.md` (both removed after) (now consolidated here).

### Current State vs. Ideal Distribution

Unit sits inside the target band, integration at the top of it, and pytest E2E below it (Playwright
specs are counted separately).

**Current Distribution (static `def test_` count, 2026-11-17; parametrized cases not expanded):**

- **Unit Tests**: ~8,300 (~77%) Target 70-80%
- **Integration Tests**: ~2,200 (~20%) Target 15-20%
- **E2E Tests**: ~320 (~3%) Target 5-10%

**Visual Representation:**

```text
        ╱╲
       ╱  ╲      E2E: ~3% (~320 tests)
      ╱    ╲
     ╱      ╲    Integration: ~20% (~2,200 tests)
    ╱        ╲
   ╱          ╲  Unit: ~77% (~8,300 tests)
  ╱____________╲
              Total: ~10,800 tests

Ideal Pyramid:
        ╱╲
       ╱  ╲      E2E: 5-10%
      ╱    ╲
     ╱      ╲    Integration: 15-20%
    ╱        ╲
   ╱          ╲  Unit: 70-80%
  ╱____________╲
```

Historical issues (misclassified tests, missing unit coverage) were addressed through the improvement phases below. Remaining maintenance items:

1. **Unit layer (~77%)**: Healthy. All core modules have unit tests. Continue adding unit tests as default for new work.
2. **Integration layer (~20%)**: Validates cross-module boundaries and provider interactions across the providers.
3. **E2E layer (~3%)**: Covers complete user workflows (CLI, Library API, Service API) without duplicating integration-level scenarios.

### Goals and Targets

**Target Distribution:**

- **Unit Tests**: 70-80%
- **Integration Tests**: 15-20%
- **E2E Tests**: 5-10%

**Success Metrics:**

- Unit test execution time: < 30 seconds
- Integration test execution time: < 5 minutes
- E2E test execution time: < 20 minutes
- Test coverage: Maintain ≥70%

### Improvement Strategy (Completed)

All four phases have been executed. The pyramid now matches the target distribution.

**Phase 1: Reclassify Misplaced Tests** Done

- Reclassified summarizer tests from E2E to unit.
- Reviewed and reclassified E2E tests that violated testing strategy definitions.

**Phase 2: Add Missing Unit Tests** Done

- Added unit tests for all core modules (`workflow/`, `episode_processor.py`, `summarizer.py`, speaker detection, `preprocessing/`, `progress.py`, `metrics.py`, `filesystem.py`, `cli.py`, `service.py`).

**Phase 3: Optimize Integration Layer** Done

- Moved component interaction tests from E2E to integration.
- Added integration tests for cross-module boundaries.

**Phase 4: Reduce E2E to True E2E** Done

- E2E layer now contains only true end-to-end user workflow tests.
- Distribution at the end of the phases: see the current counts above.

### Unit Test Coverage by Module

All previously-identified coverage gaps have been addressed. Key modules and their unit test status:

**Core Modules (covered):**

- `summarizer.py`: Text cleaning, chunking, validation functions
- `workflow/`: Pipeline orchestration helpers
- `episode_processor.py`: Episode processing logic

**Supporting Modules (covered):**

- Speaker detection: detection and scoring logic
- `cli.py` and `service.py`: Argument parsing and service logic
- `preprocessing/`, `progress.py`, `metrics.py`, `filesystem.py`: Utility functions

## Future Testing Enhancements

### E2E Test Infrastructure Improvements (Issue #14)

- [x] Local HTTP test server
- [x] Test audio file fixtures
- [x] Real Whisper integration tests
- [x] Test markers and CI integration

### Library API Tests (Issue #16)

- [x] `run_pipeline()` E2E tests
- [x] `load_config_file()` tests
- [x] Error handling tests
- [x] Return value validation

### GIL Testing {#gil-testing-implemented--prd-017}

The GIL unit, integration and E2E tests ship with the extension that provides GIL. What stays here
is the KG-side artifact gate and the seams:

- [x] `kg/quality_metrics.py` — PRD-019 aggregates (`test_quality_metrics.py`)
- [x] CIL corpus logic (`tests/integration/server/test_cil_queries.py`)
- [x] Speaker flow validation (#598): integration tests for NER → host/guest detection → KG person injection (`tests/integration/providers/test_speaker_flow_integration.py`)

#### KG CI quality gates {#gil-and-kg-ci-quality-gates}

- **`make quality-metrics-ci`** — Runs `kg_quality_metrics.py` with **`--enforce`** (and strict schema flags) on `tests/fixtures/gil_kg_ci_enforce`. Listed in **`make help`**; depended on by **`make ci-fast`** in the repository `Makefile`. The GIL half of the gate runs where GIL lives.
- **Optional local gate** — `make kg-quality-metrics DIR=<run_root>` with `ARGS='--enforce …'` for release or regression checks over a real run directory.
- **Critical-path E2E** — `tests/e2e/test_gi_kg_cli_subprocess_e2e.py` carries **`@pytest.mark.critical_path`** on the KG CLI subprocess smoke (included in `make test-fast` / `make ci-fast` per project defaults).

**E2E Tests:**

- [x] Subprocess KG CLI smoke: `kg validate --strict`, `kg inspect --format json` on repo fixtures (`tests/e2e/test_gi_kg_cli_subprocess_e2e.py`, `critical_path`)

### Model Registry Testing (RFC-044, Implemented)

- `ModelRegistry` initialization and model lookup
- `ModelCapabilities` validation (token limits,
  device defaults)
- Registry used by summarizer and GIL extractor
- Invalid model name error handling

### Hybrid ML Platform Testing (RFC-042, Implemented)

- Hybrid MAP-REDUCE pipeline (LED map → FLAN-T5
  reduce)
- Extractive QA for quote extraction
- NLI for grounding validation
- Sentence embeddings for topic deduplication
- `StructuredExtractor` protocol compliance

### Performance Testing

- [ ] Benchmark large feed processing (1000+ episodes)
- [ ] Measure Whisper transcription performance
- [ ] Profile memory usage
- [ ] Test concurrent download limits
- [ ] GIL extraction latency per tier (benchmarking planned)

### Property-Based Testing

- [ ] Generate random RSS feeds
- [ ] Test filename sanitization with fuzzing
- [ ] Test URL normalization with edge cases
- [ ] `gi.json` schema fuzzing

## References

- **[Critical Path Testing Guide](../guides/CRITICAL_PATH_TESTING_GUIDE.md)**
  — What to test, prioritization
- **[Testing Guide](../guides/TESTING_GUIDE.md)**
  — Test execution, fixtures, coverage
- **[Unit Testing Guide](../guides/UNIT_TESTING_GUIDE.md)**
  — Mocking patterns and isolation
- **[Integration Testing Guide](../guides/INTEGRATION_TESTING_GUIDE.md)**
  — Integration test mocking guidelines
- **[E2E Testing Guide](../guides/E2E_TESTING_GUIDE.md)**
  — pytest E2E server, real ML models, API mocking; Playwright viewer stack
- **[ADR-066: Playwright for UI E2E](../adr/ADR-066-playwright-for-ui-e2e-testing.md)**
  — browser automation choice for the Workbench
- Test structure reorganization:
  `docs/rfc/RFC-018-test-structure-reorganization.md`
- CI workflow: `.github/workflows/python-app.yml`
- Related RFCs: RFC-001–RFC-018 (testing strategies),
  RFC-029 (unified providers), RFC-017 (prompt store)
- Implemented RFCs: RFC-042 (Hybrid ML), RFC-044 (Model
  Registry), the GIL core design (GIL Schema), the GIL use-case design (GIL Pipeline);
  Draft: RFC-051 (DB Projection)
- Related Issues: #14 (E2E testing), #16 (Library API
  E2E tests), #94 (src/ layout), #98 (Test structure
  reorganization)
- Architecture: `docs/architecture/ARCHITECTURE.md`
- Non-Functional Requirements: `docs/architecture/NON_FUNCTIONAL_REQUIREMENTS.md` (quality attributes validated by tests)
- Contributing guide: `CONTRIBUTING.md`
