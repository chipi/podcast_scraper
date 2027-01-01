# Requests for Comment (RFCs)

## Purpose

Requests for Comment (RFCs) define the **how** behind each feature implementation in `podcast_scraper`. They capture:

- **Technical design** and architecture decisions
- **Implementation details** and module boundaries
- **API contracts** and data structures
- **Testing strategies** and validation approaches

RFCs translate PRD requirements into concrete technical solutions and serve as living documentation for developers.

## How RFCs Work

1. **Reference PRDs**: RFCs implement requirements defined in PRDs
2. **Define Architecture**: RFCs specify module design, interfaces, and data flow
3. **Guide Implementation**: Developers use RFCs as blueprints for code changes
4. **Document Decisions**: RFCs capture design rationale and alternatives considered

## Open RFCs

| RFC | Title | Related PRD | Description |
| --- | ----- | ----------- | ----------- |
| [RFC-053](RFC-053-adaptive-summarization-routing.md) | Adaptive Summarization Routing Based on Episode Profiling | [PRD-005](../prd/PRD-005-episode-summarization.md), [PRD-019](../prd/PRD-019-knowledge-graph-layer.md) | **Draft** (thresholds and routing rules open): an optimization layer that profiles each episode and routes summarization (and optionally KG extraction) to the model that fits its content type; Phase 4, after RFC-042 and the GIL are stable. |
| [RFC-105](RFC-105-cross-feed-audio-llm-pipelining.md) | Cross-feed audio↔LLM pipelining | — | **Draft** (whether to build it waits on measuring the gap between feeds): a shared-queue model across feeds so the next feed's audio work starts while the previous feed's LLM tail drains. |
| [RFC-116](RFC-116-autoresearch-driven-fixture-corpus.md) | Autoresearch-Driven Fixture Corpus | — | **Draft** (a standing design): the standing driver for the next generation of the fixture corpus: real-prod failure modes from the autoresearch programme simulated directly in fixtures (v3 text side landed). |
| [RFC-124](RFC-124-multilingual-transcription-and-translation.md) | Multilingual Transcription and English Translation Stage | [PRD-047](../prd/PRD-047-multilingual-ingest.md) | **Accepted; built: Phases 0-3; not built: Phase 4** (the translation model waits on the V.3b benchmark): multilingual transcription plus an English translation stage so every downstream layer keeps reading one language. |
| [RFC-092](RFC-092-ml-query-router.md) | ML Query Router | [PRD-032](../prd/PRD-032-hybrid-corpus-search.md) | **Draft** (ML as the default waits on eval data): the rules router and an ML router behind a config switch are built. |
| [RFC-109](RFC-109-per-episode-observability-manifest.md) | Per-episode observability manifest — measure in production, introspect, evolve | — | **Accepted; built: the manifest and its ledger table; not built: phases 3 and 4:** a per-episode processing manifest ([ADR-132](../adr/ADR-132-per-episode-processing-manifest-schema.md)) written stage by stage, layered versioning as the reprocess key, an append-only corpus ledger for query, and a clean source-of-truth split from `metadata.json` ([ADR-133](../adr/ADR-133-metadata-vs-manifest-source-of-truth.md)), so weak episodes and systemic gaps are found from a metric and only the affected subset is reprocessed. |
| [RFC-117](RFC-117-pipeline-supervision-and-absence-detection.md) | Pipeline Supervision — Containment, Recovery and Absence-Detection | — | **Draft** (five open questions; Phase 1 partly built): a supervisor for the pipeline with three pillars: containment (bounds and cancellation), crash-only recovery (the corpus is the ledger) and absence detection through a progress watermark, since a process that stops working while staying alive raises no exception. |
| [RFC-134](RFC-134-news-as-the-second-content-type.md) | News as the second content type | — | **Accepted; built: the seams, the v3 schema half, News 1.0; not built: News 2.0:** news articles over RSS/Atom and a JSON GET API, reduced to text, go through the same enrichment as podcasts into the same corpus, graph and search index; surfaces show title, summary, snippets and a link, never the article. |
| [RFC-136](RFC-136-podcasting-2-0-tags.md) | Podcasting 2.0 tags as show and episode metadata | — | **Accepted; built: step 1; not built: the later steps:** every `podcast:` tag a feed carries kept losslessly in `type_attrs` at show and episode level, typed fields for the ones a feature reads, and the backfill as a row migration (RFC-135). |
| [RFC-139](RFC-139-every-entity-every-source.md) | Every entity, every source: one entity model and cross-corpus identity | — | **Accepted; built: the content-type hooks; not built: per-type counts, the entity readers, the identity build:** people, organisations, topics, objects, themes and storylines are source-agnostic; cross-corpus identity is one build over every source type, joins across scopes are reviewed first, and a listener's source settings filter what is shown, never what exists. |
| [RFC-140](RFC-140-mcp-server-in-the-platform.md) | The MCP server in the platform | — | **Draft** (ADR-168, ADR-170): the MCP server and every tool that reads only the platform move into `podcast_scraper`, with two new extension seams: a verifier (who may call; default deny over HTTP) and a tools hook (what can be called). The private extension keeps sign-in, entitlements and the tools that need its own code, and plugs them in through the same seams. Three single-repo releases hand the `mcp` command over with no flag day; a parity test per moved tool and a test per threat-model line. |
| [RFC-141](RFC-141-non-text-content-types.md) | Non-text content types | — | **Accepted; not built** (2026-12-23; amends ADR-177 and ADR-178; five open questions): items whose content is data, files or places, with no text body. A data entry point beside text-in, evidence that points into a dataset, a table of stored files, supersession by natural key, scheduled data jobs with run records, and places and events that are both items and entities. Phase 1 builds ten requirements, including a licence, a credit line and a `show` field per dataset; every query-speed figure is a target, not a measurement. |
| [RFC-146](RFC-146-identity-from-several-feeders.md) | Identity from several feeders, and extension content types in Studio and grouping | — | **Draft** (ADR-185 to ADR-187; ten open questions): one optional extension point gives the identity build a product's evidence (identifiers, reviewed joins, aliases), which the build validates, stores and applies without moving a served canonical id or rewriting extracted ids. It also lists what Studio, grouping and the job queue need for an extension's content types. All of it is scoped to batch 5; a probe exists for the identity core and does not yet follow the design. |
| [RFC-148](RFC-148-typed-things-and-stored-links.md) | Typed things and stored links | — | **Implemented; closed by ADR-191** (extends RFC-141; amends ADR-101, ADR-183, ADR-185 and ADR-187): modules declare kinds of things and links in a registry; a link between two things is stored once, with every statement of it in a table per origin (a quote, or a dataset release). A dataset's next release closes what it dropped and deletes nothing. The ground only: no extraction, STIX reader, matching or inference. |
| [RFC-149](RFC-149-knowledge-packs-and-answer-keys.md) | Knowledge packs, their sources and their answer keys | — | **Implemented; closed by ADR-191** (builds on RFC-148): a generic set of links that every area of knowledge shares; a manifest that names what a pack is made of; the order and the questions for choosing sources; and an answer key with pass marks, set before any link read from text is shown. |
| [RFC-150](RFC-150-facts-from-texts.md) | Facts from texts, first version | — | **Withdrawn** (2026-12-31): a model that reads talk does not produce facts; its code and tables were removed. Kept as the record of what was measured |
| [RFC-151](RFC-151-from-an-attack-to-who-is-at-risk.md) | From an attack to who is at risk | — | **Implemented; closed by ADR-191** (revised 2026-12-31): a page that starts from an event and shows what it bears on and who is stated to depend on that, from stored relationships only; the matching of names in texts was removed |
| [RFC-152](RFC-152-one-thing-from-many-sources.md) | One thing from many sources | — | **Implemented; closed by ADR-191** (the rules' outcome is stored in the stream's own tables; how it enters the identity ledger is open): the same group, malware or report from several public sources becomes one thing, by a public number, a person, or one measured rule on names; every join says why and can be undone. |
| [RFC-153](RFC-153-asset-inventory-and-findings.md) | The asset inventory and its findings | [PRD-049](../prd/PRD-049-asset-inventory-and-findings.md) | **Draft, for review; nothing built**: an inventory of what an installation runs, matched to catalogued products by identifier or by a person, with findings by version from the NVD's records and a VEX status as the answer |

## Completed RFCs

| RFC | Title | Related PRD | Version | Description |
| --- | ----- | ----------- | ------- | ----------- |
| [RFC-001](RFC-001-workflow-orchestration.md) | Workflow Orchestration | PRD-001 | v2.0.0 | Central orchestrator for transcript acquisition pipeline |
| [RFC-002](RFC-002-rss-parsing.md) | RSS Parsing & Episode Modeling | PRD-001 | v2.0.0 | RSS feed parsing and episode data model |
| [RFC-003](RFC-003-transcript-downloads.md) | Transcript Download Processing | PRD-001 | v2.0.0 | Resilient transcript download with retry logic |
| [RFC-004](RFC-004-filesystem-layout.md) | Filesystem Layout & Run Management | PRD-001 | v2.0.0 | Deterministic output directory structure and run scoping |
| [RFC-005](RFC-005-whisper-integration.md) | Whisper Integration Lifecycle | PRD-002 | v2.0.0 | Whisper model loading, transcription, and cleanup |
| [RFC-006](RFC-006-screenplay-formatting.md) | Whisper Screenplay Formatting | PRD-002 | v2.0.0 | Speaker-attributed transcript formatting |
| [RFC-007](RFC-007-cli-interface.md) | CLI Interface & Validation | PRD-003 | v2.0.0 | Command-line argument parsing and validation |
| [RFC-008](RFC-008-config-model.md) | Configuration Model & Validation | PRD-003 | v2.0.0 | Pydantic-based configuration with file loading |
| [RFC-009](RFC-009-progress-integration.md) | Progress Reporting Integration | PRD-001 | v2.0.0 | Pluggable progress reporting interface |
| [RFC-010](RFC-010-speaker-name-detection.md) | Automatic Speaker Name Detection | PRD-008 | v2.1.0 | NER-based host and guest identification |
| [RFC-011](RFC-011-metadata-generation.md) | Per-Episode Metadata Generation | PRD-004 | v2.2.0 | Structured metadata document generation |
| [RFC-012](RFC-012-episode-summarization.md) | Episode Summarization Using Local Transformers | PRD-005 | v2.3.0 | Local transformer-based summarization |
| [RFC-013](RFC-013-openai-provider-implementation.md) | OpenAI Provider Implementation | PRD-006 | v2.4.0 | OpenAI API providers for transcription, NER, and summarization |
| [RFC-016](RFC-016-modularization-for-ai-experiments.md) | Modularization for AI Experiments | PRD-007 | v2.4.0 | Provider system architecture to support AI experiment pipeline |
| [RFC-017](RFC-017-prompt-management.md) | Prompt Management | PRD-006 | v2.4.0 | Versioned, parameterized prompt management system (Jinja2) |
| [RFC-018](RFC-018-test-structure-reorganization.md) | Test Structure Reorganization | - | v2.4.0 | Reorganized test suite into unit/integration/e2e directories |
| [RFC-019](RFC-019-e2e-test-improvements.md) | E2E Test Infrastructure and Coverage Improvements | PRD-001+ | v2.4.0 | Comprehensive E2E test infrastructure and coverage |
| [RFC-020](RFC-020-integration-test-improvements.md) | Integration Test Infrastructure and Coverage Improvements | PRD-001+ | v2.4.0 | Integration test suite improvements (10 stages, 182 tests) |
| [RFC-021](RFC-021-modularization-refactoring-plan.md) | Modularization Refactoring Plan | PRD-006 | v2.4.0 | Detailed plan for modular provider architecture |
| [RFC-022](RFC-022-environment-variable-candidates-analysis.md) | Environment Variable Candidates Analysis | - | v2.4.0 | Environment variable support for deployment flexibility |
| [RFC-024](RFC-024-test-execution-optimization.md) | Test Execution Optimization | - | v2.4.0 | Optimized test execution with markers, tiers, parallel execution |
| [RFC-025](RFC-025-test-metrics-and-health-tracking.md) | Test Metrics and Health Tracking | - | v2.4.0 | Metrics collection, CI integration, flaky test detection |
| [RFC-026](RFC-026-metrics-consumption-and-dashboards.md) | Metrics Consumption and Dashboards | - | v2.4.0 | GitHub Pages metrics JSON API and job summaries |
| [RFC-028](RFC-028-ml-model-preloading-and-caching.md) | ML Model Preloading and Caching | - | v2.4.0 | Model preloading for local dev and GitHub Actions caching |
| [RFC-029](RFC-029-provider-refactoring-consolidation.md) | Provider Refactoring Consolidation | PRD-006 | v2.4.0 | Unified provider architecture documentation |
| [RFC-030](RFC-030-python-test-coverage-improvements.md) | Python Test Coverage Improvements | - | v2.4.0 | Coverage collection in CI, threshold enforcement |
| [RFC-031](RFC-031-code-complexity-analysis-tooling.md) | Code Complexity Analysis Tooling | - | v2.4.0 | Radon, Vulture, Interrogate, and codespell integration |
| [RFC-032](RFC-032-anthropic-provider-implementation.md) | Anthropic Provider Implementation | PRD-009 | v2.4.0 | Technical design for Anthropic Claude API providers |
| [RFC-033](RFC-033-mistral-provider-implementation.md) | Mistral Provider Implementation | PRD-010 | v2.5.0 | Technical design for Mistral AI providers (all 3 capabilities) |
| [RFC-034](RFC-034-deepseek-provider-implementation.md) | DeepSeek Provider Implementation | PRD-011 | v2.5.0 | Technical design for DeepSeek AI (ultra low-cost) |
| [RFC-035](RFC-035-gemini-provider-implementation.md) | Gemini Provider Implementation | PRD-012 | v2.5.0 | Technical design for Google Gemini (2M context) |
| [RFC-036](RFC-036-grok-provider-implementation.md) | Grok Provider Implementation (xAI) | PRD-013 | v2.5.0 | Technical design for Grok (xAI's AI model) |
| [RFC-037](RFC-037-ollama-provider-implementation.md) | Ollama Provider Implementation | PRD-014 | v2.5.0 | Technical design for Ollama (local/offline) |
| [RFC-039](RFC-039-development-workflow-worktrees-ci.md) | Development Workflow | - | v2.4.0 | Git worktrees, Cursor integration, CI evolution |
| [RFC-023](RFC-023-readme-acceptance-tests.md) | README Acceptance Tests | - | v2.5.0 | Script-based acceptance (`make test-acceptance`, `MAIN_ACCEPTANCE_CONFIG.yaml` fast matrix, `scripts/acceptance/`) — not pytest `tests/acceptance/` |
| [RFC-040](RFC-040-audio-preprocessing-pipeline.md) | Audio Preprocessing Pipeline | - | v2.5.0 | FFmpeg preprocessing, opus codec, audio caching, factory pattern |
| [RFC-042](RFC-042-hybrid-summarization-pipeline.md) | Hybrid Podcast Summarization Pipeline | - | v2.5.0 | Hybrid MAP-REDUCE with instruction-tuned LLMs |
| [RFC-044](RFC-044-model-registry.md) | Model Registry for Architecture Limits | - | v2.5.0 | Centralized registry for model architecture limits |
| [RFC-045](RFC-045-ml-model-optimization-guide.md) | ML Model Optimization Guide | PRD-005, PRD-007 | v2.5.0 | cleaning_v4 profile, preprocessing optimization, parameter tuning guide |
| [RFC-052](RFC-052-locally-hosted-llm-models-with-prompts.md) | Locally Hosted LLM Models with Prompts | PRD-014 | v2.5.0 | Ollama provider and optimized prompt templates |
| [RFC-055](RFC-055-knowledge-graph-layer-core.md) | Knowledge Graph Layer — Core Concepts & Data Model | PRD-019 | v2.6.0 | KG ontology, artifacts, and separation from GIL |
| [RFC-056](RFC-056-knowledge-graph-layer-use-cases.md) | Knowledge Graph Layer — Use Cases & End-to-End Consumption | PRD-019 | v2.6.0 | Single-layer KG consumption (`kg` CLI, entity roll-up, export); cross-layer use cases moved out of this RFC |
| [RFC-061](RFC-061-semantic-corpus-search.md) | Semantic Corpus Search (FAISS) | PRD-021 | v2.6.0 | Shipped: `FaissVectorStore`, `podcast search` / `index`, embed-and-index, semantic `gi explore`, `/api/search` ([ADR-060](../adr/ADR-060-vectorstore-protocol-with-backend-abstraction.md)); platform backends — [RFC-070](RFC-070-semantic-corpus-search-platform-future.md) (Draft) |
| [RFC-062](RFC-062-gi-kg-viewer-v2.md) | GI/KG Viewer v2 — Semantic Search UI | PRD-017, PRD-019, PRD-021 | v2.6.0 | FastAPI `podcast serve`, Vue 3 + Vite + Cytoscape SPA, Playwright UI E2E ([ADR-064](../adr/ADR-064-canonical-server-layer-with-feature-flagged-routes.md)–[ADR-066](../adr/ADR-066-playwright-for-ui-e2e-testing.md)); platform routes remain v2.7 per ADR-064 |
| [RFC-063](RFC-063-multi-feed-corpus-append-resume.md) | Multi-Feed Corpus, Append/Resume, and Unified Discovery | #440+ | v2.6.0 | N feeds, layout A, opt-in append; unified index (#505); `corpus_manifest.json` / run summary (#506); extends RFC-004; see [CORPUS_MULTI_FEED_ARTIFACTS.md](../api/CORPUS_MULTI_FEED_ARTIFACTS.md) |
| [RFC-065](RFC-065-live-pipeline-monitor.md) | Live Pipeline Monitor (macOS Developer Tooling) | #512 | v2.6.0 | `--monitor`, `.pipeline_status.json`, `rich` or `.monitor.log`; optional **`[monitor]`** memray + py-spy; tmux split deferred; [guide](../guides/LIVE_PIPELINE_MONITOR.md) |
| [RFC-067](RFC-067-corpus-library-api-viewer.md) | Corpus Library — Catalog API & Viewer | PRD-022 | v2.6.0 | Filesystem-first `/api/corpus/*`, Library tab, episode detail, FAISS similar episodes, handoffs to graph and `/api/search` (Phases 1–3) |
| [RFC-068](RFC-068-corpus-digest-api-viewer.md) | Corpus Digest — API & Viewer | PRD-023 | v2.6.0 | `GET /api/corpus/digest`, Digest tab, Library 24h glance, feed diversity, semantic topic bands; `corpus_digest_api` on `/api/health` |
| [RFC-069](RFC-069-graph-exploration-toolkit.md) | GI/KG Viewer — Graph Exploration Toolkit | PRD-024 | v2.6.0 | Zoom controls, % readout, Shift+drag box zoom, minimap v1, degree-bucket filter, built-in layouts, edge filters; extends RFC-062 |
| [RFC-071](RFC-071-corpus-intelligence-dashboard-viewer.md) | Corpus Intelligence Dashboard (GI/KG Viewer) | PRD-025 | v2.6.0 | **Dashboard** tab: **`/api/corpus/*`** aggregates + Chart.js (**Pipeline** / **Content intelligence**); manifest + capped **`run.json`** discovery; index/digest/GI-KG timelines; [PRD-025](../prd/PRD-025-corpus-intelligence-dashboard-viewer.md) |
| [RFC-076](RFC-076-progressive-graph-expansion.md) | Progressive graph expansion (cross-episode) | #581 | v2.6.0 | `POST /api/corpus/node-episodes`, `onetap` rail / `dbltap` expand-collapse, bridge-only scan; extends RFC-069 |
| [RFC-084](RFC-084-corpus-backup-manifest-and-version-aware-restore.md) | Corpus snapshot backup manifest and version-aware restore | — | v2.6.0 | `snapshot.manifest.json`, backup/restore workflows + `make restore-corpus`; GitHub #763 |
| [RFC-085](RFC-085-graph-handoff-orchestrator-retrospective.md) | Graph handoff orchestrator stabilization (retrospective) | PRD-024 | v2.6.0 | 8-state FSM with envelope + generation tokens across 13 entry points; viewer-side stuck detection + error strip; matrix-driven E2E coverage. Decisions in [ADR-094](../adr/ADR-094-graph-handoff-orchestrator-fsm.md). |
| [RFC-086](RFC-086-viewer-test-pyramid-and-production-shaped-fixtures.md) | Viewer test pyramid — three tiers (mocks, production-shaped, real corpus) | PRD-024 | v2.6.0 | Tier-1 mocked, Tier-2 production-shaped fixtures, Tier-3 real-corpus matrix; `make ci-ui-validation`; real-bug-first matrix-row rule. Decisions in [ADR-095](../adr/ADR-095-viewer-test-pyramid.md). |
| [RFC-088](RFC-088-enrichment-layer-architecture.md) | Enrichment Layer Architecture | PRD-026, PRD-027, PRD-017, PRD-019 | — | Architecture of the enrichment layer (enricher protocol, resilience, cost-cap, health, metrics) that derives corpus-level outputs without modifying core pipeline artifacts; Epic #1101 shipped all 9 chunks (completed 2026-06-27). |
| [RFC-090](RFC-090-hybrid-retrieval.md) | Hybrid Retrieval Pipeline | PRD-032 | v2.6.0 | Two-tier (segment + insight) + BM25 + dense + RRF over LanceDB; hybrid default-on; FAISS retired via [ADR-099](../adr/ADR-099-lancedb-first-single-index-search.md) / PR #1010. |
| [RFC-094](RFC-094-search-powered-surfaces-query-layer.md) | Search-Powered Surfaces Query Layer | PRD-033 | v2.6.0–v2.7 | Relational-query layer (positions_of / who_said / cross_show_synthesis / related_topics) + front-end retrieval state stack: OQ-1 panel cache (#1075, PR #1089), OQ-2 `activeSearchContext` Pinia store, OQ-3 skeleton-first async cards (PersonLanding + TopicEntity views). MCP exposure landed later. |
| [RFC-096](RFC-096-audio-pipeline-separation-and-viewer-media.md) | Audio pipeline separation and corpus media | PRD-020 | — | `pipeline_stage` split (#414) and persisted corpus `media/` served by `GET /api/corpus/media` for transcript audio playback (#547). |
| [RFC-106](RFC-106-tiered-dgx-service-fallback.md) | Tiered fallback for DGX-backed pipeline stages | — | — | Provider-agnostic ordered fallback chain per DGX-backed stage (transcription, diarization, summary/GI/KG) applied uniformly in one place; implemented, all migration steps landed under #1198. |
| [RFC-077](RFC-077-viewer-feeds-and-serve-pipeline-jobs.md) | Viewer feeds + operator config + jobs & hygiene | PRD-030 | v2.6.0–v2.7 | Phase 1a (`/api/feeds` + `feeds.spec.yaml`), Phase 1b (`/api/operator-config` + `viewer_operator.yaml` + `available_profiles`), Phase 2 (jobs API + asyncio subprocess runner + JSONL registry + stale/PID-orphan reconcile + cancel) all shipped; viewer Operator tab consumes the APIs. Tracks [#626](https://github.com/chipi/podcast_scraper/issues/626). |
| [RFC-078](RFC-078-ephemeral-acceptance-smoke-test.md) | Ephemeral acceptance smoke test (full-stack) | — | v2.6.0 | Phase 1 shipped: `compose/docker-compose.stack-test.yml`, `tests/stack-test/` Playwright suite, `make stack-test-*` targets, `.github/workflows/stack-test.yml`. Follow-ups (`workflow_run`, merge policy, BuildKit cache) tracked as separate issues per the materialization rule. |
| [RFC-079](RFC-079-full-stack-docker-compose.md) | Full-stack Docker Compose topology | — | v2.6.0–v2.7 | Phase 1 (#659): `compose/docker-compose.stack.yml`, viewer + API + pipeline images, Makefile `stack-*` targets, `DOCKER_SERVICE_GUIDE.md`. Phase 2 (#660): Docker job execution via the Jobs API factory (`PODCAST_PIPELINE_EXEC_MODE=docker`). |
| [RFC-097](RFC-097-unified-kg-gi-ontology-v2.md) | Unified KG + GI ontology v2 | PRD-017 / PRD-019 | v2.6.0–v2.7 | Anchor #1036 closed; chunks 1–8 in PR #1039; chunk 9 (#1073) in PR #1089. ADR-101 + ADR-102 + deterministic connectivity Accepted. Person Profile + Position Tracker viewer surfaces live via #1048/#1049/#1050. NER post-pass + corpus-level Topic clustering deliver deterministic typed connectivity under airgapped profiles (PR #1094). |
| [RFC-027](RFC-027-pipeline-metrics-improvements.md) | Pipeline Metrics Improvements | PRD-001 | v2.4–v2.7 | #120 closed 2026-02-03. `src/podcast_scraper/workflow/metrics.py` (1668 LOC) covers stage timing, per-episode timing, LLM call tracking, GI/KG metrics, cost monitoring, JSONL streaming. Two-tier output (DEBUG detail + INFO summary) + `to_json()` export shipped. RFC's specific Phase-2 field names drifted during evolution — the actual surface is richer. Proactive alerting split out to RFC-043. |
| [RFC-038](RFC-038-continuous-review-tooling.md) | Continuous Review Tooling | — | v2.4–v2.7 | Dependabot (#169 closed, `.github/dependabot.yml` + ADR-029) and pydeps module-coupling analysis (#170 closed, Makefile `deps-graph` / `call-graph` + ADR-030) both shipped. Pre-release checklist (#255) is tracked as a future enhancement (ADR-031) and does not block this RFC's promotion. |
| [RFC-043](RFC-043-automated-metrics-alerts.md) | Automated Metrics Alerts | — | v2.7 | Completed via redirect: operator-side alerting on the observability stack. Codebase emits everything alerts need; thresholds live with the vendor. Operator recipes documented in `OBSERVABILITY_EXTENSIONS.md` §Operator alerting. Nightly `alerts[]` detection in `scripts/dashboard/generate_metrics.py` still feeds dashboard panels. Original PR-comment + webhook scripts deliberately abandoned. |
| [RFC-054](RFC-054-e2e-mock-response-strategy.md) | Flexible E2E Mock Response Strategy | — | v2.4–v2.7 | #135/#399/#401 closed. Implementation took a per-provider mock-client shape (`tests/fixtures/mock_server/{gemini,mistral}_mock_client.py`) plus dedicated unit suites for non-functional concerns (`test_retryable_errors.py` / `test_retry_integration.py` / `test_llm_circuit_breaker.py` / `test_provider_metrics.py` / `test_download_resilience.py`). Functional + non-functional separation, error / 429 / 5xx / timeout coverage all in place — just without the centralized router this RFC drafted. |
| [RFC-070](RFC-070-semantic-corpus-search-platform-future.md) | Semantic Corpus Search — Platform & Future Backends | PRD-021 | v2.6.0 | **Superseded by RFC-090.** FAISS retired via [ADR-099](../adr/ADR-099-lancedb-first-single-index-search.md) / PR #1010 in favour of LanceDB-first hybrid retrieval (BM25 + dense + RRF). Native filtering, hybrid retrieval, online clustering — RFC-070's three motivating outcomes — all shipped on that path. Qdrant + pgvector backends no longer planned. Cross-show Topic clustering shipped via RFC-097 chunk 9. |
| [RFC-051](RFC-051-database-projection-gil-kg.md) | Database Projection (GIL & Knowledge Graph) | PRD-018 | — | **Superseded by [ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md).** The database is the source of truth rather than a read projection of the files; platform side in [Database architecture](../architecture/DATABASE.md). |
| [RFC-074](RFC-074-process-safety-ml-workloads-macos.md) | Process Safety for ML Workloads on macOS | — | v2.6.0–v2.7 | Makefile `cleanup-processes` / `check-zombie` / `check-spotlight` targets shipped + wired as prerequisites for test-unit/test-integration/test-e2e. `PYTEST_WORKERS ?= 2` simplification, pre-commit `MAX_HOOK_SECONDS=120` watchdog (`.github/hooks/pre-commit`), SIGALRM-based preload timeout in `scripts/cache/preload_ml_models.py` (1200s default / 7200s `--production` / `PRELOAD_TIMEOUT` override) all live. No system-crash incidents recurred since. |
| [RFC-130](RFC-130-episode-language-other-than-its-show.md) | An Episode in Another Language than Its Show | — | — | An episode whose transcript is not in its show's language is identified by the ASR on three clips (from stretches that are not the show's language, all must agree), then translated when the language is enabled, or refused and skipped as today with the language recorded. Episodes in their show's language pay nothing extra. |
| [RFC-135](RFC-135-corpus-migrations-on-rows.md) | Corpus migrations on rows | — | — | ADR-169, ADR-172, ADR-174, ADR-184. The `upgrade` framework's second kind of corpus migration, over rows in the `corpus` schema: the ledger in `corpus_migrations`, every attempt a `migration_runs` row, receipts in `migration_receipts`, a dry run as the apply rolled back, an all-or-nothing undo from receipts, verify by SQL, run as `migrator` under the exclusive corpus lease; the outcome hook's regime with plan inputs hashed from rows. |
| [RFC-091](RFC-091-kg-proximity-signal.md) | KG Proximity Signal | [PRD-032](../prd/PRD-032-hybrid-corpus-search.md) | — | **Rejected as a retrieval signal** (2026-06-03; the decision record is in the RFC). KG value comes from meaning-bearing relational edges instead (#874). |
| [RFC-080](RFC-080-graph-visualization-extensions.md) | Graph Visualization Extensions | — | — | Five composable lenses for the GI/KG graph, each with a toggle (`stores/graphLenses.ts`); the code adds lenses beyond the RFC. |
| [RFC-104](RFC-104-operator-shows-library.md) | Operator Shows Library (shows-first browse) | [PRD-044](../prd/PRD-044-operator-shows-library.md) | — | The Shows mode of the Library tab; Phase 2 added `GET /api/corpus/feed-signals`. |
| [RFC-107](RFC-107-search-v3-query-workspace.md) | Search v3 — Query Workspace (technical design) | [PRD-045](../prd/PRD-045-search-v3-query-workspace.md) | — | The Search tab workspace, command palette, result-set operators, compare and saved queries; the RFC's Status lists the parts not confirmed against the code. |
| [RFC-110](RFC-110-outbound-delivery-and-seam.md) | Outbound Delivery & the App↔Infra Seam | — | — | This repository's part: the `DeliveryEnvelope` outbox routes and contract. The assembler is in an installed extension; the delivery worker is outside this repository. |
| [RFC-115](RFC-115-transcript-prefix-caching-llm-stages.md) | Transcript-Prefix Caching for LLM Stages | — | — | The cleaned transcript leads each LLM stage's prompt so providers cache it (`cache_transcript_prefix`); the optional value-gate judge prefix is not built. |
| [RFC-118](RFC-118-incremental-corpus-derivations-and-delta-backbone.md) | Incremental Corpus Derivations — the Shared Delta Backbone | — | v2.7+ | **Implemented** (2026-08-23). A 1-episode repair (2026-08-23) drove a **full-corpus** enrichment pass: `topic_consensus` (pairwise DeBERTa NLI) ran ~28 min and timed out (run `efdca585`, 0 records). Reverses RFC-088's "incremental is a non-goal" (§11 amendment): the orchestrator computes one per-run `CorpusDelta` (fingerprint-derived `changed_ids`/`removed_ids` + full bundles) in `finalize` and distributes it to **every** corpus derivation — index (retrofit), enrichment, clustering. Only the two pairwise ML enrichers get true delta-merge with caches (raw NLI pair scores; topic vectors); the five cheap deterministic ones get skip-gates. Non-negotiable §7 gate: a Tier-2 reconciliation test asserting delta output ≡ full output, plus a scheduled `--force` reconciliation diff. Adds `compute_enrichment_staleness()` + `GET /api/enrichment/stats`, an explicit full-re-derive lever, and MCP `reindex`/`reenrich`/`corpus_status`. |

## Gap analysis {:#gaps}

**Counts (reconcile when moving RFCs):** **98** files under `docs/rfc/RFC-*.md`, IDs up to
**RFC-153**: **19** open and **79** completed, rejected or superseded (the two tables above). Some
IDs are unused or belong to other repositories (e.g. RFC-014; RFC-132, RFC-133, RFC-137 and
RFC-138 live in a private repository).

**Open:** every RFC in the Open table is a Draft (its decision still open, the reason in brackets)
or Accepted (decided, partly built); the bold words at the start of its description say which,
and what is built.

### Recently completed (v2.6.0+)

| RFC | Delivered (high level) |
| --- | --- |
| [RFC-056](RFC-056-knowledge-graph-layer-use-cases.md) | Single-layer KG consumption; cross-layer → **the cross-layer identity design** |
| [RFC-061](RFC-061-semantic-corpus-search.md) | FAISS path, CLI + API + semantic `gi explore` |
| [RFC-062](RFC-062-gi-kg-viewer-v2.md) | Server + Vue SPA + Playwright ([ADR-064](../adr/ADR-064-canonical-server-layer-with-feature-flagged-routes.md)–[ADR-066](../adr/ADR-066-playwright-for-ui-e2e-testing.md)) |
| [RFC-063](RFC-063-multi-feed-corpus-append-resume.md) | Multi-feed layout, manifest ([ADR-074](../adr/ADR-074-multi-feed-corpus-parent-layout-and-manifest.md)) |
| [RFC-065](RFC-065-live-pipeline-monitor.md) | `--monitor`, `.pipeline_status.json`, optional `[monitor]` |
| [RFC-067](RFC-067-corpus-library-api-viewer.md) | `/api/corpus/*`, Library tab, similar episodes |
| [RFC-068](RFC-068-corpus-digest-api-viewer.md) | Digest API + tab, Library glance |
| [RFC-069](RFC-069-graph-exploration-toolkit.md) | Graph exploration toolkit |
| [RFC-071](RFC-071-corpus-intelligence-dashboard-viewer.md) | Dashboard tab, corpus intelligence panels |
| [RFC-076](RFC-076-progressive-graph-expansion.md) | Progressive graph expansion (`/api/corpus/node-episodes`, graph `onetap`/`dbltap`) |

Older **draft RFC audit** tables (pre-2026-04) are **archeology** — trust this index and each RFC’s
**Status** block.

### Recommendations

1. **Status changes** — Edit RFC body + this index **together**.
2. **Large deliveries without new ADRs** — Often **RFC + guides + API docs**; see [ADR gap analysis](../adr/index.md#gaps) for when an ADR is still worth extracting.
3. **Decision vs code** — Use **Open** / **Completed** here plus [`docs/adr/index.md`](../adr/index.md) **Code** column.

**Maintenance:** Edit each RFC **`Status`** line when you move its row between **Open** and **Completed**.
Product gaps: [PRD gap analysis](../prd/index.md#gaps). Decision records: [ADR gap analysis](../adr/index.md#gaps).

## Quick Links

- **[PRDs](../prd/index.md)** - Product requirements documents
- **[Architecture](../architecture/ARCHITECTURE.md)** - System design and module responsibilities
- **[Releases](../releases/index.md)** - Release notes and version history

---

## Creating New RFCs

Use the **[RFC Template](RFC_TEMPLATE.md)** as a starting point for new technical design documents.

**Status vocabulary:** Use **Draft** while the decision is open and **Completed** when shipped
(optionally with version or caveats in the same line). A decided RFC that is only partly built is
**Accepted; built: X; not built: Y**.
