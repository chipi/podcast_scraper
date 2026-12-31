# Product Requirements Documents (PRDs)

## Purpose

Product Requirements Documents (PRDs) define the **what** and **why** behind each major feature or capability in `podcast_scraper`. They capture:

- **User needs** and use cases
- **Functional requirements** and success criteria
- **Design considerations** and constraints
- **Integration points** with existing features

PRDs serve as the foundation for technical design (RFCs) and help ensure features align with user needs and project goals.

**Status vocabulary:** Shipped PRDs use **`Implemented (vX.Y.Z)`** (the version when a release note names it), **`Partial`** with what is built and what is not, **`Draft`** only while the product decision is open, and **`Superseded`** with what replaced it. Use **`Completed`** for **RFC** and **ADR** status lines, not for PRD headers — keeps product docs consistent with the PRD index.

Features with meaningful **UI** may also link **[UX specifications](../uxs/index.md)** (UXS) for tokens, layout, and accessibility; RFCs then reference that UX contract alongside the PRD.

## How PRDs Work

1. **Define Intent**: PRDs describe the problem to solve and desired outcomes
2. **Guide Design**: RFCs reference PRDs (and UXSs when UI is in scope) so technical solutions meet requirements and experience constraints
3. **Track Implementation**: Release notes reference PRDs to show what was delivered
4. **Document Evolution**: PRDs capture design decisions and rationale

## Open PRDs

| PRD | Title | Related RFCs | Description |
| --- | ----- | ------------ | ----------- |
| [PRD-007](PRD-007-ai-quality-experiment-platform.md) | AI Quality & Experimentation Platform | RFC-016, 043 | **Partial** (built here: the provider registry, nightly alerts and the enricher accuracy gate; the runner, datasets, provider gates, reports and run fingerprints run in a private eval repository): unified platform for managing, measuring and driving the evolution of the pipeline: an experiment runner, modular providers, a benchmarking framework against frozen golden datasets, and proactive alerting. |
| [PRD-015](PRD-015-engineering-governance-productivity.md) | Engineering Governance & Productivity Platform | RFC-031, 038, 039, 018, 019, 020, 024, 030 | **Partial** (not built: AI review comments on pull requests, a per-pull-request coverage delta): review tooling, isolated worktree-based development workflow and automated quality guardrails to scale the codebase and contributor base. |
| [PRD-016](PRD-016-operational-observability-pipeline-intelligence.md) | Operational Observability & Pipeline Intelligence | RFC-025, 026, 027, 065 | **Partial (v2.6.0–v2.7):** test metrics + GitHub Pages dashboards ([RFC-025](../rfc/RFC-025-test-metrics-and-health-tracking.md)/[026](../rfc/RFC-026-metrics-consumption-and-dashboards.md)) + **live monitor** ([RFC-065](../rfc/RFC-065-live-pipeline-monitor.md)) + **frozen perf profiles** + **compare Performance tab** + pipeline metrics infra ([RFC-027](../rfc/RFC-027-pipeline-metrics-improvements.md)) all shipped; proactive alerting now operator-side via Sentry+Grafana+Langfuse per [RFC-043](../rfc/RFC-043-automated-metrics-alerts.md). Promotion gated on remaining product gaps surfaced in [PRD-016](PRD-016-operational-observability-pipeline-intelligence.md). |
| [PRD-020](PRD-020-audio-speaker-diarization.md) | Audio-Based Speaker Diarization & Commercial Content Cleaning | — | **Partial:** neural voice-embedding speaker attribution replacing the gap-based round-robin rotation, plus removal of host-read sponsor segments from transcripts before summarization. |
| [PRD-027](PRD-027-enriched-search.md) | Enriched Search | RFC-088, 061, 062 | **Partial:** query-time enrichment on top of semantic search; the `QueryEnricher` protocol, the `query_topic_relatedness` enricher and `/api/search?enrich_results=true` wiring ship the query-time chain. |
| [PRD-029](PRD-029-person-profile.md) | Person Profile | RFC-062, 069, 055, 061 | **Partial** (the landing view and the person brief read built; the brief route and the profile sections come from extensions; not built: the FR1.2-FR1.4 response fields, the FR3 empty states): answers "what has person X talked about across this corpus?"; the data foundation (typed Person/Organization nodes and mention edges) was delivered by RFC-097 v2. |
| [PRD-030](PRD-030-viewer-feed-sources-and-pipeline-jobs.md) | Viewer operator surface — feeds, config, jobs | [RFC-077](../rfc/RFC-077-viewer-feeds-and-serve-pipeline-jobs.md) | **Partial** (built in v2.6.0–v2.7: feeds and operator YAML edited from the Workbench, pipeline jobs with cancel and reconcile; not built: the "Mark failed" action for a stale job): structured `feeds.spec.yaml` and operator YAML, and pipeline jobs run from `serve`. |
| [PRD-031](PRD-031-search.md) | Search product | [RFC-090](../rfc/RFC-090-hybrid-retrieval.md) | **Partial** (not built: the `corpus_coverage` intent, the intent override, the corpus scope bar, the card's show, title and date header and confidence, the contradiction badge, the per-intent layouts): product surface for corpus search over the hybrid backend. |
| [PRD-033](PRD-033-search-powered-surfaces.md) | Search-Powered Surface Enhancements | [RFC-094](../rfc/RFC-094-search-powered-surfaces-query-layer.md), [090](../rfc/RFC-090-hybrid-retrieval.md) | **Partial** (person and topic sections from extensions; not built: the compound insight card, the Insights/Transcript/Both toggle, the Digest's cross-show band, edge weights, search volume per topic): how each viewer surface consumes the shipped foundation; the shared query layer is RFC-094. |
| [PRD-047](PRD-047-multilingual-ingest.md) | Multilingual Ingest (source-language capture, English-normalized intelligence) | RFC-124, 005, 106, 109 | **Partial** (RFC-124 Phases 0-3 built; Phase 4 not): transcribes and diarizes episodes in their source language, then produces an aligned English derived transcript that every existing intelligence layer reads. |
| [PRD-049](PRD-049-asset-inventory-and-findings.md) | Asset inventory and findings: what concerns me | RFC-153 | **Draft, for review**: a person or a company records what is theirs (software, places, accounts) and sees the known events that concern it, each with its path and sources, and answers with a standard status. No model, nothing guessed, nothing leaves the installation |

## Implemented PRDs

| PRD | Title | Version | Related RFCs | Description |
| --- | ----- | ------- | ------------ | ----------- |
| [PRD-001](PRD-001-transcript-pipeline.md) | Transcript Acquisition Pipeline | v2.0.0 | RFC-001, 002, 003, 004, 008, 009 | Core pipeline for downloading transcripts |
| [PRD-002](PRD-002-whisper-fallback.md) | Whisper Fallback Transcription | v2.0.0 | RFC-004, 005, 006, 008, 010 | Automatic transcription fallback |
| [PRD-003](PRD-003-user-interface-config.md) | User Interfaces & Configuration | v2.0.0 | RFC-007, 008, 009 | CLI interface and configuration |
| [PRD-004](PRD-004-metadata-generation.md) | Per-Episode Metadata Generation | v2.2.0 | RFC-011, 012 | Structured metadata documents |
| [PRD-005](PRD-005-episode-summarization.md) | Episode Summarization | v2.3.0 | RFC-012 | Automatic summary generation |
| [PRD-006](PRD-006-openai-provider-integration.md) | OpenAI Provider Integration | v2.4.0 | RFC-013, 017, 021, 022, 029 | OpenAI API as optional provider |
| [PRD-008](PRD-008-speaker-name-detection.md) | Automatic Speaker Name Detection | v2.1.0 | RFC-010 | Auto-detect host/guest names via NER |
| [PRD-009](PRD-009-anthropic-provider-integration.md) | Anthropic Provider Integration | v2.4.0 | RFC-032 | Anthropic Claude API as optional provider |
| [PRD-010](PRD-010-mistral-provider-integration.md) | Mistral Provider Integration | v2.5.0 | RFC-033 | Mistral AI as complete OpenAI alternative |
| [PRD-011](PRD-011-deepseek-provider-integration.md) | DeepSeek Provider Integration | v2.5.0 | RFC-034 | DeepSeek AI - ultra low-cost provider |
| [PRD-012](PRD-012-gemini-provider-integration.md) | Google Gemini Provider Integration | v2.5.0 | RFC-035 | Google Gemini - 2M context, native audio |
| [PRD-013](PRD-013-grok-provider-integration.md) | Grok Provider Integration (xAI) | v2.5.0 | RFC-036 | Grok - xAI's AI model with real-time information access |
| [PRD-014](PRD-014-ollama-provider-integration.md) | Ollama Provider Integration | v2.5.0 | RFC-037 | Ollama - fully local/offline, zero cost |
| [PRD-017](PRD-017-grounded-insight-layer.md) | Grounded Insight Layer (GIL) | v2.6.0–v2.7 | RFC-042, 044, 049, 050, 052, 062, 072, 097 | Single-layer GIL + cross-layer bridge shipped: `gi.json` schema v3.0, Insight Explorer, ABOUT/MENTIONS_PERSON/MENTIONS_ORG attribution per Insight, CIL resolver+registry, `insight_type` marking. Postgres projection ([RFC-051](../rfc/RFC-051-database-projection-gil-kg.md), Draft) remains as orthogonal persistence-layer scope. |
| [PRD-019](PRD-019-knowledge-graph-layer.md) | Knowledge Graph Layer (KG) | v2.6.0–v2.7 | RFC-042, 044, 052, 055, 056, 062, 072, 097 | Single-layer KG + cross-layer bridge shipped: `kg.json` schema v2.0, Person/Org/Podcast first-class node types, entity identity via CIL (`entity:person:` → `person:`), `kg` CLI + entity roll-up + export. Postgres projection ([RFC-051](../rfc/RFC-051-database-projection-gil-kg.md), Draft) and asymptotic entity resolution remain open as orthogonal scope. |
| [PRD-021](PRD-021-semantic-corpus-search.md) | Semantic Corpus Search | v2.6.0–v2.7 | RFC-061, 062, 090 | Shipped end-to-end: FAISS Phase 1 ([RFC-061](../rfc/RFC-061-semantic-corpus-search.md)) → LanceDB-first hybrid (BM25 + dense + RRF, [RFC-090](../rfc/RFC-090-hybrid-retrieval.md), [ADR-099](../adr/ADR-099-lancedb-first-single-index-search.md), PR #1010); FAISS retired. Corpus topic clustering layer shipped with `topic_clusters.json` + viewer compound parents. Platform backends ([RFC-070](../rfc/RFC-070-semantic-corpus-search-platform-future.md)) **Superseded** by the LanceDB path. |
| [PRD-022](PRD-022-corpus-library-episode-browser.md) | Corpus Library & Episode Browser | v2.6.0 | RFC-067, 062, 061, 063 | Filesystem-first catalog in viewer: feeds/episodes, summaries, similar episodes, handoff to graph and semantic search ([RFC-067](../rfc/RFC-067-corpus-library-api-viewer.md) Phases 1–3) |
| [PRD-023](PRD-023-corpus-digest-recap.md) | Corpus Digest & Library Glance | v2.6.0 | RFC-068, 067, 061, 062 | Digest tab + 24h Library glance: diverse recent episodes, global topic bands, GI/KG badges, search/graph handoffs ([RFC-068](../rfc/RFC-068-corpus-digest-api-viewer.md)) |
| [PRD-024](PRD-024-graph-exploration-toolkit.md) | GI/KG Graph Exploration Toolkit | v2.6.0 | RFC-069, 062 | Graph tab toolkit: zoom 100%/%, Shift+drag box zoom, minimap v1, degree bucket filter, built-in layouts, edge filters ([RFC-069](../rfc/RFC-069-graph-exploration-toolkit.md)) |
| [PRD-025](PRD-025-corpus-intelligence-dashboard-viewer.md) | Corpus Intelligence Dashboard (Workbench) | v2.6.0 | RFC-071, 062, 063, 061, 067, 068 | **Dashboard** tab: **Pipeline** vs **Content intelligence** Chart.js panels; corpus stats, manifest, **`run.json`** scan, index/digest glance ([RFC-071](../rfc/RFC-071-corpus-intelligence-dashboard-viewer.md)) |
| [PRD-026](PRD-026-topic-entity-view.md) | Topic Entity View | — | RFC-088, 062, 069, 055 | Topic Entity View consuming the `topic_cooccurrence_corpus` (co-occurring topic chips) and `temporal_velocity` (velocity badge) enrichments (RFC-088 chunk 6c, 2026-06-27) |
| [PRD-032](PRD-032-hybrid-corpus-search.md) | Hybrid Corpus Search (backend) | v2.6.0 | [RFC-090](../rfc/RFC-090-hybrid-retrieval.md), [091](../rfc/RFC-091-kg-proximity-signal.md), [092](../rfc/RFC-092-ml-query-router.md) | Two-tier index, BM25 + dense + RRF with compounds, hybrid on by default (RFC-090). KG proximity rejected (RFC-091); the ML router is RFC-092 (Draft). |
| [PRD-044](PRD-044-operator-shows-library.md) | Operator Shows Library (shows-first browse) | after v2.7.0 | RFC-104 | The Shows mode of the Library tab: a grid of shows, then a show's episodes |
| [PRD-045](PRD-045-search-v3-query-workspace.md) | Search v3 — Query Workspace (operator viewer) | after v2.7.0 | RFC-107 | Search as a main tab and shell-wide query surface, merging Search and Explore |

## Superseded PRDs

| PRD | Title | Superseded by | Description |
| --- | ----- | ------------- | ----------- |
| [PRD-018](PRD-018-database-projection-gil-kg.md) | Database Projection for GIL and KG | [ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md) | Projected the file-based GIL and KG artifacts into a database; the database became the source of truth instead. |

## Gap analysis {:#gaps}

**Counts (reconcile when adding PRDs):** **35** PRD documents -- **10** open above (all Partial),
**24** implemented, **1** superseded.
Use **`Implemented (vX.Y.Z)`**, **`Partial`**, **`Draft`** or **`Superseded`** in PRD headers —
not **`Completed`** (that label is for RFCs).

| Gap type | What to do |
| --- | --- |
| **Partial PRD** | Finish the **open** RFCs named in that row before promoting the PRD to **Implemented**. |
| **Implemented PRD + open RFC** | Expected when the RFC is a **future** slice (e.g. PRD-017/019 still reference [RFC-051](../rfc/RFC-051-database-projection-gil-kg.md) Postgres projection as future scope). |
| **Viewer / UI** | [UX specifications](../uxs/index.md) and the [E2E surface map](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/e2e/E2E_SURFACE_MAP.md). |
| **Architecture vs code** | [ADR index — Gap analysis](../adr/index.md#gaps) **Code** column. |

**Open-program themes:** Ops observability product gaps
([PRD-016](PRD-016-operational-observability-pipeline-intelligence.md) -- distinct from viewer
[PRD-025](PRD-025-corpus-intelligence-dashboard-viewer.md)), viewer operator surface
([PRD-030](PRD-030-viewer-feed-sources-and-pipeline-jobs.md)), search surfaces
([PRD-031](PRD-031-search.md), [PRD-033](PRD-033-search-powered-surfaces.md)), and multilingual
ingest ([PRD-047](PRD-047-multilingual-ingest.md) Phase 4), and the Consumer Learning Platform
roll-out.

**Related:** [RFC gap analysis](../rfc/index.md#gaps) (technical backlog), [ADR gap analysis](../adr/index.md#gaps)
(decisions and implementation state).

## Quick Links

- **[Architecture](../architecture/ARCHITECTURE.md)** - System design and module responsibilities
- **[RFCs](../rfc/index.md)** - Technical design documents
- **[Releases](../releases/index.md)** - Release notes and version history

---

## Creating New PRDs

Use the **[PRD Template](PRD_TEMPLATE.md)** as a starting point for new product requirements documents.
