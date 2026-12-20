# Roadmap

This document lists **open work only** — items that are not yet fully implemented in this repository. For completed work, see [RFC index](rfc/index.md) (Completed table) and [Release notes](releases/index.md).

This repository is the open platform (pipeline, corpus, search, the Workbench and the extension seams; scope in [ADR-170](adr/ADR-170-private-repo-split-platform-common-apps.md)). Work that belongs to an installed extension, a downstream build or the research repository is not tracked here.

**Last audited**: 2026-11-17 (PRD / RFC / ADR **Gap analysis** sections on each index:
[`docs/prd/index.md`](prd/index.md#gaps), [`docs/rfc/index.md`](rfc/index.md#gaps),
[`docs/adr/index.md`](adr/index.md#gaps)). Each item's status is the one its own RFC, PRD or ADR states.

## Current Status

- **Open RFCs**: see the [RFC index](rfc/index.md) (Open table). Each is **Draft** (its decision still open) or **Accepted** (decided, partly built).
- **Open PRDs**: see the [PRD index](prd/index.md) (Open table).
- **Direction already decided**: Postgres is the source of truth for app state ([ADR-169](adr/ADR-169-the-database-is-the-source-of-truth.md)), which supersedes the Postgres-projection plan ([RFC-051](rfc/RFC-051-database-projection-gil-kg.md)).

**Completed reference (not backlog):** [RFC-062](rfc/RFC-062-gi-kg-viewer-v2.md) Workbench v2; [RFC-063](rfc/RFC-063-multi-feed-corpus-append-resume.md)–[RFC-071](rfc/RFC-071-corpus-intelligence-dashboard-viewer.md) v2.6.0 corpus/viewer track; [RFC-084](rfc/RFC-084-corpus-backup-manifest-and-version-aware-restore.md) / [RFC-085](rfc/RFC-085-graph-handoff-orchestrator-retrospective.md) / [RFC-086](rfc/RFC-086-viewer-test-pyramid-and-production-shaped-fixtures.md) v2.6.0 stabilization track ([ADR-092](adr/ADR-092-corpus-snapshot-backup-manifest-and-newest-compatible-restore.md), [ADR-094](adr/ADR-094-graph-handoff-orchestrator-fsm.md), [ADR-095](adr/ADR-095-viewer-test-pyramid.md)); [RFC-090](rfc/RFC-090-hybrid-retrieval.md) hybrid retrieval over LanceDB.

## Tier 1 — Active / Near-Term

Items in progress or next up.

| Pri | Item | Type | Status | Gaps | Impact |
| --- | --- | --- | --- | --- | --- |
| **1** | [RFC-124](rfc/RFC-124-multilingual-transcription-and-translation.md) / [PRD-047](prd/PRD-047-multilingual-ingest.md) | RFC | **Accepted** | Phases 0-3 built ([Multilingual Arc](architecture/MULTILINGUAL_ARC.md)); Phase 4 not built; the translation model waits on the V.3b benchmark | High |
| **2** | [RFC-092](rfc/RFC-092-ml-query-router.md) | RFC | **Draft** | Rules router shipped; the ML classifier is gated on eval data | Medium |

## Tier 2 — Workbench and pipeline

| Pri | Item | Type | Status | Gaps | Impact |
| --- | --- | --- | --- | --- | --- |
| **3** | [RFC-105](rfc/RFC-105-cross-feed-audio-llm-pipelining.md) | RFC | **Draft** | Shared queue across feeds so the next feed's audio work overlaps the previous feed's LLM tail | Medium |
| **4** | [RFC-053](rfc/RFC-053-adaptive-summarization-routing.md) | RFC | **Draft** | No episode profiling or content-type routing in the pipeline | Medium |
| **5** | [PRD-027](prd/PRD-027-enriched-search.md) | PRD | **Partial** | The `QueryEnricher` protocol and `/api/search?enrich_results=true` wiring ship; this repository registers no query enricher, installed extensions add them | Medium |
| **6** | [RFC-139](rfc/RFC-139-every-entity-every-source.md) | RFC | **Accepted** | Not built: counts per source type in `entity_item_counts`, the source-agnostic entity readers, the cross-corpus identity build; built: the content-type hooks and the per-type `counts` on cards | Medium |
| **7** | [RFC-134](rfc/RFC-134-news-as-the-second-content-type.md) | RFC | **Accepted** | Not built: News 2.0 (grounded insights for news, corrected articles as versions, summaries across news); built: the seams, the v3 schema half, News 1.0 | Medium |
| **8** | [RFC-136](rfc/RFC-136-podcasting-2-0-tags.md) | RFC | **Accepted** | Not built: the steps after step 1 (the features that read the tags); built: capture, typed fields, storage, migration 0063 | Medium |
| **9** | [RFC-109](rfc/RFC-109-per-episode-observability-manifest.md) | RFC | **Accepted** | Not built: phase 3 (moving `metadata.processing` to the manifest) and phase 4 (the dashboard); built: the manifest and its ledger table | Medium |

## Tier 3 — Quality, observability and developer experience

| Pri | Item | Type | Status | Gaps | Impact |
| --- | --- | --- | --- | --- | --- |
| **10** | [PRD-016](prd/PRD-016-operational-observability-pipeline-intelligence.md) | PRD | **Partial** | Test metrics, dashboards and the live monitor ship; operational observability umbrella still open | Medium |
| **11** | [RFC-116](rfc/RFC-116-autoresearch-driven-fixture-corpus.md) | RFC | **Draft** | Fixture corpus driven by real failure modes; the v3 text side has landed | Medium |
| **12** | [PRD-015](prd/PRD-015-engineering-governance-productivity.md) | PRD | **Partial** | Not built: AI review comments on pull requests, a per-pull-request coverage delta | Low |

## ADRs with remaining implementation work

Architectural decisions that are **Proposed**, **Accepted** with **Code = No**, or **Partial** (see [ADR index — Gap analysis](adr/index.md#gaps)):

| ADR | Title | Code | Blocked by / gap |
| :--- | :--- | :--- | :--- |
| [ADR-138](adr/ADR-138-ad-cleaning-as-a-standalone-stage.md) | Ad-cleaning as a standalone stage | Proposed | Its own open questions (which cleaner, caching, parallelism) |
| [ADR-054](adr/ADR-054-relational-postgres-projection-for-gil-and-kg.md) | Relational Postgres Projection | No | Its "files canonical" part is superseded by ADR-169 |
| [ADR-055](adr/ADR-055-adaptive-summarization-routing.md) | Adaptive Summarization Routing | No | RFC-053 (Draft) |
| [ADR-109](adr/ADR-109-per-episode-quality-telemetry.md) | Per-episode GI quality telemetry | Partial | The normalised rates, failure flags and run summary |
| [ADR-133](adr/ADR-133-metadata-vs-manifest-source-of-truth.md) | `metadata.json` vs the processing manifest | Partial | Dropping the duplicated fields from `metadata.json` |
| [ADR-139](adr/ADR-139-text-normalization-contract.md) | Text normalization contract | Partial | Search still has its own normalizer |
| [ADR-183](adr/ADR-183-the-graph-api.md) | The graph API | Partial | The structured `POST /api/graph/query` |
| [ADR-031](adr/ADR-031-mandatory-pre-release-validation.md) | Mandatory Pre-Release Validation | Partial | Pre-release checklist script |
| [ADR-047](adr/ADR-047-proactive-metric-regression-alerting.md) | Proactive Metric Regression Alerting | Partial | PR-comment and webhook scripts deliberately abandoned; alerting is operator-side |

## Dependency Graph

```text
RFC-090 (hybrid retrieval, Completed) ──► RFC-107 (Search v3, Completed); RFC-092 (ML router, Draft)
RFC-124 (multilingual, Accepted) ──► PRD-047
RFC-053 (adaptive routing, Draft) ──► ADR-055 (Accepted, not built)
ADR-169 (database is the source of truth) ──► supersedes RFC-051 and the "files canonical" part of ADR-054
```

## Related Documents

- **[PRDs](prd/index.md)** — Product requirements documents
- **[RFCs](rfc/index.md)** — Technical design documents
- **[ADR Index](adr/index.md)** — Architecture decision records (with implementation status)
- **[Architecture](architecture/ARCHITECTURE.md)** — System design and module responsibilities
- **[Releases](releases/index.md)** — Release notes and version history

---

**Last Updated**: 2026-11-17
**Next Review**: Quarterly (or as priorities shift)
