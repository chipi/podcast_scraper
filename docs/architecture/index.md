# Architecture

This directory contains architectural documentation for podcast_scraper — the current
system design, quality constraints, testing approach, data contracts, and the platform
vision for where the system is heading.

## Current state

| Document | Purpose |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | System design — pipeline flow, module map, configuration, ways to run, ADR index |
| [Corpus artifacts and viewer surfaces](CORPUS_ARTIFACTS_AND_SURFACES.md) | Pipeline artifact inventory, API route dependencies, viewer tab map |
| [Non-Functional Requirements](NON_FUNCTIONAL_REQUIREMENTS.md) | Quality constraints — performance, security, reliability, observability, maintainability, scalability |
| [Testing Strategy](TESTING_STRATEGY.md) | Test pyramid, patterns, decision criteria, CI integration |
| [Agent-navigable codebases](AGENT_NAVIGABLE_CODEBASE.md) | Why the repo is documented and governed as it is — routing over restating, guarding pointers, and how to apply it to another project |
| [Tech Debt](TECH_DEBT.md) | Recognised technical debt -- current coping strategy, options, and triggers to revisit |
| [Database architecture](DATABASE.md) | How app state and the corpus live in Postgres: schemas and roles, how a process reaches its data, how the schema changes, imports, and the corpus schema (leases, audience, projections) |
| [Database reference](DATABASE_REFERENCE.md) | The database settings, the `db` commands and the known problems |
| [Test-corpus fixture ladder](TEST_CORPUS_FIXTURE_LADDER.md) | Every failure the test-corpus fixtures actually hit; the authority on what corpus v4 must add |
| [Viewer async stability](VIEWER_ASYNC_STABILITY.md) | HTTP timeouts, `StaleGeneration` gates, request dedupe and corpus graph load hardening for `web/workbench/` |
| [Viewer Frontend Architecture](VIEWER_FRONTEND_ARCHITECTURE.md) | Internal architecture of the GI/KG browser viewer SPA (`web/workbench/`): stack, component tree, stores, API layer |
| [Viewer graph — implementation specification](VIEWER_GRAPH_SPEC.md) | Single place for Cytoscape load, lens window and episode cap, status line, default node types, stylesheet, gesture overlay and graph-focus entry points |

**HTTP / viewer:** Not a separate architecture doc — the FastAPI surface, `/api/*` (including Corpus Library, Corpus Digest, semantic search, and index management endpoints), and OpenAPI **`/docs`** are specified in the [Server Guide](../guides/SERVER_GUIDE.md) (see also [Architecture — Ways to run](ARCHITECTURE.md#ways-to-run-and-deploy)).

**Corpus search:** **Hybrid retrieval** (BM25 + dense vector via RRF over a two-tier LanceDB index, with compound results — RFC-090) is the **only** search backend; the earlier FAISS vector search (RFC-061) was retired and there is no fallback ([ADR-099](../adr/ADR-099-lancedb-first-single-index-search.md)). KG-proximity was evaluated and rejected as a signal (RFC-091); relational structure comes from typed edges. See [Architecture — Phase 5a](ARCHITECTURE.md#phase-5a-corpus-search) and the [Server Guide](../guides/SERVER_GUIDE.md).

## Design notes for multi-phase work

Design notes for a body of work that ships in phases: its shape, what is built, the code facts it
rests on, and the decisions taken.

| Document | Purpose |
| --- | --- |
| [Multilingual ingest (v1)](MULTILINGUAL_ARC.md) | Source-language capture with English-normalized intelligence — current behaviour, the phase ladder, what is built, the code facts the design rests on, and the design decisions D-1…D-44. Pulls together [PRD-047](../prd/PRD-047-multilingual-ingest.md) and [RFC-124](../rfc/RFC-124-multilingual-transcription-and-translation.md) |
| [Multilingual ingest (v2)](MULTILINGUAL_ARC_V2.md) | The continuation — everything deferred out of v1 with the reason: claim verification, quality estimation, the language badge and filter, the turns consumers, cross-lingual retrieval, word-level anchors. Status: planned; the translated-from label and the language badge are built |

## Target state

| Document | Purpose |
| --- | --- |
| [Platform Architecture Blueprint](PLATFORM_ARCHITECTURE_BLUEPRINT.md) | Platform plan — multi-tenant platform, distributed ML, two-tier deployment, observability, deployment lifecycle. Its history note lists what was superseded or not built. Concrete RFCs are broken out from individual sections as implementation begins. |

## Data contracts (ontology specifications)

| Folder | Contents |
| --- | --- |
| [corpus/ontology-v3.md](corpus/ontology-v3.md) | **Unified corpus ontology v3**: KG 3.0, which every served KG file has been since the KG 3.0 corpus migration (`0051_kg_3_0`, [Corpus upgrade framework](../guides/CORPUS_UPGRADE.md)). Content types and sources as nodes ([ADR-178](../adr/ADR-178-ontology-v3-in-two-halves.md)) |
| [corpus/news-item-1.0.md](corpus/news-item-1.0.md) | The news item contract (`news-item-1.0`): fields, layout and skip reasons of a news article |
| [corpus/ontology.md](corpus/ontology.md) | **Unified corpus ontology (v2)**: the KG 2.x names readers still accept, and the GI contract. Two-tier edge contract, `Person`/`Organization`/`Podcast` first-class, ABOUT/MENTIONS_PERSON/MENTIONS_ORG, `insight_type`+`position_hint`. ([RFC-097](../rfc/RFC-097-unified-kg-gi-ontology-v2.md)) |
| [gi/](gi/ontology.md) | Grounded Insight Layer (GIL) ontology — **superseded by `corpus/ontology.md` for v3.0+**; retained as the reference for v1 and v2 data |
| [kg/](kg/README.md) | Knowledge Graph (KG) ontology — **superseded by `corpus/ontology.md` for v2.0+**; retained as the reference for v1 data |

## Diagrams

Generated architecture visualizations. See [diagrams/](diagrams/README.md) for the full
list and regeneration instructions.
