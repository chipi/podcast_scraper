# Knowledge Graph Guide

This guide documents the **Knowledge Graph Layer (KG)**: structured **entities**,
**topics**, and **relationships** extracted from episode content for linking and discovery. It
is for operators who enable KG and for developers who read `*.kg.json`. By the end you can turn KG
on, choose how topics and entities are extracted, size the extraction for your model, and read
what went wrong when a graph comes out thin. It complements the Grounded Insight Layer
documentation, which covers evidence-backed insights (`gi.json`).

KG is specified in [PRD-019](../prd/PRD-019-knowledge-graph-layer.md) and
[RFC-055](../rfc/RFC-055-knowledge-graph-layer-core.md) /
[RFC-056](../rfc/RFC-056-knowledge-graph-layer-use-cases.md). It ships as `generate_kg` with a
per-episode `*.kg.json`, a configurable extraction source (`kg_extraction_source`: `provider` or
`metadata_only`), and the `kg` CLI.

---

## What Is the Knowledge Graph Layer?

KG answers: *“What entities and relationships can we extract or infer from this corpus?”*
It is **not** a rename of grounded insights. **GIL** (`gi`, `gi.json`) remains
**evidence-first** (insights and quotes). **KG** uses its **own** per-episode artifact and
**`kg`** CLI namespace.

| Aspect | GIL (PRD-017) | KG (PRD-019) |
| --- | --- | --- |
| Primary question | What is claimed, and what evidence supports it? | What is linked to what (entities, themes)? |
| Canonical artifact | `gi.json` | `*.kg.json` next to metadata (same basename as `.metadata.json`) |
| User-facing CLI | `gi` | `kg` |

---

## How KG fits with summaries and grounded insights

Episode **summaries**, **KG**, and **grounded insights (GIL)** are complementary:

| Layer | Role |
| --- | --- |
| **Summaries** ([PRD-005: Episode summarization](../prd/PRD-005-episode-summarization.md)) | **Consume** quickly: skim what an episode is about (low friction, broad coverage). |
| **KG (this guide)** | **Navigate** across many episodes: who and what show up, how themes and entities connect. |
| **Grounded insights** | **Key value and trust**: takeaways linked to **verbatim quotes** when the grounding stack succeeds. |

Summaries are not a substitute for verification when claims matter; **GIL** is where you **stress-test** takeaways against the transcript. **KG** helps you **move around** your library; it does not replace reading summaries or checking grounded insights for defensible claims.

---

## Enabling KG

- **Config:** `generate_kg: true` (default `false`). Requires `generate_metadata: true`
  (same rule as GIL).
- **CLI:** `--generate-kg` (with `--generate-metadata`).

KG runs during **metadata generation**, on the cleaned transcript. Keep the transcript on disk so
`provider` extraction can read it; `extraction.transcript_ref` stays in the artifact for
provenance.

### Extraction sources

`kg_extraction_source` (CLI `--kg-extraction-source`) takes two values. The default is `provider`
(`config.py`, `kg_extraction_source`).

| `kg_extraction_source` | Behavior |
| --- | --- |
| `provider` (default) | Calls `extract_kg_graph()` on the transcript text with the backend named by **`kg_extraction_provider`**, or by **`summary_provider`** when that is unset. The reply gives **Topic** nodes and entity nodes (**Person**, **Organization**, **Object**). `extraction.model_version` is `provider:<model>`. |
| `metadata_only` | **Episode** and **Podcast** nodes plus the hosts and guests the pipeline detected. No LLM call and no topics. `extraction.model_version` is `metadata_only`. |

The earlier values `stub` and `summary_bullets` are gone. The pipeline never builds Topic nodes
from summary bullets, because bullets are sentences, not subjects
([ADR-156](../adr/ADR-156-topics-come-only-from-the-extractor.md)). The JSON schema still
lists `stub` and `summary_bullets` as `model_version` values so artifacts written earlier stay valid; nothing
writes them now.

Related settings:

| Setting | CLI flag | Default | Effect |
| --- | --- | --- | --- |
| `kg_extraction_provider` | `--kg-extraction-provider` | unset (use `summary_provider`) | Backend for `extract_kg_graph`; same names as `summary_provider` |
| `kg_extraction_model` | `--kg-extraction-model` | unset (the provider's summary model) | Chat model override for the KG call |
| `kg_max_topics` | `--kg-max-topics` | `20` (range 1 to 20) | Topic nodes kept; also sizes the reply budget |
| `kg_max_entities` | `--kg-max-entities` | `15` (range 1 to 50) | Entity nodes kept; also sizes the reply budget |
| `kg_merge_pipeline_entities` | `--no-kg-merge-pipeline-entities` turns it off | `true` | Adds detected hosts and guests after the LLM entities, deduped by entity kind and name |
| `kg_extraction_use_ner_prepass` | none | `true` | Seeds the prompt with person and organization candidates from a spaCy pass; supplied by the installed extension, so without one the prompt carries no candidates |

### KG LLM provider vs summary provider {#kg-llm-provider-vs-summary-provider}

- **`kg_extraction_provider`** (config) / **`--kg-extraction-provider`** (CLI): optional.
  **Unset** means reuse **`summary_provider`** for KG LLM calls: one client, no extra
  init/cleanup.
- **Set** to another registered summarization backend (for example OpenAI for summaries,
  Gemini for KG) when you want **`extract_kg_graph`** to run on a **different** stack than episode
  summarization. The pipeline calls **`create_summarization_provider` → `initialize()`** for that
  episode and **`cleanup()`** afterward when the instance is not the summary provider (the same
  pattern as the grounded-insight evidence providers).
- **Field reference:** [Configuration API — Knowledge Graph (KG)](../api/CONFIGURATION.md#knowledge-graph-kg).

### Local ML summarizers produce no topics

`transformers` (the default `summary_provider`) has no `extract_kg_graph`: it returns nothing. With
`kg_extraction_source: provider` and an ML backend, the graph has no Topic nodes. The CLI logs a
warning at start (outside the test suite), the pipeline logs one per episode, and the graph holds
the Episode and Podcast nodes plus detected hosts and guests. Set `kg_extraction_provider` to an
LLM backend, or use `metadata_only` if you want that reduced graph on purpose.

### Limits and failure behavior

An LLM KG call is sized from the model's window so that a long episode does not make the call fail
(`kg/llm_extract.py`):

- **Reply budget.** The reply budget scales with what the prompt asks for: `kg_response_tokens`
  allows 500 characters per topic, 660 per entity and 64 for the wrapper, at 4.0 characters per
  token. At the defaults (20 topics, 15 entities) that is 4,991 tokens.
- **Transcript window.** The transcript is clipped so the prompt, the reply budget and a safety
  margin fit the served window of the model: the provider's `served_context_tokens` for that model,
  else its declared `max_context_tokens`. Tokens are counted with the provider's tokenizer where it
  has one, else estimated pessimistically. A clipped text ends with `[Transcript truncated.]`. If
  the provider reports no window, the text goes uncut.
- **Small windows.** If less than 1,024 tokens of transcript fit, the call still runs and a warning
  names `kg_max_topics` and `kg_max_entities`: lower them, or serve a larger context. If nothing
  fits, there is no call and a warning says so.
- **A cut reply keeps its complete nodes.** When the model stops at its budget
  (`finish_reason` `length`), the reply is closed after its last complete topic or entity and
  parsed again. The pipeline logs a WARNING naming the episode, records the show event
  `kg_reply_salvaged`, and increments the Prometheus counter `kg_salvaged_cut_total{provider}`. A
  complete reply that is malformed is not salvaged.
- **No usable reply.** When the provider returns nothing, the pipeline logs a warning and records
  the show event `kg_extraction_failed` with the provider and `finish_reason`; the graph has no
  Topic nodes and `extraction.model_version` is `provider:extraction_failed`. When a
  fallback-aware provider returns nothing without raising, the call goes once more through its
  fallback chain before the pipeline gives up. With no extraction
  provider at all, `model_version` is `no_extractor`; that value marks a misconfiguration and is
  kept apart from the deliberate `metadata_only`.

---

## Output Artifacts

- **File:** `metadata/<episode_basename>.kg.json` (alongside `.metadata.json` / `.gi.json`).
- **Ontology:** the pipeline writes the unified corpus ontology
  ([`corpus/ontology.md`](../architecture/corpus/ontology.md)): **Podcast**, **Episode**,
  **Topic**, **Person**, **Organization** and **Object** nodes, with `HAS_EPISODE` and `MENTIONS`
  edges. The KG-specific history is in [`kg/ontology.md`](../architecture/kg/ontology.md).
- **Schema version:** the pipeline writes `schema_version` `2.1`. The reader (`kg/schema.py`)
  accepts `2.0`, `2.1` and `3.0`; `3.0` is the content-type-neutral shape described in
  [ontology v3](../architecture/corpus/ontology-v3.md). Versions `1.0` to `1.2` are rejected: move
  an older corpus with `cli upgrade run`.
- **Schema:** [docs/architecture/kg/kg.schema.json](../architecture/kg/kg.schema.json) (2.x) and
  [kg.v3.schema.json](../architecture/kg/kg.v3.schema.json) (3.0). Validate with
  `make validate-kg-schema [ARTIFACTS_DIR=path]`.

Episode **metadata** includes `knowledge_graph` when KG ran: `artifact_path`, `node_count`,
`edge_count`, `generated_at`, `schema_version` (provenance only; the full graph is in `kg.json`).

---

## bridge.json and shared identities

**KG** and **GIL** keep **separate** artifacts ([ADR-052](../adr/ADR-052-separate-gil-and-kg-artifact-layers.md)). The **canonical identity layer** ([ADR-086](../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md)) adds **`bridge.json`** per episode: a compact join table of **canonical** ids (`person:…`, `topic:…`, `org:…`) with **`display_name`** and source flags so clients can align **entity/topic nodes** in `kg.json` with **people and topics** referenced from `gi.json` without a single merged ontology file.

The bridge is written by the installed extension, together with the grounded-insight stage (see
[Pipeline and workflow](PIPELINE_AND_WORKFLOW.md)). Without one, `kg.json` is written and
`bridge.json` is not. Reading it through the server is described in the [Server Guide](SERVER_GUIDE.md).

---

## CLI (`kg` namespace)

Run as `python -m podcast_scraper.cli kg <subcommand> ...` (same entrypoint as `gi`).

| Subcommand | Purpose |
| --- | --- |
| **`kg validate`** | Validate one or more paths (files or directories) against `kg.schema.json`. Use **`--strict`** for full JSON Schema. **`-q`** / **`--quiet`**: only failures. |
| **`kg inspect`** | Summarize one episode artifact: **`--episode-path`** to `.kg.json`, or **`--output-dir`** + **`--episode-id`** (multi-feed **corpus parent** OK). Use **`--feed-id`** (`feed.feed_id`) when the same `episode_id` appears in multiple feeds ([CONFIGURATION.md — RSS and multi-feed](../api/CONFIGURATION.md#rss-and-multi-feed-corpus-github-440)). **`--format json`** for machine output. |
| **`kg export`** | Scan **`--output-dir`** for all `*.kg.json`. **`--format ndjson`** (default) or **`merged`**. **`--out PATH`** or stdout. **`--strict`** to require schema-valid artifacts. |
| **`kg entities`** | Cross-episode **entity roll-up** (counts, episodes, mentions). **`--min-episodes N`**, **`--format json`**. |
| **`kg topics`** | **Topic pair co-occurrence** within the same episode. **`--min-support N`**, **`--format json`**. |

See [CLI reference](../api/CLI.md#knowledge-graph-kg-subcommands) for examples.

---

## Consumption and integration

- **File-based**: Scan per-episode KG JSON for corpus analytics (see RFC-056 use cases).
- **Browser viewer (v2)**: `web/workbench/` + `python -m podcast_scraper.cli serve --output-dir …`
  (needs `[dev]`, built `dist/`). Graph, dashboard, search, explore on the same corpus root.
  See
  [web/workbench/README.md](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md).
- **Database**: Optional relational projection per [PRD-018](../prd/PRD-018-database-projection-gil-kg.md) /
  [RFC-051](../rfc/RFC-051-database-projection-gil-kg.md) — **separate** from GIL tables.

---

## Validation and troubleshooting

- **Strict JSON Schema:** `make validate-kg-schema` or
  `python scripts/tools/validate_kg_schema.py path/to/dir-or-file.kg.json`, or
  `python -m podcast_scraper.cli kg validate PATH [PATH...] --strict`
- **PRD-019 metrics (optional gates):** `make kg-quality-metrics DIR=path/to/run`
  or `python scripts/tools/kg_quality_metrics.py path … [--enforce --strict-schema]`.
  CI runs the same enforce pass as GIL on `tests/fixtures/gil_kg_ci_enforce` via
  `make quality-metrics-ci`.
- **Fixture:** `tests/fixtures/kg/minimal.kg.json` for smoke checks.
- **Acceptance configs:** full-pipeline YAML for acceptance runs lives under `config/acceptance/`
  (see its `README.md`). `kg_extraction_source` is `provider` unless a config sets otherwise.

Run metrics export (`metrics.json`) includes KG rollups: `kg_artifacts_generated`, `kg_failures`,
`kg_provider_extractions`, `kg_topic_nodes_total`, `kg_entity_nodes_total` (Person, Organization
and Object nodes), `kg_extractions_no_llm` (artifacts whose `model_version` does not start with
`provider:`, such as `metadata_only` and `no_extractor`), `kg_extractions_provider` (artifacts whose
`model_version` starts with `provider:`), `kg_avg_topics_per_artifact` and
`kg_avg_entities_per_artifact`.

Failures during KG write are **non-fatal** (metadata is still written); check logs for
`KG artifact generation failed`. Common causes: disk permissions, or schema drift if
`kg.schema.json` was tightened without updating the builder.

**Empty or tiny graphs.** Read `extraction.model_version` in `*.kg.json`:

| `model_version` | Meaning | What to do |
| --- | --- | --- |
| `provider:<model>` | A transcript extraction produced nodes | Nothing; if the graph is small, check the warnings above for a cut reply or a clipped transcript |
| `provider:extraction_failed` | A provider was configured and returned nothing | Check the log for the KG warning and the show event `kg_extraction_failed`; an ML `summary_provider` always lands here |
| `no_extractor` | `kg_extraction_source` is `provider` but no extraction provider produced topics | Set `kg_extraction_provider` or `summary_provider` to an LLM backend |
| `metadata_only` | Deliberate reduced mode | Set `kg_extraction_source: provider` for topics |

Validate artifacts with `kg validate --strict` and inspect counts via `kg inspect --format json`.

**JSONL metrics:** When `jsonl_metrics_enabled` is on, `episode_finished` lines include `kg_sec` (wall time for KG for that episode). `run_finished` lines include the KG rollups (`kg_artifacts_generated`, `kg_failures`, `kg_provider_extractions`, `kg_extractions_no_llm`, `kg_extractions_provider`, node totals) alongside the existing GI fields.

---

## What KG v1 ships and what it does not {#recorded-product-decisions-v1-kg}

KG is deliberately shallow. This table says what a reader can rely on.

| Area | What ships |
| --- | --- |
| **Extraction and ML** | Topics and entities come only from an LLM `extract_kg_graph` call on the transcript, or are left out (`metadata_only`). A local ML `summary_provider` produces no topics. See [Extraction sources](#extraction-sources). |
| **Entity and topic identity** | Ids are slugs of the extracted names. There is no web-scale entity resolution ([PRD-019](../prd/PRD-019-knowledge-graph-layer.md) non-goals), so `kg entities` and `kg topics` count names as extracted and the counts are indicative, not a curated knowledge base. |
| **Consumption CLI** | `kg validate`, `inspect`, `export`, `entities` and `topics`: file scans and aggregations ([RFC-056](../rfc/RFC-056-knowledge-graph-layer-use-cases.md)). There is no `kg query` and no natural-language layer. |
| **Links to grounded insights** | The KG extraction in this repository writes no insight or quote links into `kg.json`. The layers are joined afterwards by the installed extension's passes and the `bridge.json` identity join. |
| **Scale and SQL** | File-based consumption first. The Postgres projection ([PRD-018](../prd/PRD-018-database-projection-gil-kg.md), [RFC-051](../rfc/RFC-051-database-projection-gil-kg.md)) is separate and optional. |

---

## Related documents

- [PRD-005: Episode summarization](../prd/PRD-005-episode-summarization.md) — summaries as the consumption layer alongside KG and GIL.
- [PRD-019: Knowledge Graph Layer](../prd/PRD-019-knowledge-graph-layer.md)
- [RFC-055: KG — Core Concepts & Data Model](../rfc/RFC-055-knowledge-graph-layer-core.md)
- [RFC-056: KG — Use Cases & Consumption](../rfc/RFC-056-knowledge-graph-layer-use-cases.md)
- [PRD-017: Grounded Insight Layer](../prd/PRD-017-grounded-insight-layer.md) (GIL)
- [Development Guide — GI / KG browser viewer](DEVELOPMENT_GUIDE.md#gi-kg-browser-viewer-local-prototype) — v2 viewer + legacy UI for `kg.json` / `gi.json`
