# KG Ontology (v1, historical)

> **Superseded for v2.0+ by [`docs/architecture/corpus/ontology.md`](../corpus/ontology.md).**
> The unified corpus ontology is the source of truth for KG schema v2.0+
> ([RFC-097](../../rfc/RFC-097-unified-kg-gi-ontology-v2.md)):
> `Entity(kind=...)` is replaced by first-class `Person` / `Organization` /
> `Podcast` nodes (and, from 2.1, `Object`); the `HAS_EPISODE` edge ships; `edge_class`
> metadata declares evidentiary / descriptive / discovery / structural / attribution per edge.
> KG 3.0, the content-type-neutral shape, is defined in
> [`corpus/ontology-v3.md`](../corpus/ontology-v3.md) ([ADR-178](../../adr/ADR-178-ontology-v3-in-two-halves.md))
> with the schema [`kg.v3.schema.json`](kg.v3.schema.json). This page describes the v1 shape and is
> kept for readers who meet an old artifact.

**Status:** historical. The pipeline no longer writes v1. It writes `schema_version` `2.1`
(`kg/pipeline.py`); the reader accepts `2.0`, `2.1` and `3.0`, and rejects `1.0` to `1.2`
(`kg/schema.py`, [ADR-101](../../adr/ADR-101-drop-legacy-kg-gi-shape.md)). Move an older corpus
with `cli upgrade run`. For design history see [PRD-019](../../prd/PRD-019-knowledge-graph-layer.md), [RFC-055](../../rfc/RFC-055-knowledge-graph-layer-core.md), and [RFC-056](../../rfc/RFC-056-knowledge-graph-layer-use-cases.md).

**What the pipeline writes now.** Nodes **Podcast**, **Episode**, **Topic**, **Person**,
**Organization** and **Object**; edges **HAS_EPISODE** (Podcast → Episode) and **MENTIONS** (Topic or
entity → Episode). `kg_extraction_source` is `provider` (default) or `metadata_only`, and
`extraction.model_version` is `provider:<model>`, `provider:extraction_failed`, `no_extractor` or
`metadata_only`. The `stub` and `summary_bullets` values that v1 artifacts carry no longer exist
([ADR-156](../../adr/ADR-156-topics-come-only-from-the-extractor.md)). See the
[Knowledge Graph Guide](../../guides/KNOWLEDGE_GRAPH_GUIDE.md) for how extraction works.

**The v1 shape.** The v1 builder emitted **Episode**, **Topic**, and **Entity** nodes plus
**MENTIONS** edges. **`RELATED_TO`** was defined in the schema for forward compatibility and was
never emitted. The sibling page for the grounded-insight layer is
[`docs/architecture/gi/ontology.md`](../gi/ontology.md).

**Scope:** The **Knowledge Graph Layer (KG)** models **entities, themes, and relationships** for discovery and linking. It is **not** the **Grounded Insight Layer (GIL)** (`docs/architecture/gi/ontology.md` — insights, quotes, grounding).

## Design principles

1. **Episode-anchored**: Every KG graph is produced **per episode** in v1; global merge is a logical union of files or a future projection layer.
2. **Stable IDs**: Episode nodes use `episode:{episode_id}`; Topic/Entity ids are global (slug-based) so merged graphs connect across episodes (see § Identity conventions).
3. **Explicit separation from GIL**: Do not reuse `Insight` / `Quote` semantics from GIL; cross-linking GIL and KG is **optional** and **post-v1** unless specified in RFC-055 updates.

## Identity conventions (v1)

| Node type | ID pattern (examples) |
| --- | --- |
| `Episode` | `episode:{episode_id}` (same anchor string as artifact `episode_id`; shared with GI) |
| `Topic` | `topic:{slug}` — global by normalized label slug (bullets or provider) |
| `Entity` | **v1.2:** `person:{slug}` or `org:{slug}`; properties use **`kind`**: `person` \| `org`. Person ids also have two **episode-scoped** forms for names that identify nobody globally — `person:speaker-{episode}-{n}` (an unresolved diarization voice) and `person:unresolved-{name}-{episode}` (a bare first name with no full-name candidate); see the [GI ontology](../gi/ontology.md) for why. **Legacy:** `entity:person:{slug}` / `entity:organization:{slug}` with **`entity_kind`** — migrate with `cli upgrade run` (migration `m0006`). Properties include **`name`** and optional **`label`**. In schema 2.x the `Entity` node is replaced by `Person`, `Organization` and `Object`. |

**Slug:** Derived from the topic label via the pipeline slugifier (lowercase, hyphenated, max length capped in code) — must be non-empty in artifacts.

**Edges:** **`MENTIONS`** is directed **`from`** the Topic or Entity **`to`** the Episode anchor node.

## Node types (v1)

Fields and enums are normative in **`kg.schema.json`**.

| Type | Description |
| --- | --- |
| `Episode` | Anchor: `podcast_id`, `title`, `publish_date` (required). Optional `audio_url`, `duration_ms` in schema for consumers; v1 builder does not set them. |
| `Entity` | `name`, `entity_kind` (`person` \| `organization`). Optional `label` (graph/UI; pipeline copies `name`). Optional `role`: `host`, `guest`, or `mentioned` (v1 builder sets one when emitting an Entity). Optional **`description`** (v1.1): short episode-specific context from LLM extraction. |
| `Topic` | `label`, `slug` (both required, non-empty). Optional **`description`** (v1.1) for richer embedding context. |

## Edge types (v1)

| Type | Description |
| --- | --- |
| `MENTIONS` | Topic or Entity **→** Episode (appears-in-episode). Optional `properties` object (often empty `{}`). |
| `RELATED_TO` | **Reserved** — not emitted by the v1 builder; allowed in schema for forward compatibility. |

> **RFC-091 decision (2026-06-03).** KG **proximity** (traversing these co-occurrence edges as a
> retrieval ranking signal) was evaluated and **rejected** — co-occurrence is redundant with dense
> embeddings, so it added no value. `MENTIONS` is retained for **display/graph**, not retrieval. The
> KG's retrieval value comes from **meaning-bearing relational edges** in the cross-layer graph:
> `Person→Insight` (`SPOKEN_BY`), `Insight→MENTIONS→Entity`, `Podcast→HAS_EPISODE→Episode` (see the
> [GIL ontology](../gi/ontology.md)). The decision record is [RFC-091](../../rfc/RFC-091-kg-proximity-signal.md).

## Provenance

- **`schema_version`:** v1 files carry `1.0`, `1.1` (optional Topic/Entity `description`) or `1.2` (the canonical identity layer, [ADR-086](../../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md): `kind`, `person:` / `org:` ids). The reader rejects all three today; the pipeline writes `2.1`, and the reader accepts `2.0`, `2.1` and `3.0`.
- **`extraction.model_version`:** v1 files carry `stub` \| `summary_bullets` \| `provider:<summarization_model_id>` \| `provider:summary_bullets:<summarization_model_id>`. Today's values are `metadata_only`, `no_extractor`, `provider:<model>` and `provider:extraction_failed`.
- **`extraction.extracted_at`:** ISO-8601 timestamp (UTC `Z` in shipped output).
- **`extraction.transcript_ref`:** Relative transcript path or label for the text used in extraction.

## Versioning

- This page is frozen at v1. Changes to the KG shape bump **`schema_version`** and **`kg.schema.json`** (or `kg.v3.schema.json`) and are written up in [`corpus/ontology.md`](../corpus/ontology.md) or [`corpus/ontology-v3.md`](../corpus/ontology-v3.md).

## Related

- [GIL ontology](../gi/ontology.md) — grounded insights, quotes, SUPPORTED_BY (separate feature).
