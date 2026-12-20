# Grounded Insight Layer Ontology (v1)

> **Superseded for v3.0+ by [`docs/architecture/corpus/ontology.md`](../corpus/ontology.md).**
> The unified corpus ontology is the source of truth for GI schema v3.0+
> ([RFC-097](../../rfc/RFC-097-unified-kg-gi-ontology-v2.md)):
> `Organization` is a first-class node; `ABOUT` / `MENTIONS_PERSON` /
> `MENTIONS_ORG` edges materialize per-artifact; `insight_type` and
> `position_hint` (additive fields from the canonical identity layer design,
> [ADR-086](../../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md)) ship; `edge_class`
> metadata declares evidentiary / descriptive / discovery / structural /
> attribution per edge. GI 4.0, the content-type-neutral shape, is described in
> [`corpus/ontology-v3.md`](../corpus/ontology-v3.md). **The grounding contract (`SUPPORTED_BY`,
> `Insight.grounded`) is preserved bit-for-bit.** This doc describes the v1 shape and is retained
> for readers who meet an older artifact; the node tables below mark where the schema has since
> added fields.

## Status

Historical (v1 shape). The artifact versions the grounded-insight stage accepts today are `3.0` and
`3.1`, and a `4.0` root (`item_id` and `content_type` in place of `episode_id`); `1.0` and `2.0` are
rejected and are migrated with `cli upgrade run`
([ADR-101](../../adr/ADR-101-drop-legacy-kg-gi-shape.md)). The GI extraction stage is provided by an
installed extension (see [Pipeline and workflow](../../guides/PIPELINE_AND_WORKFLOW.md)); this repository holds
the schema, [`gi.schema.json`](gi.schema.json), and the contract on this page.

**What an artifact carries.** **Episode**, **Insight** and **Quote** nodes and **SUPPORTED_BY** edges are the core. **Topic** nodes and **ABOUT** edges appear when artifacts are enriched, and feed **`gi explore`**. **Quote.speaker_id** is set when transcription **segments** (for example `.segments.json`) include **`speaker`** or **`speaker_id`** aligned with the transcript; otherwise **`null`**. When diarization is present, the artifact has a **Person** node (canonical id **`person:{slug}`**) and a **SPOKEN_BY** edge (**Quote → Person**) so **`gi explore`** can show graph-backed names. Legacy artifacts may still use **Speaker** / **`speaker:`** until migrated.

## Purpose

Define the canonical ontology contract for the **Grounded Insight Layer (GIL)**:

- Node & edge types
- Required properties
- Identity (ID) rules
- **Grounding contract** (every quote is verbatim; every insight says whether it is grounded)
- Provenance & evidence requirements

This document is the source of truth for contributors. All `gi.json` outputs MUST conform
to this ontology and the companion schema (`docs/architecture/gi/gi.schema.json`).

---

## Design Principles

- **Insight-centric**: Focus on takeaways (Insights) and evidence (Quotes), not just claims
- **Evidence first-class**: Quotes are nodes, not metadata—enables trust and navigation
- **Explicit grounding**: Every Insight must declare `grounded=true/false`
- **Stable IDs**: Global concepts must have stable identifiers across episodes
- **Entities deferred**: Entity extraction deferred to v1.1 to focus on core value

---

## The Grounding Contract (Critical)

The grounding contract is what makes GIL trustworthy:

### Hard Rules (Invariants)

1. **Every Quote MUST be verbatim**
   - `Quote.text` must exactly match `transcript[char_start:char_end]`
   - `transcript` is the text the offsets were taken in: the served ad-free transcript when the
     episode has one (the ad cut removes sponsor reads before analysis), otherwise the raw
     transcript. A translated episode's offsets are in its English text.
   - No paraphrasing, no summarization, no rewording
   - Timestamps must correspond to the quoted span

2. **Every Insight MUST have explicit grounding status**
   - `grounded=true`: Insight has ≥1 `SUPPORTED_BY` edge to a Quote
   - `grounded=false`: Insight is extracted but lacks supporting quote (rare, but honest)

3. **SUPPORTED_BY edges are evidence links**
   - An Insight can have multiple supporting Quotes
   - Each Quote provides evidence for the Insight's validity

### Why This Matters

- **Trust**: Users know exactly which Insights have evidence
- **Quality Metrics**: System can measure `% insights grounded` and `quote validity rate`
- **RAG Applications**: Downstream systems can filter for grounded-only Insights
- **Debugging**: Ungrounded Insights are visible, not hidden

---

## Top-Level Concepts

### Node Types (v1)

| Node Type    | Description                                                 |
| ------------ | ----------------------------------------------------------- |
| Podcast      | A podcast feed                                              |
| Episode      | A single podcast episode                                    |
| Person       | Diarized speaker identity (optional if no diarization)      |
| Topic        | An abstract subject discussed (lightweight)                 |
| **Insight**  | A key takeaway / conclusion extracted from content          |
| **Quote**    | Verbatim transcript span used as evidence                   |

### Node Types (v1.1 - Deferred)

| Node Type | Description                                        |
| --------- | -------------------------------------------------- |
| Entity    | Person, company, product, place (deferred to v1.1) |

### Edge Types (v1)

| Edge             | From -> To         | Description                          |
| ---------------- | ------------------ | ------------------------------------ |
| HAS_EPISODE      | Podcast -> Episode | Podcast contains episode             |
| SPOKE_IN         | Person -> Episode  | Person participated in episode       |
| **HAS_INSIGHT**  | Episode -> Insight | Episode contains insight             |
| **SUPPORTED_BY** | Insight -> Quote   | Quote provides evidence for insight  |
| **SPOKEN_BY**    | Quote -> Person    | Quote attributed to that person      |
| ABOUT            | Insight -> Topic   | Insight is about topic               |
| MENTIONS         | Insight -> Entity  | Insight concerns a person/org        |
| RELATED_TO       | Topic <-> Topic    | Semantic relationship (optional)     |

---

## Common Properties

### Required on all nodes

- `id` (string) - Unique identifier
- `type` (enum) - Node type
- `properties` (object) - Type-specific properties

### Required on all edges

- `type` (enum) - Edge type
- `from` (node id) - Source node
- `to` (node id) - Target node

### Provenance (required for ML-derived content)

Any node produced by ML extraction SHOULD include:

- `confidence` (0.0–1.0) - Extraction certainty (not factual truth)

The root `gi.json` file MUST include:

- `model_version` - Model identifier used for extraction
- `prompt_version` - Prompt version used (enables A/B testing)

---

## Identity Rules (IDs)

### Shipped pipeline (GI + KG alignment)

- **Episode** node: `episode:{episode_id}` — same `episode_id` string as the artifact root field and as KG (RSS GUID family).
- **Insight** node: `insight:{16-hex}` — SHA-256 over `(episode_id, index, insight_text prefix)` (`gil_insight_node_id` in `graph_id_utils.py`); `properties.episode_id` anchors the episode.
- **Quote** node: `quote:{16-hex}` — SHA-256 over `(episode_id, quote_index, text prefix, char_start, char_end)` (`gil_quote_node_id`); `properties.episode_id` anchors the episode.
- **Person** node — **three id shapes**, because not every name identifies somebody globally:
  - `person:{slug(name)}` — a resolvable name (has a surname). Global: merged across episodes in combined graphs.
  - `person:speaker-{episode}-{n}` — an unresolved diarization voice (`SPEAKER_03`). **Episode-scoped** so the same anonymous label in two episodes — which may be two different people — never collapses into one phantom person.
  - `person:unresolved-{name}-{episode}` — a bare first name with no full-name candidate anywhere in that episode. **Episode-scoped** for the same reason: "Jordan" on three shows is three people, and a global `person:jordan` silently pools them into one followable node. Minted by `identity/bare_name_scope.py` during metadata generation; `cli upgrade run` backfills existing corpora.

  The two episode-scoped shapes both match `is_unresolved_speaker_placeholder` (`graph_id_utils.py`), which the database projections, the corpus enrichers, the search layer and the server's feed signals consult — so they never surface as entity cards, follow targets, or derived interests. **Legacy (pre-migration):** **`Speaker`** / **`speaker:{slug}`** — same role; `cli upgrade run` rewrites them.

**Topic** / **ABOUT** (when enriched): `topic:{slug(label)}` — global, same family as KG topics.

---

## Node Definitions

### Podcast

**Definition:** A podcast feed.

Required properties:

- `title` (string)
- `rss_url` (string)

Optional:

- `publisher` (string)

---

### Episode

**Definition:** A single podcast episode.

Required properties:

- `podcast_id` (string)
- `title` (string)
- `publish_date` (ISO date-time string)

Optional:

- `audio_url` (string)
- `duration_ms` (integer)

---

### Person

**Definition:** Canonical identity for someone who speaks in the corpus when diarization is
available (canonical id **`person:{slug}`**, from the canonical identity layer, [ADR-086](../../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md)).

**Legacy:** Pre-migration artifacts may use **`type`: `"Speaker"`** and **`speaker:{slug}`**
node ids with the same meaning until rewritten.

Required properties:

- `name` (string)

Optional:

- `aliases` (string[])

---

### Topic

**Definition:** An abstract subject discussed. Lightweight and mergeable.

Required properties:

- `label` (string)

Optional:

- `aliases` (string[])

---

### Insight (NEW)

**Definition:** A key takeaway or conclusion extracted from episode content.

Unlike traditional "claims," Insights:

- Focus on **what users want to know** (takeaways)
- Have explicit **grounding status** (`grounded=true/false`)
- Link to supporting **Quote** nodes for evidence

Required properties:

- `text` (string) - The insight statement (can be rephrased for clarity)
- `episode_id` (string) - Episode where insight was extracted
- `grounded` (boolean) - Whether insight has ≥1 supporting quote
- `insight_type` (enum: `claim`, `recommendation`, `observation`, `question`, `unknown`) - required since schema 3.0
- `position_hint` (number, 0.0-1.0) - mean quote start time divided by episode duration; required since schema 3.0

Optional:

- `confidence` (number, 0.0-1.0) - Extraction confidence (a sibling of `properties` on the node)
- `speaker`, `speaker_voice_type`, `surfaceable` - who said it, the kind of voice, and whether a named person is behind it
- `tier`, `routing_tag`, `rank`, `salience` - schema 3.1 ranking fields (see [`gi.schema.json`](gi.schema.json) for their ranges)

---

### Quote (NEW)

**Definition:** A verbatim transcript span that serves as evidence.

Making Quote a first-class node enables:

- Evidence-backed retrieval (Insight → Quote → timestamp)
- Trust verification (users can check Quote against transcript)
- Quality metrics (quote validity rate)
- Speaker attribution when available

Required properties:

- `text` (string) - **Verbatim** text from transcript (no paraphrasing!)
- `episode_id` (string) - Episode containing the quote
- `char_start` (integer) - Character start in transcript text
- `char_end` (integer) - Character end in transcript text
- `timestamp_start_ms` (integer) - Timestamp start (milliseconds)
- `timestamp_end_ms` (integer) - Timestamp end (milliseconds)
- `transcript_ref` (string) - Reference to transcript artifact

Optional:

- `speaker_id` (string, nullable) - **`person:{slug}`** when diarization aligns (legacy
  **`speaker:{slug}`** until migration; see [Development Guide — GI quote `speaker_id`](../../guides/DEVELOPMENT_GUIDE.md#gi-quote-speaker-id))
- `translation` (object) - Set when the quote's text is a translation (RFC-124): `translated`,
  `source_language`, `model`, `unit_ids`, `en_sha256`, `prompt_sha256`, as
  `translation.provenance.build_provenance_block` writes them

---

### Entity (v1.1 - Deferred)

**Definition:** A real-world named entity. Deferred to v1.1.

Required properties:

- `name` (string)
- `entity_type` (enum: person, company, product, place, org, event, other)

Optional:

- `external_ids` (object, e.g. `{ "wikidata": "Q..." }`)

---

## Edge Definitions

### HAS_EPISODE (Podcast → Episode)

**Required properties:** none

### SPOKE_IN (Person → Episode)

**Required properties:** none

### HAS_INSIGHT (Episode → Insight) (NEW)

**Required properties:** none

### SUPPORTED_BY (Insight → Quote) (NEW)

**Definition:** Links an Insight to a Quote that provides evidence for it.

**Required properties:** none (Quote already carries evidence/provenance)

**Semantics:** If an Insight has ≥1 `SUPPORTED_BY` edge, it is `grounded=true`.

### SPOKEN_BY (Quote → Person) (NEW)

**Definition:** Links a Quote to the **Person** who said it (canonical id **`person:{slug}`**).

**Required properties:** none

**Note:** Only present if speaker diarization is available.

### ABOUT (Insight → Topic)

**Definition:** Links an Insight to a Topic it discusses.

Optional properties:

- `confidence` (number, 0.0-1.0)

### RELATED_TO (Topic ↔ Topic)

**Definition:** Semantic relationship between topics.

Optional properties:

- `confidence` (number, 0.0-1.0)

---

## Required Output Artifact: gi.json

Each episode output folder contains a `gi.json` capturing nodes/edges for the episode.

### Root-level fields

- `schema_version` (string, required) - Schema version (`"3.0"` or `"3.1"` for `gi.schema.json`; see [Schema versions](#schema-versions))
- `model_version` (string, required) - Model used for extraction
- `prompt_version` (string, required) - Prompt version used
- `episode_id` (string, required) - Episode identifier (a `4.0` root has `item_id` and `content_type` instead)
- `nodes` (array, required) - All nodes
- `edges` (array, required) - All edges

### Guidance

- Episode-local Insight and Quote nodes live here
- Global nodes (Topic, Person) may be referenced or introduced
- The logical full GIL is the union of all episode `gi.json` files
- Every Insight must have `grounded` field set explicitly

---

## Minimal Example

The example is synthetic: the show, the person, the quotes and the ids are invented.

```json
{
  "schema_version": "3.1",
  "model_version": "example-model-2026-01",
  "prompt_version": "v2.1",
  "episode_id": "episode:abc123",
  "nodes": [
    {
      "id": "podcast:example-show",
      "type": "Podcast",
      "properties": {
        "title": "Example Show",
        "rss_url": "https://example.com/feed.xml"
      }
    },
    {
      "id": "episode:abc123",
      "type": "Episode",
      "properties": {
        "podcast_id": "podcast:example-show",
        "title": "Rules for Autonomous Vehicles",
        "publish_date": "2026-02-03T00:00:00Z"
      }
    },
    {
      "id": "person:jordan-example",
      "type": "Person",
      "properties": {
        "name": "Jordan Example"
      }
    },
    {
      "id": "topic:vehicle-regulation",
      "type": "Topic",
      "properties": {
        "label": "Vehicle Regulation"
      }
    },
    {
      "id": "insight:3f9a1c2b7d4e8a60",
      "type": "Insight",
      "properties": {
        "text": "Vehicle rules will lag behind the pace of the technology",
        "episode_id": "episode:abc123",
        "grounded": true,
        "insight_type": "claim",
        "position_hint": 0.42
      },
      "confidence": 0.85
    },
    {
      "id": "quote:b81c05e2a9d47f13",
      "type": "Quote",
      "properties": {
        "text": "The rules will trail the technology by several years, and that is my prediction.",
        "episode_id": "episode:abc123",
        "speaker_id": "person:jordan-example",
        "char_start": 10234,
        "char_end": 10314,
        "timestamp_start_ms": 120000,
        "timestamp_end_ms": 135000,
        "transcript_ref": "transcript.json"
      }
    },
    {
      "id": "quote:5d2e9a7c0b3f6184",
      "type": "Quote",
      "properties": {
        "text": "We will see laws that are already out of date when they pass.",
        "episode_id": "episode:abc123",
        "speaker_id": "person:jordan-example",
        "char_start": 10890,
        "char_end": 10951,
        "timestamp_start_ms": 142000,
        "timestamp_end_ms": 148000,
        "transcript_ref": "transcript.json"
      }
    }
  ],
  "edges": [
    {
      "type": "HAS_EPISODE",
      "from": "podcast:example-show",
      "to": "episode:abc123"
    },
    {
      "type": "SPOKE_IN",
      "from": "person:jordan-example",
      "to": "episode:abc123"
    },
    {
      "type": "HAS_INSIGHT",
      "from": "episode:abc123",
      "to": "insight:3f9a1c2b7d4e8a60"
    },
    {
      "type": "SUPPORTED_BY",
      "from": "insight:3f9a1c2b7d4e8a60",
      "to": "quote:b81c05e2a9d47f13"
    },
    {
      "type": "SUPPORTED_BY",
      "from": "insight:3f9a1c2b7d4e8a60",
      "to": "quote:5d2e9a7c0b3f6184"
    },
    {
      "type": "SPOKEN_BY",
      "from": "quote:b81c05e2a9d47f13",
      "to": "person:jordan-example"
    },
    {
      "type": "SPOKEN_BY",
      "from": "quote:5d2e9a7c0b3f6184",
      "to": "person:jordan-example"
    },
    {
      "type": "ABOUT",
      "from": "insight:3f9a1c2b7d4e8a60",
      "to": "topic:vehicle-regulation",
      "properties": {
        "confidence": 0.79
      }
    }
  ]
}
```

**Shape note:** Current corpora use **Person** / **`person:`** ids and **SPOKEN_BY** targets as above. Legacy **`Speaker`** / **`speaker:`** nodes and ids may still appear until migration (`cli upgrade run`).

---

## Grounding Example

The above example shows a **grounded** Insight:

```text
Insight: "Vehicle rules will lag behind the pace of the technology"
  grounded: true
  confidence: 0.85

  SUPPORTED_BY → Quote 1: "The rules will trail the technology by several years..."
  SUPPORTED_BY → Quote 2: "We will see laws that are already out of date..."
```

An **ungrounded** Insight would look like:

```json
{
  "id": "insight:a47e60d19c3b5f82",
  "type": "Insight",
  "properties": {
    "text": "One national standard may replace the regional ones",
    "episode_id": "episode:abc123",
    "grounded": false,
    "insight_type": "claim",
    "position_hint": 0.8
  },
  "confidence": 0.45
}
```

Note: No `SUPPORTED_BY` edges exist for this Insight, and `grounded=false` is explicit.

---

## Schema versions {#schema-versions}

The grounded-insight validator (part of the installed extension) accepts these root versions:

| `schema_version` | Accepted | Notes |
| ---------------- | -------- | ----- |
| `1.0`, `2.0` | no | "Legacy 1.0/2.0 shape is no longer accepted"; move an older corpus with `cli upgrade run` ([ADR-101](../../adr/ADR-101-drop-legacy-kg-gi-shape.md)) |
| `3.0` | yes | The unified ontology (RFC-097): `Organization`, `MENTIONS_PERSON`, `MENTIONS_ORG`, `edge_class` |
| `3.1` | yes | Adds the optional Insight ranking fields `tier`, `routing_tag`, `rank`, `salience`; a `3.0` file stays valid |
| `4.0` | yes, root check only | The root has `item_id` and `content_type` instead of `episode_id`; see [ontology v3](../corpus/ontology-v3.md) |

Strict validation against [`gi.schema.json`](gi.schema.json) runs for `3.x` artifacts; a `4.0`
artifact gets the root check only.

What changed from the v1 shape on this page:

- **Person nodes:** **`Person`** replaces **`Speaker`**; ids use **`person:{slug}`** (see `graph_id_utils.person_node_id`). **`Quote.speaker_id`** values use the same **`person:`** prefix when diarization is present.
- **Edges:** **`SPOKEN_BY`** remains **Quote → Person**.
- **Insight:** **`insight_type`** (`claim` \| `recommendation` \| `observation` \| `question` \| `unknown`) and **`position_hint`** (0–1, mean quote start ms / episode duration when duration is known). **`Episode.properties.duration_ms`** may be set when RSS/audio duration is available.

## Version History

| Version | Introduced by | Changes |
| ------- | ------------- | ------- |
| 1.0 | the original GIL ontology (2026-02-06) | Insight + Quote model, grounding contract |
| 2.0 | the canonical identity layer (2026-04-13) | Person / `person:`, `insight_type`, `position_hint` |
| 3.0 | RFC-097 (2026-06-20) | Organization node, `MENTIONS_PERSON` / `MENTIONS_ORG`, `edge_class` |
| 3.1 | the insight value gate | Optional `tier`, `routing_tag`, `rank`, `salience` on Insight |
| 4.0 | ontology v3 ([ADR-178](../../adr/ADR-178-ontology-v3-in-two-halves.md)) | Item-neutral root (`item_id`, `content_type`) |
