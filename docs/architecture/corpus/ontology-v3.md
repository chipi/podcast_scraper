# Unified Corpus Ontology v3

**Status:** Accepted; the code implements both halves.
[ADR-178](../../adr/ADR-178-ontology-v3-in-two-halves.md) splits v3 in two:

- **R3a, the schema half:** the v3 schemas and the read adapter; new content types write v3 from
  the start.
- **R3b, the podcast corpus half:** the corpus migration `m0051_kg_3_0`, which rewrites every
  served podcast KG file to 3.0.

v3 extends [ontology v2](ontology.md), whose 2.x names readers still accept through one adapter
(`kg/read_view.py`). The name follows decision T-7 of the terminology refactor
([ADR-178](../../adr/ADR-178-ontology-v3-in-two-halves.md)): ontology v3, with the artifact
schemas at **KG 3.0** (here) and **GI 4.0** (the private extension's, which follows the evidence
contract below).

**What v3 is for:** items that are not podcast episodes (news first,
[RFC-134](../../rfc/RFC-134-news-as-the-second-content-type.md)), and a corpus database designed
once against one shape (the corpus database cut-over).

**Entities across source types:** a `Person`, `Organization`, `Topic` or `Object` is one entity
whatever source types name it; see [RFC-139](../../rfc/RFC-139-every-entity-every-source.md) and
[ADR-185](../../adr/ADR-185-an-entity-is-source-agnostic.md).

## What changes from v2

| Area | v2 (KG 2.x, GI 3.x) | v3 (KG 3.0, GI 4.0) |
| --- | --- | --- |
| Anchor nodes | `Podcast`, `Episode` | `Source`, `ContentItem` (the podcast module still says show and episode) |
| Root id field | `episode_id` | `item_id`, plus `content_type` |
| Source → item edge | `HAS_EPISODE` | `HAS_ITEM` |
| Person → item | `SPOKE_IN` (GI) | `PARTICIPATES_IN` with a `role` |
| Person → source | `HOSTS`, `GUESTS_ON` | `CONTRIBUTES_TO` with a `role` |
| Source → publisher | a `publisher` string on `Podcast` | `PUBLISHED_BY` → `Organization`, from the publisher registry |
| Roles | closed enum (`host`, `guest`, `mentioned`) | an open string (known values below) |
| Organisation identifiers | none | `identifiers`: a list of `{scheme, value}` |
| Item times | `publish_date` | `published_at`, `filed_at`, `period_start`, `period_end`, `observed_at`, `ingested_at`, each optional |
| Text the extraction read | `extraction.transcript_ref` | `extraction.document_ref`, plus `variant` |
| Evidence | char range, time range required, `transcript_ref`, `episode_id` | the evidence contract below: char range always, time only when timed |
| Attribution | `SPOKEN_BY` | `ATTRIBUTED_TO`, with `SPOKEN_BY` as its audio form (T-5) |

Unchanged:

- `Person`, `Organization`, `Object` and `Topic`;
- `MENTIONS`, with `RELATED_TO` reserved;
- `ABOUT`, `MENTIONS_PERSON`, `MENTIONS_ORG`, `MENTIONS_OBJECT`;
- `HAS_INSIGHT`, `SUPPORTED_BY`;
- the grounding contract and the two-tier edge contract.

Id values never change (T-8): podcasts keep `podcast:` and `episode:`; new types use `source:` and
`item:`.

## Nodes (KG 3.0)

| Node | Id | Properties |
| --- | --- | --- |
| `Source` | `podcast:{slug}` (podcast), `source:{slug}` (others) | `title` (required); `source_kind` (`podcast`, `news`, …); `transport`; `url` |
| `ContentItem` | `episode:{id}` (podcast), `item:{content_type}:{id}` (others) | `title` (required); `content_type` (required); the item times; `url`; `duration_ms` and `audio_url` for timed items |
| `Person` | `person:{slug}` | as v2; `role` is an open string; plus `respelled_from` when migration 0041 respelled the name for display (the episode's own spelling, the identity ledger's evidence) |
| `Organization` | `org:{slug}` | as v2, plus `identifiers` (`[{scheme, value}]`: `domain`, `cik`, `ticker`, `lei`, `wikidata`); `role` open |
| `Object`, `Topic` | as v2 | as v2 |

`Place` is declared as a kind name (T-4's companion, TERMINOLOGY §4) and not emitted in v3.

## Edges (KG 3.0)

| Edge | From → To | `edge_class` | Properties |
| --- | --- | --- | --- |
| `HAS_ITEM` | `Source → ContentItem` | structural | — |
| `PARTICIPATES_IN` | `Person → ContentItem` | attribution | `role` (`host`, `guest`, `speaker`, `author`, …) |
| `CONTRIBUTES_TO` | `Person → Source` | structural | `role` (`host`, `guest`, `author`, …) |
| `PUBLISHED_BY` | `Source → Organization` | structural | — |
| `MENTIONS` | `Topic`/`Person`/`Organization`/`Object` → `ContentItem` | discovery | as v2 |
| `RELATED_TO` | `Topic ↔ Topic` | discovery | reserved |

**A byline** is a `Person` with `PARTICIPATES_IN` to its item, `role: author`. `CONTRIBUTES_TO` its
source with `role: author` is written only once the identity joining (ADR-180) has joined the
byline within that publisher.

GI 4.0's edges (`HAS_INSIGHT`, `SUPPORTED_BY`, `ABOUT`, `MENTIONS_PERSON`, `MENTIONS_ORG`,
`MENTIONS_OBJECT`, `ATTRIBUTED_TO` with `SPOKEN_BY` as its audio form) keep v2's classes and point
at `ContentItem` where v2 pointed at `Episode`. Prod's GI 3.x files already carry `Object` nodes and
`MENTIONS_OBJECT` edges; public's 3.1 `gi.schema.json` does not list them and is not changed, since
the GI schema moves with the private extension (ADR-178).

## Roles

`role` is a non-empty string. The known values:

- **people:** `host`, `guest`, `speaker`, `author`, `mentioned`;
- **organisations:** `mentioned`, `publisher`.

A later type adds its own values (an earnings call's `executive` and `analyst`) with no schema
change. Readers treat an unknown role as a participant without special meaning.

## The evidence contract (shared by KG 3.0 and GI 4.0)

Every evidence span (GI 4.0's quotes; any later evidence) carries:

| Field | Required | Meaning |
| --- | --- | --- |
| `item_id` | yes | the content item |
| `document_ref` | yes | the item's body document (the transcript, an article body; later a filing's main document or an exhibit) |
| `variant` | yes | `raw`, `cleaned`, `adfree`, or a translation's language tag |
| `char_start`, `char_end` | yes | the span in that document variant |
| `start_ms`, `end_ms` | only for timed documents | both or neither; when present `end_ms > start_ms` (a start of 0 is real); an untimed document carries neither |
| `page`, `section` | no | for paged or sectioned documents |
| `text_origin` | yes | `spoken`, `translated` or `authored` (T-11) |

**Segments:**

- Every document is stored with segments, so evidence also maps to a segment range (DECISIONS
  rule 3).
- Timed documents have timed segments.
- Untimed ones (articles) have paragraph segments with no times.
- The corpus database stores the segment range and computes character offsets. File-mode
  artifacts carry the character range.
- **File mode writes no segments file for an untimed document.** A paragraph is the text between
  blank lines in the body. The corpus database's importer derives the segments by that rule, so a
  character range maps to a segment range deterministically.

## Ids, times and documents for a new type

- **The type mints the item id, not the transport.**
  - A transport returns its native id, or the canonical URL.
  - The content type mints `item:{content_type}:{id}`. For an item identified by URL, `{id}` is
    the first 20 hex characters of the SHA-256 of the normalised canonical URL; the URL itself is
    kept in `url`.
- **The type mints the source id too:** `source:{id}`, where `{id}` is the first 20 hex characters of
  the SHA-256 of the source's normalised URL. It is stable across renames; the source's title is
  for display. Podcasts keep `podcast:{slug}`.
- **`source_kind` is a declared vocabulary,** separate from `content_type` (T-1 keeps the item
  noun apart from the source's kind). It was a fixed list in core; since 2027-01-01 it is open to
  modules (the operator: "when core had that list, there was no concept of modularity"). The
  platform declares the kinds of its own types, `podcast` and `news`; a module that brings a
  content type declares the kind of its sources, with a label and a definition, in its part of the
  ontology (`source_kinds`): the security module brings `analysis`. `test` is the test-only
  type's. A type whose kind nobody declares is refused when the types are registered. The kinds
  are read from the ontology in the database, and from an installed module's own file until its
  part is there.
- **Item times** come from the transport in the item's metadata under the names above
  (`published_at`, `filed_at`, `period_start`, `period_end`, `observed_at`). `ingested_at` is set by
  the run.
- **The body document:**
  - The body of a text item sits where a transcript sits (`transcripts/`, one file per item), so
    the existing resolver reads it.
  - Its `document_ref` is that path, with `variant: raw`.
  - Its evidence has `text_origin: authored`.

## Rights, per item (advisor C3)

Rights are fields every type shares, so they sit at the top level of the item's metadata
(ADR-181), never in the KG. The type's transport or extractor writes them; a reader never infers
them.

| Field | Values | Meaning |
| --- | --- | --- |
| `licence` | the source's stated licence as given, or `null` | Recorded for review; no surface acts on it. |
| `paywalled` | `true`, `false`, or `null` (not known) | The fetched page was a paywall or teaser. A teaser body is never chunked or enriched as if it were the whole item. |
| `serveable` | `metadata`, `summary`, `none` | What a surface may show. `metadata`: title, link out, publisher, times. `summary`: that plus the summary the platform wrote. `none`: nothing; the item is kept for analysis only. No value shows the item's body (ADR-179). |
| `mineable` | `true` or `false` | `false`: the body is not stored and the item is not enriched; only its metadata is kept. |

- **Absent fields read as today's podcast behaviour:** a podcast episode carries none of them, and
  its surfaces stay as they are. A non-podcast item without `serveable` is shown as `metadata`, the
  narrowest value that still shows the item; without `mineable` it is `true`.
- **Who honours them:** the type's writers (`mineable`), and every surface or response that shows
  another type's item (`serveable`). News 1.0 builds both; the core release only fixes the contract.

## Decided

- **Node type names:** `ContentItem`, after TERMINOLOGY's "Content item". The KG 3.0 schema and
  the KG 3.0 writer both use it.
- **GI 4.0's own fields** beyond the evidence contract: defined by the private extension.
- **The podcast `Source` id:** GI's converges on KG's (`kg/pipeline.py`
  `_podcast_node_id`) when the podcast corpus moves to v3 (R3b). The migration's receipts carry the
  old-to-new id map. This closes the convergence v2 parked ("Known limitations": KG derives
  `podcast:` from the feed id, GI from the title).

## Reading v2 artifacts as v3

Readers accept KG 2.x and GI 3.x through one adapter (`kg/read_view.py`), so no surface has two
code paths and 2.x files still read:

| v2 | Read as |
| --- | --- |
| root `episode_id` | `item_id`, with `content_type: podcast_episode` |
| `Podcast`, `Episode` | `Source` (`source_kind: podcast`), `ContentItem` |
| no `Podcast` node | the item's `source_id` from the episode's `podcast_id`, formed as KG's writer forms a `Podcast` node id (`kg/pipeline.py` `_podcast_node_id`: `podcast:{slug}`) |
| `publish_date` | `published_at` |
| `HAS_EPISODE`, `HOSTS`, `GUESTS_ON` | `HAS_ITEM`, `CONTRIBUTES_TO` with that role |
| GI `SPOKE_IN` | `PARTICIPATES_IN` with `role: speaker` |
| `extraction.transcript_ref` | `document_ref` (the transcript), `variant` from the file name |
| a quote's times and `transcript_ref` | the evidence contract, `text_origin: spoken` |
| the `publisher` string | kept; `PUBLISHED_BY` only once the registry maps it |

R3b's migration rewrites the podcast corpus to v3; a corpus it has not run on still holds KG 2.x
and GI 3.x files, which the adapter reads.

**The KG half of the adapter:** `kg/as_v3.py` `kg_as_v3(kg, language=…)`.

- **A view, lossless:** node ids never change (T-8), and every property v3 does not define is
  kept (`respelled_from`, a legacy `Entity`). The fixture corpora's `topic_source` marker
  is gone: `scripts/tools/rewrite_fixture_kg_v3.py` moved the split it recorded to
  `ground_truth/extracted_topics.json`.
- **What it passes:** v3's shape checks (node and edge types, edge ends `from` and `to`, the item
  id, the document reference). It does not pass strict validation: making the files strictly v3
  is R3b's migration (`m0051_kg_3_0`), which decides what each extra property becomes.
- **Never written back:** a view carries `adapted_from`, the version it was read from.
- **The transcript variant needs the episode's language** as well as the file name. For a
  non-English episode `<base>.txt` is the English render (`en`) and `<base>.<lang>.txt` the
  original (`raw`; translation D-44).
- **Tested:** every KG fixture in the repo reads through it. The 2.0/2.1 ones come out with v3's
  node and edge types only.
- **The GI half (GI 3.x as 4.0) is in the private extension.** It is the same kind of view, and
  each quote carries the evidence contract above.
- **Checked on a copy of a full production corpus:** both halves read every KG 2.1 and GI 3.1
  artifact and every quote in it without a failure.
- **GI 4.0's own fields** beyond the evidence contract are the private extension's design.

## Validation

- The 3.0 shape is its own file, `kg.v3.schema.json`, beside the 2.x `kg.schema.json`; the
  validator picks one by `schema_version` (`kg/schema.py`). The 2.x shapes stay valid while the
  read adapter does.
- R3a rewrote nothing, so its PR carried the guard's "migration not required" reason; the rewrite
  is R3b's corpus migration.
- Tests:
  - minimal valid and invalid v3 artifacts for a podcast item and a test-type item;
  - a mixed fixture corpus (KG 2.x beside 3.0) read by every route that reads the graph;
  - untimed evidence with a time range is invalid.

## Open

Nothing: the podcast id convergence and GI 4.0's own fields are decided (see
[Decided](#decided)).
