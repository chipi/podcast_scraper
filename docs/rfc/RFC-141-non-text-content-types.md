# RFC-141: Non-text content types

- **Status**: Draft
- **Date**: 2026-12-23
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the maintainers (decide the open questions and the amendments in "Changes to
  accepted decisions"); database (corpus schema, migrations, grants); ingestion (transports, the
  dispatch point, stage profiles); the ocean-data extension
- **Related ADRs**:
  - [ADR-177](../adr/ADR-177-content-types-and-transports-are-seams.md): content types and
    transports are seams (decisions 2, 4, 7 and 8 are amended below)
  - [ADR-178](../adr/ADR-178-ontology-v3-in-two-halves.md): ontology v3 (evidence is a character
    span; amended in "Changes to accepted decisions")
  - [ADR-181](../adr/ADR-181-a-content-types-own-fields.md): a type's own fields live with the type
    (kept; this RFC builds on it)
  - [ADR-185](../adr/ADR-185-an-entity-is-source-agnostic.md): an entity is source-agnostic (kept;
    places and events are entities)
  - [ADR-172](../adr/ADR-172-module-migration-histories-and-readiness.md),
    [ADR-184](../adr/ADR-184-the-corpus-schema-and-its-histories.md): module histories and the
    corpus schema (decision 2 of ADR-184 is a prerequisite, Rollout phase 0)
  - [ADR-168](../adr/ADR-168-installed-extensions.md): installed extensions
- **Related RFCs**:
  - [RFC-134](RFC-134-news-as-the-second-content-type.md): news as the second content type, the
    precedent for a second type
  - [RFC-139](RFC-139-every-entity-every-source.md): every entity, every source
  - [RFC-135](RFC-135-corpus-migrations-on-rows.md): corpus migrations on rows

## Abstract

This RFC lets the platform hold items whose content is data, files or places, with no text body. It adds
a data entry point beside the text-in one, evidence that points into a dataset, a table of stored
files, supersession by natural key, scheduled data jobs with run records, and places and events that
are both data items and graph entities. Today three accepted decisions assume text, so an extension
that works with measurements keeps its own tables and cannot use the platform's evidence, search or
graph. The design reuses the shared item table (ADR-181) and adds four corpus tables, one entry
point and one process shape. The first release (phase 1) builds R1 to R9; phases 2 and 3 build
R10 to R12. Every query-speed figure in this RFC is a target, not a measurement.

**Architecture alignment:** the dispatch point, the registries and the extension fields already exist
(`content_types.py`, `extensions.py`). This RFC adds to them. It changes no podcast or news path; the
byte-identical artifact gate of ADR-177 covers that.

**Terms used here:**

- **GI** and **KG**: the grounded-insight and knowledge-graph artifacts of an item
  ([glossary](../guides/GLOSSARY.md)).
- **DOI**: a digital object identifier, a persistent link to a published dataset.
- **SHA-256**: a hash of a file's bytes, used as its checksum.
- **Plane**: a database schema for one serve role (`player` or `operator`); a **kernel history** is
  the migration history that runs once per plane.
- **Identity build**: the one build that joins spelling variants of a person, organisation or topic
  into one entity (ADR-186). **`join_scope`**: the scope within which that build joins variants
  (podcasts the show, news the publisher).
- **The player's digest**: the scheduled per-user weekly digest job that an installed extension
  runs through `Extension.job_kinds`.

## Problem statement

The platform treats a non-podcast item as text that arrives through a transport. Data does not fit
that in three places.

1. **A transport returns text or a URL to fetch, and one entry point runs on text.**
   - Written in ADR-177 decisions 2 and 4. `SourceItem` has `text` and `url` only
     (`src/podcast_scraper/content_types.py:182`), and `run_source` sends every non-podcast type to
     `run_text_source` (`content_types.py:458-482`).
   - A measurement has no text. A fake body would carry fake values into the graph and search, the
     reason ADR-177 rejected "news as a podcast with no audio".
2. **Evidence is a character range in a named document of the item, always.**
   - Written in ADR-178 decision 1. The `evidence` table needs `document_id`, a segment span and a
     text (`src/podcast_scraper/db/schema.py:1206`), and `documents.kind` allows `transcript` and
     `article` only (`schema.py:661`).
   - A value has no document and no span. It needs a provider, dataset, version, variable, time, area
     and file.
3. **A shared read returns podcast items unless it asks for another type.**
   - Written in ADR-177 decision 8. `PODCAST_ONLY` is at `content_types.py:48`; the search and catalog
     routes take a `content_types` parameter (`server/routes/search.py:186`,
     `server/schemas.py:5374`).
   - Data items are correctly absent from default reads. The gap is that places and events must still
     be found and be graph nodes.

Other limits of the same kind:

- **No place for files.** The `assets` table holds one file per owner and role and has no checksum,
  size or retention class (`schema.py:480`).
- **No scheduled job outside the privileged process.** The cron scheduler starts only with
  `--enable-jobs-api` (`server/app.py:1007-1022`), and a public deployment forces that flag off
  (`server/app.py:901-911`). A job runner receives `(name, corpus_root, app)` and nothing else
  (`extensions.py:71`; called at `server/scheduler.py:619`).
- **No place for an extension's table beside the item.** ADR-184 decision 2 lets a module declare
  corpus tables, but `DbModule` names planes only (`extensions.py:153-177`; `PLANES` in
  `db/settings.py:11`). This is not built.

**What already fits.** ADR-181 gives a type shared fields on the item row and its own fields in its own
table keyed by the item. `content_items` already carries `observed_at`, `period_start` and `period_end`
(`schema.py:545`), has no check on `content_type` (an extension registers types in code), and keeps
type fields in `type_attrs`. A profile that names a set of stages runs only those
(`StageProfile.runs`, `content_types.py:91`). An item's `item:` id scheme needs no change.

**Use cases.** The ocean-data extension is the first extension to use data types, the way news was the first second text type.
Its types are examples, not the design. No volume below is measured in this repository.

| Type | One item is | Volume |
| --- | --- | --- |
| Observation | one dataset, variable, place and day, for example a sea-surface-temperature anomaly for a 5-degree cell on one date | about 2,000 cells a day per variable (2,028, reported by the extension's prototype; not measured here); about 730,000 rows a year per variable (2,000 x 365). The extension's own estimate of 657,000 disagrees with 2,000 x 365 (open question 9) |
| Place | a 5-degree grid cell, a named sea area, a site such as a trench | thousands, slow-changing (assumed, not measured) |
| Event | a marine heatwave over a place and a period, detected or confirmed by an authority | tens to hundreds a year (assumed, not measured) |
| Artefact | a raw provider file or a rendered tile | thousands a day (assumed, not measured) |

## Goals

The first release builds R1 to R9. R10 to R12 are later phases. Each requirement has the test that
accepts it.

| # | Goal | Acceptance test | Phase |
| --- | --- | --- | --- |
| R1 | Items without body text: identity, times and publisher on the shared item, values in the type's own table | Register a test data type in fixtures, ingest one item with no body. It reads back by id with its type fields, and podcast output is byte-identical | 1 |
| R2 | A data entry point beside text-in, routed by the one dispatch point | A fixture transport returns a record and a file. The dispatcher runs the type's stages and does not call the text-in path | 1 |
| R3 | Stage profiles with no text stages | A profile `[ingest, validate, derive]` runs exactly those three on a data item. No enrichment or model stage runs | 1 |
| R4 | Evidence for data, beside the text span | All five reader tasks of §4 pass on a fixture item | 1 |
| R5 | Artefacts: raw files and rendered outputs tracked with path, media type, size, checksum and retention class | Ingest stores a file. Its artefact row's checksum matches the stored bytes. Deleting the item's derived outputs leaves the raw artefact | 1 |
| R6 | Supersession: a newer version of the same item replaces the current values and keeps the old evidence and artefact | The final file replaces the values and evidence id of the preliminary day. The preliminary evidence row and raw file remain | 1 |
| R7 | Scheduled data jobs with run records, in a process that is not the privileged jobs API | A scheduled fixture job runs in the app-only process shape or a documented worker process. Its run record is readable after a forced failure and a retry | 1 |
| R8 | Places and events are searchable and are graph nodes. Values are not indexed | Searching a place name returns the place. A text item that mentions it links to the place node. A value is reachable from the place, not from search | 1 |
| R9 | Area and time reads for three shapes (§9) | Each shape returns in under 200 ms on the dev database, as a target to measure | 1 |
| R10 | Geometry on places with a stable id scheme | A cell id and a named area resolve to geometry. Point-in-polygon finds the cell for a coordinate | 2 |
| R11 | Data types in shared reads by request | A read with a data type's filter lists its items. The default reads are unchanged | 2 |
| R12 | A licence per dataset, and evidence points to it | An open-data export refuses a dataset whose redistribution is no | 3 |

## Non-goals

- **The platform does not fetch URLs for data types.** A transport owns fetching, retries and
  checksums, and hands the platform a file it already stored (§2). `ContentType.fetch_body` stays
  empty for a data type.
- **No arbitrary geometry before R10.** An area is a place id or a longitude/latitude box (§4).
- **No change to podcast or news output,** metadata, ids or reads.
- **No text stage on a data item:** no translation, summary, GI or KG extraction, and no ad cleaning.
- **No indexing of values in search.** Values are reached through their place or event.
- **No new entity kind in the ontology** (§8).

## Constraints and assumptions

**Constraints:**

- Expand-only migrations: a release only adds tables and columns (ADR-172 decision 6).
- Extension tables are placed only in SQLAlchemy Core statements; raw `text()` SQL is not translated
  by the engine (`extensions.py` `DbModule` docstring; ADR-172 decision 4). Data reads use Core.
- Only the `pipeline_rw` role writes corpus tables, and no plane role does (ADR-184 decision 3).
- A data item's id uses the `item:` scheme; existing ids never change (ADR-177 decision 1).

**Assumptions:**

- The first release's data types are observation, place and event, each registered by an extension.
- A data transport has already fetched, stored and checksummed every file it returns.
- The dev database (`devengine`) is a fair place to measure the R9 shapes. Production hardware may
  differ, so the result is a gate on the dev database, not a promise.

## Design

### 1. A data item has no body (R1)

A data type registers with `ContentType(...)` and a new `data` field that holds a `DataSpec`:

- the **natural key** function, from a record to the tuple that identifies the item (§6);
- the type's own **table** (ADR-181 decision 3, "filtered, joined or sorted on") and the writer that
  fills it;
- an optional **entity link** (§8);
- the **supersession rule** (§6).

An item row on `content_items` carries `content_type`, `title`, `observed_at` or
`period_start`/`period_end`, the publisher through `source_id`, and `served`. It has no `documents`
row. Its values live in the type's table, keyed by `item_id`. The registry refuses a data type that
sets `fetch_body` or names a text transport.

`content_items` columns that assume text (`has_transcript`, `has_gi`, `has_kg`, `text_kept`) keep
their defaults. `served` stays 1 because the rule `NOT unusable AND NOT withheld AND text_kept` holds
by default (`schema.py:587-590`).

The type's table lives in the `corpus` schema, beside the item. That needs ADR-184 decision 2 built:
`DbModule` names planes only today (Rollout, phase 0).

### 2. A data entry point beside text-in (R2)

A data transport returns structured records, not text. The platform adds:

```python
@dataclass(frozen=True)
class DataItem:
    item_id: str
    metadata: Mapping[str, Any]
    record: Mapping[str, Any]
    evidence: DatasetEvidenceInput
    artefacts: Sequence[ArtefactInput] = ()
    cursor: Optional[str] = None
```

`Transport` gains `list_data` beside `list_items`. A transport sets exactly one; the registry refuses
both or neither. `run_source` (`content_types.py:458`) gains one branch before the text-in call: a
type with `data` set goes to a new `run_data_source` in `workflow/data_in.py`, beside
`run_text_source` (`workflow/text_in.py:516`). The two multi-feed loops already call `run_source`
once per source (`cli.py:4950`, `cli.py:5149`, `service.py:168`, `service.py:345`), so neither loop
changes.

A "file reference" is an `ArtefactInput` for a file the transport already stored: path under the
corpus root, media type, size, SHA-256, retention class (§5) and the URL it came from. On ingest the
platform recomputes the SHA-256 of the stored bytes and refuses a mismatch.

`ItemContext.body_path` is empty for a data item. Hooks read the type from the item context as
before (ADR-177 decision 7).

### 3. Stage profiles with no text stages (R3)

`STAGES` (`content_types.py:77`) lists the text and audio stages. It gains `ingest`, `validate`,
`derive` and `render`:

| Stage | What it does |
| --- | --- |
| `ingest` | Writes the item, the type's row, the evidence and the artefacts in one transaction. The platform owns it |
| `validate` | Runs the type's check on the record (ranges, units, a known place). A type supplies it |
| `derive` | Runs the type's aggregation or detection and writes derived items with evidence (§4, task 5). A type supplies it |
| `render` | Writes rendered artefacts such as tiles. A type supplies it |

A data type's profile names its stages, for example `[ingest, validate, derive]`.
`runs_for_item` (`content_types.py:338`) already asks the profile first, so the translation, summary,
GI, KG and ad-cleaning stages never run for it. A type supplies `validate`, `derive` and `render` as
`DataSpec.stages: Mapping[str, Callable[[ItemContext, DataItem], None]]`.

### 4. A dataset registry, evidence and how readers use it (R4)

Four new corpus tables, owned by the platform's `corpus` history (ADR-184):

- `datasets` (provider, dataset id, version, title, credit line, DOI, landing URL; unique on
  provider, dataset id and version).
- `dataset_evidence` (below).
- `dataset_evidence_inputs` (derived evidence to input evidence, for task 5).
- `artefacts` (stored files; §5).

`dataset_evidence` is separate from `evidence` because the text table requires a document and a
segment span (`schema.py:1206-1245`). Making them nullable would weaken the text table's checks
(`evidence_span_check`). Alternatives are in "Alternatives considered".

| R4 field | Column |
| --- | --- |
| provider, dataset id, version | `dataset_pk` (to `datasets`) |
| variable | `variable` |
| time | `period_start`, `period_end` |
| area | `place_item_id` (a place item) or `bbox_lon_min`, `bbox_lat_min`, `bbox_lon_max`, `bbox_lat_max`; a check requires exactly one |
| file name, retrieval time, checksum | `artefact_id` (to `artefacts`, §5), which holds them |
| product state | `product_state`, `preliminary` or `final` |
| method | `method_version`, text |
| history | `supersedes_id` (§6) |

How each reader task is met:

1. **Cite.** Join `dataset_evidence` to `datasets`: the credit line and DOI.
2. **Re-fetch.** The artefact holds the URL the transport used. `dataset_evidence` holds the variable,
   time and area, which give the subset request.
3. **Verify.** Hash the stored file at the artefact's path and compare it with the artefact's
   checksum.
4. **Show product state.** `product_state` tells preliminary from final. Both rows exist after a
   supersession, linked by `supersedes_id`.
5. **Trace a derived value.** A derived item's evidence names its `method_version` and lists its
   inputs in `dataset_evidence_inputs`. Each input is an evidence row, so each leads to its cells,
   files and datasets.

An area is a place id or a box in the first release. Arbitrary geometry waits for R10.

### 5. An artefacts table (R5)

`artefacts` holds files: `artefact_id`, `source_id`, `item_id` (null for a raw file that many items
share), `kind` (`raw` or `rendered`), `path`, `media_type`, `size_bytes`, `sha256`, `source_url`,
`retrieved_at`, `retention_class`. A raw provider file for one day feeds about 2,000 items, so the
artefact belongs to the source, and evidence links each item to it.

Retention classes: `keep` (a raw file is evidence), `rederivable` (a rendered output) and `transient`.
Deleting an item's rendered outputs removes `rendered` rows for that `item_id`; a `raw` row has no
`item_id` and stays. A retention sweep never deletes a `keep` artefact that evidence references.

`assets` does not fit: it keeps one file per owner and role and has no checksum, size or retention
class (`schema.py:480-493`).

### 6. Supersession by natural key (R6)

The natural key identifies an item across versions. A newer version has the same key and replaces the
current values.

| Type | Natural key |
| --- | --- |
| Observation | provider, dataset id, variable, place id, period start, period length |
| Place | scheme, code (for example a 5-degree grid scheme and a cell code, or a named-area scheme and its number) |
| Event | detector or authority, kind, place id, start date |

The key goes into `content_items.external_item_id`, unique per source
(`content_items_source_external_key`), so a second ingest finds the same row. Preliminary to final,
and a provider reprocessing into a new dataset version, both supersede inside one key. The version and
product state live on the evidence.

On a newer version, in one transaction:

1. insert a `dataset_evidence` row with `supersedes_id` set to the current one;
2. update the type's row with the new values and the new evidence id;
3. leave the old evidence row and every artefact in place.

The current evidence of an item is the one no row supersedes, the rule `documents` already uses
(`documents_supersedes_key`, `schema.py:646`). The type's `DataSpec` supplies
`supersedes(old, new) -> bool`; the default replaces when the new product state is at least as final
and the dataset version is not older.

### 7. Scheduled data jobs with run records (R7)

A data job runs in a **worker process**: it starts the existing `SchedulerService`
(`server/scheduler.py:277`) for extension kinds only, mounts no route and binds no port. Three reasons
for a new process and not the app-only one:

- A public deployment forces the jobs API off, and the scheduler is built only when it is on
  (`server/app.py:901-911`, `1007-1022`). Turning it on in the public process would mount the
  privileged `/api/jobs` routes or need a second switch.
- Corpus writes need the `pipeline_rw` role, and no plane role writes `corpus` (ADR-184 decision 3).
  The public app should not hold that role.
- A worker restarts without dropping web requests.

A data job is a new field, `Extension.data_jobs: Mapping[str, DataJob]`, with
`DataJob = Callable[[JobRun], None]`. `JobRun` carries `name`, `corpus_root`, `attempt` and a
recorder. `Extension.job_kinds` and `JobRunner` (`extensions.py:71`) stay unchanged, so the player's
digest and the existing jobs keep working. `_valid_job_kinds` (`server/scheduler.py:61`) adds the
`data_jobs` keys.

A run record is a row in `ingestion_runs` (`schema.py:346`): start is `created_at`, end is
`finished_at`, `status` is `running`, `succeeded`, `failed` or `stale`, and `summary` holds counts,
errors and the attempt number. Each item's result is a `run_item_outcomes` row (`schema.py:370`). The
worker retries a failed attempt up to the job's declared `max_attempts` with its `backoff_s`.
Proposed: one row per attempt (open question 4), and each retry row records the `ingestion_runs` id
of the first attempt.

**Not changed:** raw `text()` SQL is still not placed by the engine (`db/engines.py:167`). A data
job reads and writes through Core like any extension.

### 8. Places and events are items and entities (R8)

A place or event is an item of a data type that owns its values and geometry **and** has one linked
entity, created with it. Mention resolution and graph queries then work unchanged (ADR-185).

- The entity has type `object`. Ontology v3 already says an Object is "an event, place, creative work,
  product ..." (`docs/architecture/kg/kg.schema.json`), and `Place` is declared and not emitted
  (`docs/architecture/corpus/ontology-v3.md:63`). No change to `_ENTITY_TYPES` (`schema.py:272`).
- The place's natural key (scheme, code) is the entity's identifier: one `entity_identifiers` row
  (`schema.py:762`) with `scheme` and `value`, unique across entities.
- The ingest stage writes the entity and an `item_entities` row with role `about` from the item to
  its own entity (`schema.py:1356`).
- A text item that names "the Mariana Trench" resolves to the same entity through the identity
  build (ADR-186), so it links to the place node.
- A place's `join_scope` is empty. Its identifier is deterministic, so no identity join is needed.

Search and reads:

- The type declares `search: True` for place and event and `False` for observation. The search
  indexer builds a short card (title, aliases, type fields) for a searchable data item and nothing
  for a value.
- The entity readers take every type (ADR-185 decision 4), so a place is found by name through them
  with default reads unchanged. An item search finds a place when it asks for the type (open
  question 3).

### 9. Area and time reads (R9)

The platform adds `podcast_scraper/data_reads.py` with three reads over a type's values table, which
the type describes in a `DataTable` descriptor (table, item, place, variable and time columns, value
columns):

| Shape | Read | Expected size |
| --- | --- | --- |
| a | one place's 365-day series for one variable | 365 rows |
| b | one day for all places for one variable | about 2,000 rows |
| c | a 30 x 30 degree box (about 36 5-degree cells) for 30 days | about 1,080 rows |

The test seeds one variable over 365 days and about 2,000 cells (about 730,000 value rows) on the dev
database. The type's module declares the indexes: (variable, place, time) for a and c, and
(variable, time, place) for b. A box selects cells whose centre lies inside it, from the place table's
centre columns.

**How it is measured.** A test under `tests/integration/` seeds the 730,000 rows on the dev engine
(`docker --context dev`), runs each shape 20 times, records p50, p95 and maximum, and checks with
`EXPLAIN` that each uses its index. The gate is 200 ms for each shape at the maximum of 20 runs. **No
measurement exists yet: 200 ms is a target.** If a shape misses, the result and the plan go into this
RFC before the phase is accepted.

### 10. Later phases

R10 (geometry), R11 (the type filter for data types) and R12 (licence per dataset) are later phases
(Rollout). `datasets` is built now because task 1 needs a credit line and DOI. R12 adds licence and
redistribution columns to it.

## Changes to accepted decisions

This RFC proposes the edits below. It edits no ADR. If the maintainers accept it, each edit is a dated
note or a replaced sentence in the named ADR.

### ADR-177

**Decision 2, the sentence beginning "A transport lists new items".** Current:

> A transport lists new items for a source definition and returns, for each, either the text with its
> metadata or a URL to fetch.

Proposed:

> A transport lists new items for a source definition and returns, for each, the text with its
> metadata, a URL to fetch, or, for a data type, a structured record with the files it has already
> fetched and checksummed. The platform never fetches a URL for a data type.

**Decision 4.** Current:

> A text-in entry point runs beside `run_pipeline`. It takes items that are already text and runs the
> stages their type's profile names. It never reaches audio, transcription, diarization or ad cleaning.

Kept as written. Insert a new decision 4a after decision 4 and before decision 5; do not renumber:

> 4a. A data entry point runs beside the text-in one. It takes items that are structured records and
> runs the stages their type's profile names (`ingest`, `validate`, `derive`, `render`). It never
> reaches text, audio or enrichment stages.

**Decision 7, first bullet.** Current:

> Both multi-feed loops pass each source through one dispatch point, which picks `run_pipeline` or the
> text-in entry point by type.

Proposed:

> Both multi-feed loops pass each source through one dispatch point, which picks `run_pipeline`, the
> text-in entry point or the data entry point by type.

**Decision 7, second bullet.** Current:

> The processing job carries one item context (type, profile, item id, body path).

Proposed:

> The processing job carries one item context (type, profile, item id, body path; the body path is
> empty for a data item).

**Decision 8.** The text stays. Append a second dated note under the 2026-12-11 note, dated the day
the maintainers accept this RFC:

> **\<date of acceptance\>:** unchanged for data types. A data item is never in a default read. Places
> and events are found through the entity readers, which take every type (ADR-185), and by asking for
> their type.

**Stays as it is:** decisions 1, 3, 5, 6 and 9, and the Alternatives. Decision 1 lists what a type
names, including its stage profile; the code's stage vocabulary (`STAGES`, `content_types.py:77`)
gains four names, which needs no ADR text. The rejection of "news as a podcast with no audio" is the
reason a data item carries no fake body.

### ADR-178

**Context, first bullet.** Current:

> evidence anchored by a character range in its item's text, with a time range only when the item is
> timed;

Proposed:

> for an item with text, evidence anchored by a character range in its item's text, with a time range
> only when the item is timed; for a data item, evidence that points into a dataset;

**Decision 1, "evidence locators", first bullet.** Current:

> a character range in a named document of the item, always, with its variant for translations;

Proposed:

> for an item with text, a character range in a named document of the item, always, with its variant
> for translations; for a data item, a dataset evidence row (RFC-141), never a character range;

**Decision 1, the last "evidence locators" sentence.** Current:

> Untimed types write paragraph segments without times, so evidence anchors to a segment range for
> every type (DECISIONS rule 3).

Proposed:

> Untimed types write paragraph segments without times, so evidence anchors to a segment range for
> every type that has text (DECISIONS rule 3).

**Stays as it is:** the item id read for evidence, the KG 3.0 edge set, the time fields (a data
item uses `observed_at`, `period_start` and `period_end`), person roles, organisation identifiers,
decisions 2 to 5, and `Place` declared and not emitted. A GI 3.x artifact is not affected, because a
data item writes no GI or KG.

### Kept, with no text change

- **ADR-181.** A data type's table is the "own table, keyed by the item" of decision 3.
- **ADR-185.** A place or event is an `object` entity with appearances, with no source-specific
  category (decision 5).
- **ADR-172 decision 4 and ADR-168 section 3.** Unchanged. ADR-184 decision 2 is built, not changed.

## Alternatives considered

1. **The extension keeps its own tables (the status quo).**
   - **Pros:** needs no platform change.
   - **Cons:** each data extension rebuilds evidence, files and supersession; its items cannot take
     part in search or the graph.
   - **Why rejected:** it stays the fallback until phase 1 ships. It is not the design.
2. **Render the data as a text body.**
   - **Pros:** every text stage and reader works unchanged.
   - **Cons:** values become text spans that the text stages would read, and a checksum of a rendered
     body proves nothing about the source file.
   - **Why rejected:** the reason ADR-177 gave for news applies here.
3. **Make `evidence.document_id` and the span columns nullable.**
   - **Pros:** one evidence table for every type.
   - **Cons:** it removes `evidence_span_check` and the document foreign key from the table that every
     text reader trusts.
   - **Why rejected:** a second table costs a join only in data readers.
4. **Use `assets` for artefacts.**
   - **Pros:** no new table.
   - **Cons:** one file per owner and role, no checksum, size or retention class.
   - **Why rejected:** the changes would be larger than a new table.
5. **The platform fetches the URL.**
   - **Pros:** a transport becomes a plain list of URLs.
   - **Cons:** retries, authentication, rate limits and subset requests are per provider.
   - **Why rejected:** the transport already owns them (ADR-177 decision 2).
6. **Run data jobs in the app-only process.**
   - **Pros:** no new process to deploy.
   - **Cons:** the jobs API stays off there, and the process lacks the corpus write role.
   - **Why rejected:** design §7 gives both reasons.
7. **A place as an entity only, or as an item only.**
   - **Pros:** one object to store, not two.
   - **Cons:** an entity only has nowhere for geometry and values; an item only breaks mention
     resolution and the graph.
   - **Why rejected:** the design needs both behaviours (§8).

## Testing strategy

| Requirement | Test | Layer |
| --- | --- | --- |
| R1 | a fixture data type ingests an item with no body and reads it back; the byte-identical podcast gate stays green | integration |
| R2 | a fixture transport returns a record and a file; the dispatcher runs the data path; `run_text_source` is not called | unit |
| R3 | a profile `[ingest, validate, derive]` runs three stages and records no enrichment stage | unit |
| R4 | a fixture item passes the five reader tasks (cite, re-fetch, verify, product state, trace) | integration |
| R5 | the stored file's SHA-256 equals the artefact row; deleting rendered outputs keeps the raw artefact; a mismatched checksum is refused | integration |
| R6 | a final record supersedes a preliminary one; both evidence rows and the raw file remain; the item id is unchanged | integration |
| R7 | a scheduled fixture job runs in the worker; a forced failure and a retry leave two readable `ingestion_runs` rows | integration |
| R8 | a place ingests with one linked entity; a text item naming it links to that entity; a value is not in search | integration |
| R9 | the measurement in §9 | integration, dev engine |

## Rollout

Every step is expand-only and a release of its own, with no flag day (ADR-172 decision 6).

- **Phase 0, prerequisite:** build ADR-184 decision 2, so a `DbModule` can name the `corpus` schema.
  Nothing in this RFC changes until it ships.
- **Phase 1a (R1, R2, R3):** `DataSpec`, `DataItem`, `list_data`, the data entry point, the four
  stages and a fixture data type.
- **Phase 1b (R4, R5, R6):** the `datasets`, `artefacts`, `dataset_evidence` and
  `dataset_evidence_inputs` tables as a corpus migration (RFC-135), and the supersession rule.
- **Phase 1c (R7):** `Extension.data_jobs`, the worker process and the run records.
- **Phase 1d (R8, R9):** the place and event entity link, the searchable flag, `data_reads.py` and the
  measurement. Phase 1 is accepted when the §9 numbers are measured and met.
- **Phase 2 (R10, R11):** geometry on places; the type filter for data types in catalog and API reads.
- **Phase 3 (R12):** licence and redistribution on `datasets`, and the export refusal.

**Rollback.** Each phase adds tables and fields no existing reader uses. The previous release runs on
the migrated database (ADR-172 decision 5). A phase with a defect is held back as a release; no data
needs restoring.

**Success criteria:**

1. Every acceptance test in the Goals table passes in CI.
2. The podcast and news byte-identical gates pass unchanged.
3. The three R9 shapes are measured on the dev database and each meets 200 ms, or the RFC records the
   measured numbers and a revised target.

## Open questions

1. **Item grain.** One item per dataset, variable, place and day adds about 730,000 rows a year per
   variable to `content_items`, with its indexes, including the trigram index on `title`
   (`schema.py:611-615`). Measure the write cost and index size on the dev engine before phase 1a.
   The alternative is one item per variable and day with the values in the type's table, which
   changes the R9 shapes.
2. **Entity type.** `object` needs no schema change. A new `place` and `event` entity type needs a
   change to `_ENTITY_TYPES` and to the ontology. This RFC proposes `object`.
3. **Search of a place.** Default item search stays podcast-only (ADR-177 decision 8). Does "searching
   a place name returns the place" mean the entity search, which already takes every type, or the item
   search with the type asked for? This RFC proposes the first.
4. **Retries.** One `ingestion_runs` row per attempt, or one row with an attempt counter?
5. **The worker.** Its command name, and whether `JobRun` should carry the `app` for a job that needs
   it. A worker has none.
6. **Retention classes.** Are `keep`, `rederivable` and `transient` enough for a first release?
7. **Credit and DOI.** They sit on `datasets` now. Does R12's dataset record extend that table or
   replace it?
8. **Box rule.** A box selects cells whose centre lies inside it. Should it select cells that
   intersect it?
9. **Volume figures.** The ocean-data extension's estimates are 657,000 and 730,000 rows a year per
   variable, and neither equals 2,028 cells x 365 days (740,220). This RFC uses 2,000 x 365 =
   730,000; a measurement replaces it.

## Not covered

- **Not measured:** every R9 number is a target. No row of this design has run on a database.
- **Not designed:** geometry and point-in-polygon (R10); the type filter for data types in catalog and
  API reads (R11); licence and redistribution (R12); the player and viewer cards for data items; MCP
  tools over data; a retention sweep's schedule.
- **Not built:** every item in this RFC. The design cites what exists today; the prerequisite
  (ADR-184 decision 2) is not built.
- **Not verified:** that 200 ms holds on production hardware; that the retry design survives a worker
  restart mid-run.
