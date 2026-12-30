# RFC-141: Non-text content types

- **Status**: Accepted (2026-12-23); §7 phase 1a built (2026-12-25, #2836), phase 1a+ built (2026-12-28)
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
  - [ADR-186](../adr/ADR-186-cross-corpus-identity-is-one-build.md),
    [ADR-187](../adr/ADR-187-joins-across-scopes-are-reviewed.md): identity joins by scope; joins
    across scopes are reviewed (a text mention reaches a place, §8)
  - [ADR-168](../adr/ADR-168-installed-extensions.md): installed extensions
- **Related RFCs**:
  - [RFC-134](RFC-134-news-as-the-second-content-type.md): news as the second content type, the
    precedent for a second type
  - [RFC-139](RFC-139-every-entity-every-source.md): every entity, every source

## Abstract

This RFC lets the platform hold items whose content is data, files or places, with no text body. It adds
a data entry point beside the text-in one, evidence that points into a dataset, a table of stored
files, supersession by natural key, scheduled data jobs with run records, and places and events that
are both data items and graph entities. Today three accepted decisions assume text, so an extension
that works with measurements keeps its own tables and cannot use the platform's evidence, search or
graph. The design reuses the shared item table (ADR-181) and adds four corpus tables in phase 1
(and a fifth, `artefact_inputs`, in phase 2), one entry point and one process shape. The first release (phase 1) builds R1 to R9 and R12; phase 2 builds R10
and R11. R12 is a licence, a credit line and a `show` field on each dataset, which govern what a read
displays; the platform redistributes no provider data. Every query-speed figure in this RFC is a
target, not a measurement.

**Architecture alignment:** the dispatch point, the registries and the extension fields already exist
(`content_types.py`, `extensions.py`). This RFC adds to them. It changes no podcast or news path; the
byte-identical artifact gate of ADR-177 covers that.

**Terms used here:**

- **GI** and **KG**: the grounded-insight and knowledge-graph artifacts of an item
  ([glossary](../guides/GLOSSARY.md)).
- **DOI**: a digital object identifier, a persistent link to a published dataset.
- **SHA-256**: a hash of a file's bytes, used as its checksum.
- **Plane**: a database schema for one serve role (`player` or `operator`).
- **`join_scope`**: the scope within which the identity build (ADR-186) joins spelling variants of a
  person, organisation or topic into one entity (podcasts the show, news the publisher).
- **Downstream data consumer**: the application that uses the ocean-data extension's items and
  states the requirements R1 to R12.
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

**Use cases.** The ocean-data extension is the first extension to use data types, as news was the first type after podcasts.
Its types are examples, not the design. No volume below is measured in this repository.

| Type | One item is | Volume |
| --- | --- | --- |
| Observation | one dataset, variable and day (one provider file), for example a sea-surface-temperature anomaly for one date. Its cell values are rows in the type's own table | 365 items a year per variable and about 740,000 value rows (open question 9) |
| Place | a 5-degree grid cell, a named sea area, a site such as a trench | thousands, slow-changing (assumed, not measured) |
| Event | a marine heatwave over a place and a period, detected or confirmed by an authority | tens to hundreds a year (assumed, not measured) |
| Artefact | a raw provider file or a rendered tile | thousands a day (assumed, not measured) |

The 740,000 figure is 2,028 cells a day x 365 days = 740,220 rows a year per variable. The extension's
prototype reported the 2,028 cells; this repository has not measured it.

## Goals

The first release builds R1 to R9 and R12. R10 and R11 are a later phase. Each requirement has the
test that accepts it.

| # | Goal | Acceptance test | Phase |
| --- | --- | --- | --- |
| R1 | Items without body text: identity, times and publisher on the shared item, values in the type's own table | Register a test data type in fixtures, ingest one item with no body. It reads back by id with its type fields, and podcast output is byte-identical | 1 |
| R2 | A data entry point beside text-in, routed by the one dispatch point | A fixture transport returns a record and a file. The dispatcher runs the type's stages and does not call the text-in path | 1 |
| R3 | Stage profiles with no text stages | A profile `[ingest, validate, derive]` runs exactly those three on a data item. No enrichment or model stage runs | 1 |
| R4 | Evidence for data, beside the text span | All five reader tasks of §4 pass on a fixture item | 1 |
| R5 | Artefacts: raw files and rendered outputs tracked with URI, media type, size, checksum and retention class | Ingest stores a file. Its artefact row's checksum matches the stored bytes. Deleting the item's derived outputs leaves the raw artefact | 1 |
| R6 | Supersession: a newer version of the same item replaces the current values and keeps the old evidence and artefact | The final file replaces the values and evidence id of the preliminary day. The preliminary evidence row and raw file remain | 1 |
| R7 | Scheduled data jobs with run records, in a process that is not the privileged jobs API | A scheduled fixture job runs in the worker process (§7). Its run record is readable after a forced failure and a retry | 1 |
| R8 | Places and events are searchable and are graph nodes. Values are not indexed | Searching a place name returns the place through the entity search. A text item that spells the place's name exactly as the place's primary name links to the place node (§8). A value is reachable from the place, not from search | 1 |
| R9 | Area and time reads for three shapes (§9) | Each shape returns in under 200 ms on the dev database, as a target to measure | 1 |
| R10 | Geometry on places with a stable id scheme | A cell id and a named area resolve to geometry. Point-in-polygon finds the cell for a coordinate | 2 |
| R11 | Data types in shared reads by request, for a type that is listed in item reads | A read with a data type's filter lists its items. A type that is not listed in item reads is never returned. The default reads are unchanged | 2 |
| R12 | A licence, a credit line and a `show` field per dataset, and evidence points to the dataset. They govern what a read displays, not what is exported | A read of a dataset whose `show` is `no` or `to_verify` is refused. A read of one whose `show` is `conditional` returns a flag. The credit line comes from the dataset record | 1 |

## Non-goals

- **The platform does not fetch URLs for data types.** A transport owns fetching, retries and
  checksums, and hands the platform a file it already stored (§2). `ContentType.fetch_body` stays
  empty for a data type.
- **No arbitrary geometry before R10.** An area is a place id or a longitude/latitude box (§4).
- **No change to podcast or news output,** metadata, ids or reads.
- **No text stage on a data item:** no translation, summary, GI or KG extraction, and no ad cleaning.
- **No indexing of values in search.** Values are reached through their place or event.
- **No redistribution and no export.** The platform builds no feature that hands provider data to a
  third party. `show` and the licence fields govern display and credit only (R12).
- **No new entity kind in the ontology** (§8).

## Constraints and assumptions

**Constraints:**

- Expand-only migrations: a release only adds tables and columns (ADR-172 decision 6).
- Extension tables are placed only in SQLAlchemy Core statements; raw `text()` SQL is not translated
  by the engine (`extensions.py` `DbModule` docstring; ADR-172 decision 4). Data reads use Core.
- Only the `pipeline_rw` role writes corpus tables, and no plane role does (ADR-184 decision 3).
  The `corpus_ro` role reads them, with its own statement timeout (`db/settings.py`). Every read in
  this RFC uses `corpus_ro` (§9).
- A data item's id uses the `item:` scheme; existing ids never change (ADR-177 decision 1).

**Assumptions:**

- The first release's data types are observation, place and event, each registered by an extension.
- A data transport has already fetched, stored and checksummed every file it returns.
- The dev database (`devengine`) is a fair place to measure the R9 shapes. Production hardware may
  differ, so the result is a gate on the dev database, not a promise.

## Design

### 1. A data item has no body (R1)

A data type registers with `ContentType(...)` and a new `data` field that holds a `DataSpec`:

- the **natural key** function, from a record to the tuple that identifies the item, and its text
  form (§6);
- a **title** function, from a record to the item's title;
- the type's own **table** (ADR-181 decision 3, "filtered, joined or sorted on") and the writer that
  fills it;
- an optional **entity link** (§8);
- the **supersession rule** (§6);
- `listed_in_reads`, whether item reads may list the type at all (§10). The field exists from
  phase 1b, defaults to false and is read only in phase 2.

An item row on `content_items` carries `content_type`, `title`, `observed_at` or
`period_start`/`period_end`, the publisher through `source_id`, and `served`. It has no `documents`
row. Its values live in the type's table, keyed by `item_id`. The registry refuses a data type that
sets `fetch_body` or names a text transport.

**How a data item gets its title, slug and natural id.** The shared item requires all three
(`content_items.title`, `slug` and `natural_id`, `schema.py:545`) and a transport supplies none of
them.

| Field | Minted by |
| --- | --- |
| `external_item_id` | the text form of the natural key (§6) |
| `natural_id` | `item:{type}:{key}`, as `item_id` in `content_types.py:318` makes it, where `{key}` comes from the type's `identity` function: for a data type, the first 20 hexadecimal characters of the SHA-256 of `external_item_id`, the form `url_identity` (`content_types.py:311`) gives a URL. The transport never mints it |
| `slug` | `item_slug(source natural id, external_item_id, "")` (`db/corpus_keys.py:110`), the function that mints a news item's slug |
| `title` | the type's title function. For an observation: the dataset title, the variable and the day, for example `Example dataset, sst_anomaly, 2026-12-20` |

At file grain a record holds all of a file's cell values. The type's writer inserts them as rows of
its table in the ingest transaction.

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

A "file reference" is an `ArtefactInput` for a file the transport already stored: a URI, media type,
size, SHA-256, retention class (§5) and the URL it came from. The first release accepts `file:` URIs
under the corpus root; another scheme, such as object storage, needs no schema change. On ingest the
platform recomputes the SHA-256 of the stored bytes and refuses a mismatch.

`DatasetEvidenceInput` also names the dataset: provider, dataset id and its descriptive fields: `title`,
`doi`, `landing_url` and, at most, `credit_text` as a default (§4). The first ingest of a dataset writes
its `datasets` row from these. A transport never supplies `licence`, `licence_url`, `show` or
`show_basis`.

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

**If `validate` fails.** `ingest` has already committed, so the item and its evidence exist. A failed
check raises `DataValidationError` with the check's name. Then:

1. the item gets the `unusable` flag, so the existing rule sets `served` to 0 (`schema.py:587-590`);
2. the evidence and the artefacts stay, because the stored file is the proof of what the provider
   sent;
3. `derive` and `render` do not run for that item;
4. the run records one `run_item_outcomes` row with outcome `validation_failed` and the check's name
   in `detail`;
5. the run's `status` stays `succeeded` if the job itself did not raise; `summary` counts the failed
   items.

`validate` can also flag individual value rows instead of failing the record: a row gets a quality
flag (`valid` false). Current reads exclude flagged rows, and the run counts them in
`run_item_outcomes.detail`. One bad cell then does not remove a whole day. Only a failure of the
record as a whole marks the item `unusable`.

A later record with the same natural key that passes `validate` supersedes the item (§6) and clears
`unusable` in the same transaction.

### 4. A dataset registry, evidence and how readers use it (R4)

Four new corpus tables, owned by the platform's `corpus` history (ADR-184):

- `datasets`: one row per data product. Columns: `provider`, `dataset_id`, `title`, `doi`,
  `landing_url`, and the R12 columns `licence`, `licence_url`, `credit_text`, `show` and
  `show_basis`. Unique on `provider` and `dataset_id`. The dataset's version is not a column here; it
  is on each evidence row.
- `dataset_evidence`: its columns are in the R4 field table below.
- `dataset_evidence_inputs`: `evidence_id`, `input_evidence_id` and `place_item_id`, which is null
  when the whole input is meant. A file-grain input holds many cells, so the place names the cell
  of the input a derived value used (task 5).
- `artefacts` (stored files; §5).

**The R12 columns.**

| Column | Meaning |
| --- | --- |
| `licence` | the licence name, text, null until known |
| `licence_url` | a link to the licence terms, null until known |
| `credit_text` | the credit line a page prints, which a read returns with the values |
| `show` | `yes`, `conditional`, `no` or `to_verify`; default `to_verify` |
| `show_basis` | text: the clause or the check that `show` rests on, and for `conditional` the condition |

A check requires `credit_text` when `show` is `yes` or `conditional`. A read of a dataset whose
`show` is `no` or `to_verify` is **refused**: the reads in §9 and the cite read of task 1 raise
`DatasetNotShowable` and return no value. A read of a `conditional` dataset is **flagged**: it
returns the values with `show_conditional` set and `show_basis`, and the caller must honour the
condition. A derived item (task 5) is refused when any of its inputs belongs to a dataset that is
refused. `show` governs display and credit only; nothing in this RFC exports or redistributes data.
The R12 columns arrive with `datasets` in phase 1c.

**Who sets the R12 fields.** Only an operator path writes `licence`, `licence_url`, `show` and
`show_basis`, and `credit_text` beyond the transport's default. The path is a `datasets set` command
running as `pipeline_rw`, or a reviewed file the worker applies. Each write records who made it and
when. `show` is never inferred from a licence name: a licence called open still leaves `show` as it
was until an operator sets it. A dataset with no operator record keeps `show = to_verify`, so every
read of it is refused.

`dataset_evidence` is separate from `evidence` because the text table requires a document and a
segment span (`schema.py:1206-1245`). Making them nullable would weaken the text table's checks
(`evidence_span_check`). Alternatives are in "Alternatives considered".

| R4 field | Column |
| --- | --- |
| provider, dataset id | `dataset_pk` (to `datasets`) |
| version | `dataset_version`, text |
| variable | `variable` |
| time | `period_start`, `period_end` |
| area | `place_item_id` (a place item) or `bbox_lon_min`, `bbox_lat_min`, `bbox_lon_max`, `bbox_lat_max`; a check requires exactly one |
| file name, retrieval time, checksum | `artefact_id` (to `artefacts`, §5), which holds them |
| product state | `product_state`, `preliminary` or `final` |
| method | `method_version`, text |
| climatology | `climatology`, text, null when the value is not an anomaly: the reference period or dataset it is relative to |
| history | `supersedes_id` (§6) |

The fields listed for R4 name no unit or climatology, so this RFC places them. The **unit** stays in the
type's table, because it describes a value and the `DataTable` descriptor returns it with the value
(§9). It may be a per-variable constant, not a text column repeated on each row. The **climatology** is on the evidence row, because it is part of how the value was produced
and a provider reprocessing can change it, which makes it a supersession (§6). At file grain a
file's evidence has a box as its area, the file's coverage; the value row names its cell.

How each reader task is met:

1. **Cite.** Join `dataset_evidence` to `datasets`: the `credit_text`, the DOI and the licence. The
   read follows the `show` rule above.
2. **Re-fetch.** The artefact holds the URL the transport used. `dataset_evidence` holds the variable,
   time and area, which give the subset request.
3. **Verify.** Hash the stored file at the artefact's URI and compare it with the artefact's
   checksum.
4. **Show product state.** `product_state` tells preliminary from final. Both evidence rows exist
   after a supersession, linked by `supersedes_id`, and so do both sets of value rows (§6): the
   preliminary value stays readable next to the final one.
5. **Trace a derived value.** A derived item's evidence names its `method_version` and lists its
   inputs in `dataset_evidence_inputs`. Each input is an evidence row plus a place, so each leads to
   its cell, file and dataset.

An area is a place id or a box in the first release. Arbitrary geometry waits for R10.

### 5. An artefacts table (R5)

`artefacts` holds files: `artefact_id`, `source_id`, `item_id` (null for a raw file that more than
one item shares), `kind` (`raw` or `rendered`), `uri`, `media_type`, `size_bytes`, `sha256`,
`source_url`, `retrieved_at`, `retention_class`. `uri` is a URI, not a path, so a store other than
the corpus root can hold the bytes later (§2). At file grain a raw provider file feeds one item,
unless a file holds several variables. The artefact belongs to the source, and evidence links each
item to it.

Retention classes: `keep` (a raw file is evidence), `rederivable` (a rendered output) and `transient`.
Deleting an item's derived outputs removes only `rendered` rows for that `item_id`; a `raw` row stays
whether or not it names an item. A retention sweep never deletes a `keep` artefact that evidence
references.

**Composite credits (phase 2).** A rendered artefact such as a tile can draw on several datasets. An
`artefact_inputs` table (`artefact_id`, `evidence_id`) lists the evidence rows a rendered artefact
was drawn from. Its credit line is the union of the `credit_text` of those datasets. A raw artefact
has no inputs.

`assets` does not fit: it keeps one file per owner and role and has no checksum, size or retention
class (`schema.py:480-493`).

### 6. Supersession by natural key (R6)

The natural key identifies an item across versions. A newer version has the same key and replaces the
current values.

| Type | Natural key |
| --- | --- |
| Observation (one dataset, variable and day) | provider, dataset id, variable, period start, period length |
| Place | scheme, code (for example a 5-degree grid scheme and a cell code, or a named-area scheme and its number) |
| Event | detector or authority, kind, place id, start date |

An observation's key has no place: its cells are rows of the type's table, keyed by place id.

**The text form of a key** goes into `content_items.external_item_id`, unique per source
(`content_items_source_external_key`), so a second ingest finds the same row. It is a stable id, so
the rule is fixed:

1. Write each component as text, in the key's order above.
2. Write a date as `YYYY-MM-DD` and a period length as an ISO 8601 duration (`P1D` for a day).
3. Percent-encode `%` as `%25` and `|` as `%7C` inside each component. Change no case.
4. Refuse an empty component. Refuse `|` and `%` in a registered scheme, provider or dataset id.
5. Join the components with `|`.
6. A place id inside an event's key is the place's `external_item_id` after step 3.

An `external_item_id` is URL-encoded again when it appears in a route.

Examples, with illustrative provider and dataset names:

- observation: `example-provider|example-dataset|sst_anomaly|2026-12-20|P1D`
- place: `grid5|+10-030`
- event: `detector-a|marine_heatwave|grid5%7C+10-030|2026-12-20`

Preliminary to final, and a provider reprocessing into a new dataset version, both supersede inside
one key. The version and product state live on the evidence.

**Value rows are kept.** The type's table keys each value row by `item_id`, the place and the
`evidence_id` that produced it, and carries an `is_current` flag. On a newer version, in one
transaction:

1. insert a `dataset_evidence` row with `supersedes_id` set to the current one;
2. insert the new value rows with the new evidence id and `is_current` true;
3. set `is_current` false on the superseded value rows;
4. leave the old evidence row, the old value rows and every artefact in place.

The previous value stays readable, so task 4 shows a preliminary and a final value side by side
without recomputing from the raw file. The cost is a second set of value rows for each superseded
day: about twice the volume of §9 for a product that publishes a preliminary file and then a final one,
which is the expected case, not the worst case. `dataset_evidence.supersedes_id`
is unique, so an evidence row has at most one successor and the chain cannot fork.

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

**Engines the worker opens.** A worker with no routes opens two engines:

- **`pipeline_rw`**, for the run records and the corpus writes. `init_pipeline_engine`
  (`db/engines.py:294`) opens it and refuses to start unless the corpus schema is at head
  (`_check_corpus_ready`, `db/engines.py:275`).
- **The plane engines**, for an extension's own `DbModule` tables. `init_engines`
  (`db/engines.py:228`) opens the plane's read-write and read engines for the one plane named in the
  environment (`PLANES`, `db/settings.py:11`) and checks that every module history on that plane is
  at head (`check_ready`, `db/engines.py:181`). Phase 1a ships before phase 0, so the extension's
  tables are still plane-schema tables (`DbModule.planes`, `extensions.py:153`) and the worker needs
  this engine.

A worker that reads the corpus also needs `corpus_ro` (`init_corpus_engine`, `db/engines.py:252`).
`SchedulerService` runs with no app, and the worker runs data jobs only (open question 12, decided).

A data job is a new field, `Extension.data_jobs: Mapping[str, DataJob]`, with
`DataJob = Callable[[JobRun], None]`. `JobRun` carries `name`, `corpus_root`, `attempt` and a
recorder. It carries no `app`: a worker has no web app, and the extension's own job needs none.
`Extension.job_kinds` and `JobRunner` (`extensions.py:71`) stay unchanged, so the player's digest and
the existing jobs keep working. `_valid_job_kinds` (`server/scheduler.py:61`) adds the `data_jobs`
keys.

A run record is a row in `ingestion_runs` (`schema.py:346`): start is `created_at`, end is
`finished_at`, `status` is `running`, `succeeded`, `failed` or `stale`, and `summary` holds counts,
errors and the attempt number. Each item's result is a `run_item_outcomes` row (`schema.py:370`).

- **One row per attempt.** The run's `natural_id`, which is unique, is
  `{job name}:{scheduled time in UTC, ISO 8601}:{attempt}`, so a retry never collides with the
  attempt before it.
- **A retry row names the first attempt.** Its `summary` holds the `natural_id` of the first
  attempt's row.
- **The worker retries** a failed attempt up to the job's declared `max_attempts` with its
  `backoff_s`.
- **After a worker restart,** the worker marks a row left `running` as `stale`, the status the table
  already has for a process that died before it closed the row (`schema.py:359`). The next
  attempt is a fresh attempt with the next number. It repeats work the dead attempt may have done, so
  a data job must be idempotent. The natural keys of §6 give that for ingest: a second ingest of the
  same record finds the same item. *Phase 1a as built* started no attempt for the interrupted
  slot; since the 2026-12-30 amendment below, the start runs the newest interrupted slot once more.
  A retry waiting on its timer is still lost with the process (see the server guide's worker
  section).

**Not changed:** raw `text()` SQL is still not placed by the engine (`db/engines.py:167`). A data
job reads and writes through Core like any extension.

**Amendment, phase 1a as built (2026-12-25, #2836).** The review in #2836 and the database
owner's rulings changed this section as follows.

- **Types.** `DataJob` is a dataclass, not a bare callable: `run(JobRun)`, `max_attempts` and
  `backoff_s` (`extensions.py`). `JobRun` also carries `kind`, `slot` (the scheduled time, UTC),
  `run_id` (the attempt's natural id) and `first_run_id`; its recorder is `record(counts)`, which
  merges into `summary.counts`. "Job name" is the schedule entry's name; the kind is recorded in
  the `job_kind` column and in `summary.job_kind`. `JobRunner`, `job_kinds` and the scheduler's
  four-argument spawn are unchanged.
- **The schedule.** The worker reads its own file (`data_jobs:`, `jobs run --schedule`), not the
  server's `scheduled_jobs:`, and registers data kinds only. `_valid_job_kinds` does not add the
  `data_jobs` keys: a server's schedule still refuses a data kind. A kind declared twice, or in
  both `data_jobs` and `job_kinds`, stops the worker.
- **Where job rows go.** In `ingestion_runs`, marked by a nullable `job_kind` (corpus_0040,
  expand-only, with a partial index on `status` where `job_kind` is set; NULL is a pipeline run;
  no backfill). The natural id is `job:{entry}:{slot}:{attempt}`. The claim is an insert that does
  nothing on a taken id, never an upsert. The pipeline's readers and writers add
  `job_kind IS NULL`: the run summaries (`intents.ingestion_run_summaries`), the corpus status
  (`operations_rows.source_run_status`), the prefix lookup in `resolve_run_id`, the job reconcile's
  `mark_job_runs_stale`, and `record_run`'s upsert, which no longer updates a job row.
- **The sweep** at start marks stale only rows with `job_kind` set, `running`, under an entry in
  that worker's schedule. Since the 2026-12-30 amendment, only those whose worker stopped beating
  (below).
- **The command** is `python -m podcast_scraper.cli jobs run --schedule FILE --corpus-root DIR`, matched before
  extension commands. It exits 2 rather than run nothing (see the server guide).
- **Also in 1a:** a signal marks the in-flight rows stale before exit; a retry waits on a timer
  of its own, so the back-off does not hold the next slot; a heartbeat file stands in for a
  health port.
- **Not in 1a:** the narrower role for run records (deferred), a run of the slots missed while
  the worker was down (they are reported, as the server's are), a lock between two workers
  beyond the claim, and item-outcome rows for data jobs.

**Amendment, phase 1a+ (2026-12-28, built).** Four additions to the worker, each asked for by
an extension owner. They are a second part of phase 1a,
not the Rollout's phase 1b (the data entry point), and need none of phases 0 to 1d. Since phase 1a,
a job can also end `skipped` with a reason (`JobSkipped`, corpus_0044); the second addition uses it.

- **Missed slots run, when the entry asks.** A schedule entry gains `catch_up: N` (default 0:
  today's behaviour, a report only). At start, before the scheduler takes over, the worker finds
  the entry's slots with no row: cron slots after the entry's newest row (or, with no row, after
  the worker's first start, the state file's `since`) and before now. It runs the newest `N` of
  them, oldest first, one at a time, each as attempt 1 of its own slot, with
  `summary.trigger = "catch_up"`. The claim keeps two workers from running one slot twice. A slot
  beyond `N` is reported as today (`pipeline_run.skipped`, reason `beyond_catch_up`). `N` is at
  most 31. The cap is the deployment's: the schedule file is the operator's, not the extension's.
- **One job after another.** An entry may name `after: <entry>` in place of `cron`. When an
  attempt of the named entry ends `succeeded` or `skipped`, the worker runs the dependent entry
  for the same slot, as its attempt 1, in the same worker. A `skipped` upstream does not stop the
  chain: the dependent runs and decides for itself. When the named entry's slot ends with
  no attempt left (`failed` after its last retry, or `stale`), the dependent gets a `skipped` row
  for that slot with reason `after <entry> ended <status>`. That row is a record, not an alert:
  `data_job.failed` already fired for the upstream. The record passes down the chain with the
  same reason. A dependent's retries and `jobs once` work as for any entry, its slots taken
  from the chain's first entry; `catch_up` goes on that first entry, and each slot it catches
  up runs the chain. A chain is checked at load: the named entry must exist in the
  same file, and a cycle refuses the schedule (exit 2).
- **Per-unit outcomes.** `JobRun` gains `outcome(key, outcome, detail=None, *, item_id=None)`.
  It writes a `run_item_outcomes` row for the attempt: `item_id` when the unit is a corpus item,
  else null, with `detail.key` set to `key` (for example a day, `2026-12-24`). `outcome` is the
  job's own word (`loaded`, `refused`, `empty`), at most 64 characters. `jobs list --json` gains
  `outcomes` (counts by outcome), and a new `jobs outcomes --run-id ID` lists one attempt's rows.
  No schema change: `item_id` is already nullable and `detail` is JSONB.
- **A narrower worker role.** A new role `jobs_rw` gets `SELECT, INSERT, UPDATE` on
  `corpus.ingestion_runs` and `SELECT, INSERT` on `corpus.run_item_outcomes`, with `CONNECT` on
  the database and `USAGE` on the schema, and nothing else in `corpus`. Given `PODCAST_DATABASE_JOBS_RW_URL`, the worker writes its run records through
  `jobs_rw`. It then opens `pipeline_rw` only when an installed `DataJob` declares
  `writes_corpus=True`, and refuses at start (exit 2) when one does and no `pipeline_rw` URL is
  set. Without `PODCAST_DATABASE_JOBS_RW_URL`, nothing changes. A job's own tables stay on the
  plane engines (§7, "Engines the worker opens").

**Non-goals of phase 1a+:**
- Catch-up for the server's `scheduled_jobs:`. It stays a report.
- Catch-up past `N` slots, or of slots before the first start.
- Fan-in: an entry runs after one entry, not after several.
- A chain across two schedule files or two workers.
- A dependent that runs when its upstream failed. It is recorded as skipped, never run.
- Row-level security for `jobs_rw`. Grants are per table, so `jobs_rw` can update a pipeline
  run's row in `ingestion_runs`; the worker's own code only writes rows with `job_kind` set.
  Holding that in the database needs policies for every role reading the table (`pipeline_rw`,
  `corpus_ro`, `monitor`), and a role left out would read nothing, silently. That is left for a
  later revision, decided with the database owner. The cheaper route, where that decision starts:
  a `BEFORE UPDATE` trigger that refuses `jobs_rw` on a row with `job_kind IS NULL`, which holds it
  in the database with no policy per reader role.
- A schema change. corpus_0044 is the last one this work needs.

**Amendment, phase 1a++ (2026-12-30, built).** Changes to the worker, from an extension
owner's review. None needs a schema change.

- **Two workers on one database.** Each worker has an id (`host:pid:random`), written into each
  attempt's `summary.worker` at the claim and into the heartbeat file. Every heartbeat (30 s) stamps
  the database's time on each attempt the worker is running, as `summary.beat_at`; a `jobs once`
  stamps its attempt the same way. The sweep closes a `running` attempt only when its last beat
  (else its claim) is older than five beats (150 s), by the database's clock, and never one this
  worker is running. A second worker started on the same schedule leaves the first one's live
  attempts alone. The sweep runs at start and again at every beat, and the whole beat is guarded,
  so a failed beat is tried again at the next. An attempt left by a worker that died less than
  150 s before this one started is closed, and its slot run again, at the first beat past that,
  not at start.
- **A stalled beat under a live job.** A worker whose beats stop for more than 150 s while its
  job runs (a long pause, a hung write) has that attempt closed `stale` by another worker, which
  runs the slot again. The first job's `end_attempt` then returns false: its result is dropped,
  its dependents are recorded `skipped`, and the job may still be running beside the rerun. A data
  job must stay idempotent.
- **An interrupted slot runs once more.** After a sweep, an enabled entry whose newest slot's
  newest attempt ended `stale` runs that slot as its next attempt, with `summary.trigger =
  "rerun"`. Only the newest slot; an older one is not run again. A dependent goes through its
  upstream: when the upstream reruns, it hands on, and a dependent whose newest attempt is `stale`
  or the `skipped` record of an upstream that ended `failed` or `stale` runs as its next attempt.
  A dependent that succeeded for the slot, or that the job itself skipped, is not run again. A
  rerun does not check the job's `max_attempts`. A dependent the dead worker never reached (its
  upstream ended `succeeded`, or the job skipped it, and the dependent has no row, a `stale` one
  or the `skipped` record of an upstream's end) runs too, for its root's newest slot, unless an
  entry it runs after is planned for the same slot.
- **The plane engines open at start.** The worker opens and checks the plane engines
  (`init_engines`, as described in "Engines the worker opens" above) before the sweep, and exits 2
  when the plane is not configured, not reachable or not at head, as for `pipeline_rw`.
- **A failed job's stored error is redacted.** Before it is stored, the message has each URL's
  credentials (up to the last `@` before the host), query values and fragment parameter values
  replaced (scheme, host, path, query keys and an anchor fragment are kept), and the token
  patterns of `redact_for_log` (bearer and basic tokens, API keys, `password=`, `secret=`). A URL
  runs to whitespace, `"`, `<` or `>`, so a parenthesis or quote inside a password or a value is
  redacted with it. Not redacted: a secret in a URL's path, a password holding an unencoded
  space, `"`, `<`, `>`, `/`, `?` or `#`, a `token=` outside a URL, and a cloud access key id such
  as `AKIA…`.
- **One stop rule.** On SIGTERM or SIGINT, `jobs run` returns only after every attempt in flight
  has ended, whatever started it: the scheduler, the start's catch-up, a rerun, a retry's timer
  or a hand-on. Before, the catch-up and retry threads were daemons and were cut off at exit
  while a scheduled job ran to its end.
- **Logging options.** Every `jobs` command takes `--log-level`, `--log-file` and `--json-logs`,
  applied before it runs.

- **Every slot ends with a row.** A slot the schedule should have run and no worker did is
  recorded `missed` (corpus_0049, a status only a job row with an `end_reason` can have), for
  every entry in its chain, with one `pipeline_run.skipped` event per row naming it. It is its
  own status, not a reason on `skipped`, because a job's skip hands on to its dependents and a
  missed slot must not. The worker writes it for slots that came while it was down (or lie
  beyond `catch_up`), an interrupted slot behind a newer one, the dependents of a retry lost
  with its process, a fire the scheduler refused while the chain ran or coalesced into a later
  one, and a misfire. Each entry's rows are one statement, and there is no cap: 10,000 slots of
  two entries took 0.63 s at start. A missed row goes only to a slot with no row, as its first
  attempt, and only once the slot is older than `stale_after_s`, so it never takes a slot
  another worker runs, retries or is still claiming. An entry enabled again, or one whose cron
  changed, counts from that start (the worker's state file keeps each entry's cron and enabled
  state), so a disabled period gets no rows.

**Non-goals of phase 1a++:** a lease that hands a live worker's attempt to another, or that
stops a job whose attempt another worker closed; running again a retry lost with its process; a
slot older than an entry's newest. The last two are recorded `missed`, not run.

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
- **How a text mention reaches the place.** A place has no join scope, so the same-scope rule of
  ADR-186 joins nothing to it. Two other rules apply:
  - The entity's written id comes from the place's primary name, by the id function the KG uses for
    an object node. ADR-187 says an identical written id is one entity across every scope, so a text
    item that spells the primary name exactly, for example "Mariana Trench", links to the place
    node.
  - A spelling variant, an alias or a differently written name joins the place only through
    ADR-187's reviewed lists (`groups`). No automatic join exists for it, and this RFC adds none.
- A place's `join_scope` is empty. The R8 test therefore checks an exact-name mention only.
- A grid cell has no primary name and is never a mention target. Named places that share a primary
  name share one entity, linked to each of their items (open question 11). An event derived from a
  dataset whose `show` is `no` or `to_verify` gets no item, entity or search card (open question 10).

Search and reads:

- The type declares `search: True` for place and event and `False` for observation. The search
  indexer builds a short card (title, aliases, type fields) for a searchable data item and nothing
  for a value.
- The entity readers take every type (ADR-185 decision 4), so a place is found by name through them
  with default reads unchanged. This is the search R8 tests in phase 1. An item search finds a place
  when it asks for the type, which needs the type filter of R11 (phase 2). Open question 3 records
  both.

### 9. Area and time reads (R9)

The platform adds `podcast_scraper/data_reads.py` with three reads over a type's values table, which
the type describes in a `DataTable` descriptor (table, item, place, variable and day columns, value
columns, the unit column and `is_current`). At file grain one day is one item, so the type's table
carries `variable` and the day beside `item_id`; a series across days then needs one index and no
join to `content_items`.

| Shape | Read | Expected size |
| --- | --- | --- |
| a | one place's 365-day series for one variable | 365 rows, one in each of 365 items |
| b | one day for all places for one variable | about 2,000 rows, all in one item |
| c | a 30 x 30 degree box (about 36 5-degree cells) for 30 days | about 1,080 rows |

The test seeds one variable over 365 days and 2,028 cells (about 740,000 value rows) on the dev
database. The type's module declares the indexes: (variable, place, day) for a and c, and
(variable, day, place) for b, each restricted to current rows (`is_current`).

**The box rule.** A box selects the cells whose south-west corner satisfies
`min <= corner < max` on each axis: minimum inclusive, maximum exclusive. A 30 x 30 degree box
aligned to the grid selects exactly 36 cells, and two boxes that share an edge select no cell twice.
This pairs with the id scheme: the code of a `grid5` place (for example `+10-030`) is a function of
its south-west corner, and the place table stores the corner as two columns for the read. A named
area has no corner, so a box read does not select it before R10.

**Roles.** The data reads and the run-record reads use the `corpus_ro` role. A route an extension
mounts on the app plane reads through the same role, never `pipeline_rw`. Only the worker (§7) and
the ingest path hold `pipeline_rw`. Grants need no change in a migration: the deployment's grant step
runs after every migrate and covers each corpus table, including a module's (ADR-184 decision 3). The
deployment adds one thing, the `pipeline_rw` URL for the worker process.

**How it is measured.** A test under `tests/integration/` seeds the 740,000 rows on the dev engine
(`docker --context dev`), runs each shape 20 times, records p50, p95 and maximum, and checks with
`EXPLAIN` that each uses its index. The gate is 200 ms for each shape at the maximum of 20 runs. **No
measurement exists yet: 200 ms is a target.** If a shape misses, the result and the plan go into this
RFC before the phase is accepted.

### 10. Later phases

R10 (geometry) and R11 (the type filter for data types) are a later phase (Rollout). R12 is not
later: `datasets` carries its columns from the first migration (§4).

**R11 and the listing flag.** A type declares `listed_in_reads`, default false for a data type. A
read that takes a type filter returns a type's items only when the type is listed, even when the
filter names it. A deployment that mounts public catalog routes keeps data items out of them by
leaving the flag false, and a deployment whose pages need the items sets it true. The flag is read
by the shared item reads, not by the entity readers (ADR-185), which take every type.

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
8. **One item per dataset, variable, place and day (cell grain).**
   - **Pros:** every value is an item with its own id and evidence row.
   - **Cons:** about 740,000 rows a year per variable in `content_items`, with its indexes including
     the trigram index on `title`; each cell needs its own evidence row.
   - **Why rejected:** file grain was chosen: one item per file, with the values as
     rows of the type's table. Open question 1 keeps the measurement that would reopen it.
9. **Redistribution columns and an export refusal on `datasets`.**
   - **Pros:** the platform could enforce a provider's redistribution terms.
   - **Cons:** it builds an export the downstream data consumer does not have.
   - **Why rejected:** the downstream data consumer redistributes no provider data. R12 is a licence, a credit line
     and a `show` field that govern display.

## Testing strategy

| Requirement | Test | Layer |
| --- | --- | --- |
| R1 | a fixture data type ingests an item with no body and reads it back; the byte-identical podcast gate stays green | integration |
| R2 | a fixture transport returns a record and a file; the dispatcher runs the data path; `run_text_source` is not called | unit |
| R3 | a profile `[ingest, validate, derive]` runs three stages and records no enrichment stage; a record that fails `validate` leaves an `unusable` item, keeps its evidence and artefact, skips `derive` and records a `validation_failed` outcome | unit, integration |
| R4 | a fixture item passes the five reader tasks (cite, re-fetch, verify, product state, trace) | integration |
| R5 | the stored file's SHA-256 equals the artefact row; deleting rendered outputs keeps the raw artefact; a mismatched checksum is refused | integration |
| R6 | a final record supersedes a preliminary one; both evidence rows, both sets of value rows and the raw file remain; only the final rows are current; a second successor of one evidence row is refused; the item id is unchanged | integration |
| R7 | a scheduled fixture job runs in the worker; a forced failure and a retry leave two readable `ingestion_runs` rows with distinct `natural_id`s; a row left `running` by a killed worker becomes `stale`, and the next slot's attempt is a fresh row (phase 1a starts none for the interrupted slot) | integration |
| R8 | a place ingests with one linked entity; a text item spelling its primary name exactly links to that entity; a value is not in search | integration |
| R9 | the measurement in §9; the data reads and run-record reads run under `corpus_ro` | integration, dev engine |
| R12 | a read of a `no` or `to_verify` dataset is refused; a `conditional` one is flagged; the credit line equals `datasets.credit_text`; a derived item with a refused input is refused | integration |

## Rollout

Every step is expand-only and a release of its own, with no flag day (ADR-172 decision 6).

- **Phase 0, prerequisite:** build ADR-184 decision 2, so a `DbModule` can name the `corpus` schema.
  Phases 1b to 2 wait for it; phase 1a does not.
- **Phase 1a (R7):** `Extension.data_jobs`, the worker process and the run records (engines: §7). It
  needs neither phase 0 nor the data tables, so it ships first or beside phase 1b. It also closes the gap that
  today keeps a scheduled extension job out of the public app-only process (Problem statement).
- **Phase 1b (R1, R2, R3):** `DataSpec`, `DataItem`, `list_data`, the data entry point, the four
  stages and a fixture data type. It needs the grain measurement of open question 1.
- **Phase 1c (R4, R5, R6, R12):** the `datasets` (with the R12 columns), `artefacts`,
  `dataset_evidence` and `dataset_evidence_inputs` tables as a corpus schema revision (ADR-184), the
  supersession rule and the `show` check, applied to the 1d reads and to the cite read.
- **Phase 1d (R8, R9):** the place and event entity link, the searchable flag, `data_reads.py` and the
  measurement. Phase 1 is accepted when the §9 numbers are measured and met.
- **Phase 2 (R10, R11):** geometry on places; the type filter and `listed_in_reads` for data types in
  catalog and API reads; `artefact_inputs` for composite credits.

**Deploy note: grants.** A deployment gives each process only these:

- the worker: the `pipeline_rw` URL (`PODCAST_DATABASE_PIPELINE_RW_URL`) and the plane's database
  URL (`PODCAST_DATABASE_URL`, with `PODCAST_DB_PLANE`), for the extension's own tables (§7);
- an app-only process serving data reads: the `corpus_ro` URL (`PODCAST_DATABASE_CORPUS_RO_URL`);
- an extension's app-plane route: `corpus_ro`, and the plane's engines it already has;
- no change in a migration: the deployment's grant step runs after each migrate (ADR-184
  decision 3).

**Rollback.** Each phase adds tables and fields no existing reader uses. The previous release runs on
the migrated database (ADR-172 decision 5). A phase with a defect is held back as a release; no data
needs restoring.

**Success criteria:**

1. Every acceptance test in the Goals table passes in CI.
2. The podcast and news byte-identical gates pass unchanged.
3. The three R9 shapes are measured on the dev database and each meets 200 ms, or the RFC records the
   measured numbers and a revised target.

## Open questions

Each question says what would decide it. Twelve questions are numbered; five are open (1, 2, 5, 6,
9) and seven are decided (3, 4, 7, 8, 10, 11, 12). The decided ones stay listed so the numbers other
sections cite keep meaning.

1. **Item grain: measurement.** File grain is the proposal: one item per dataset,
   variable and day, with the cell values as rows of the type's table (about 365 items and 740,000
   value rows a year per variable, §9). The platform cannot confirm that this is cheaper than one
   item per cell and day. Before phase 1b, measure both grains on the dev engine: write time for a
   year of one variable, the size of the table and its indexes (for cell grain, the trigram index on
   `title`, `schema.py:611-615`), and the three R9 shapes, with a throwaway script, because
   `data_reads.py` is built in phase 1d. File grain stands if it meets 200 ms on
   all three shapes; if it does not, the maintainers and the downstream data consumer reopen the grain with the numbers.
2. **Entity type.** `object` needs no schema change. A new `place` and `event` entity type needs a
   change to `_ENTITY_TYPES` and to the ontology. This RFC proposes `object`.
3. **Search of a place. Resolved:** both. The entity search finds a place in phase 1; the item search
   finds it by type with R11 in phase 2.
4. **Retries. Resolved:** one `ingestion_runs` row per attempt (§7).
5. **The worker.** Its command name is open. The maintainers decide it. `JobRun` carries no `app`
   (§7).
6. **Retention classes.** Are `keep`, `rederivable` and `transient` enough for a first release? A
   first real use of the sweep would decide it. It also decides whether to prune superseded value
   rows (§6) after a stated time, since each superseded day doubles its rows.
7. **Credit and DOI. Resolved:** R12's dataset record extends `datasets`, with the columns in §4, in
   phase 1c.
8. **Box rule. Resolved:** the south-west corner, minimum inclusive and maximum exclusive (§9).
9. **Volume figures.** 2,028 cells x 365 days = 740,220 value rows a year per variable; this RFC uses
   about 740,000. The number of cells in a day's file, measured on the real file, and a count of the
   seeded rows replace it.
10. **A derived item from a refused dataset. Decided:** an event derived from a `no` or `to_verify`
    dataset gets no item, no entity and no search card. The `derive` stage enforces this at write
    time. When `show` changes, the affected derived items are rebuilt: set `withheld` when it
    becomes `no` or `to_verify`, derived again when it becomes `yes`. An event from a `conditional`
    dataset is shown and flagged.
11. **Two places with one name. Decided:** a grid cell has no primary name and is never a mention
    target. Named places that share a primary name share one entity. The entity to item link may be
    one to many, because an entity holds one appearance for each item that names it (ADR-185
    decision 2). The downstream data consumer tells such places apart in its own catalogue. A
    qualified id is rejected, because it would stop a text mention matching the entity and so empty
    R8's mention clause.
12. **The worker without routes. Decided: the worker runs `data_jobs` only.**
    `SchedulerService(corpus_root, operator_yaml, spawn)` takes no app
    (`server/scheduler.py:277`). A spike started it in a process with no FastAPI app and a spawn of
    its own, and on the next minute it fired a job of an extension's kind with `app=None`. Only the
    server's spawn callback is bound to an app (`make_app_spawn_callback`,
    `server/scheduler.py:590`): it needs the app's event loop for the platform's pipeline and
    enrichment kinds. An existing `JobRunner` (`extensions.py:71`) receives the app and may read
    `app.state`, so `job_kinds` stay in the app process. A `DataJob` takes a `JobRun` and no app
    (§7), so the worker needs no app and no fallback such as a CLI on cron.

## Not covered

- **Not measured:** every R9 number is a target. No row of this design has run on a database. The
  cost of keeping superseded value rows (§6) and the choice of file grain (open question 1) are not
  measured either.
- **Spike only:** the scheduler without an app (open question 12) was shown by a throwaway script,
  not a test. Phase 1a's R7 test is what proves the worker.
- **Not designed:** geometry and point-in-polygon (R10); the type filter and `listed_in_reads` for
  data types in catalog and API reads beyond what §10 states (R11); the player and viewer cards for
  data items; MCP tools over data; a retention sweep's schedule.
- **Not built:** every item in this RFC. The design cites what exists today; the prerequisite
  (ADR-184 decision 2) is not built.
- **Not verified:** that 200 ms holds on production hardware; that the retry design survives a worker
  restart mid-run; that the KG's object-node id function can be called from the ingest stage (§8);
  that the deployment's grant step covers a module's corpus tables, which ADR-184 decision 3 states
  and this RFC has not tested; that the `unusable` flag, defined for podcast and news items, means
  the same for a data item (§3).

## Revision notes

This revision changed the design on the points below. Each row states the change as it stands and where it is.

| # | Design fact | Where |
| --- | --- | --- |
| 1 | R12 is a licence, a credit line and a `show` field on `datasets`, delivered in phase 1c; the platform redistributes and exports nothing | Goals R12; §4 "The R12 columns"; §10; Rollout phase 1c; Non-goals; Alternatives 9 |
| 2 | An observation item is one dataset, variable and day; evidence inputs carry a place; the volume is 740,220 rows a year per variable | Use cases; §1; §4; §6; §9; open questions 1 and 9 |
| 3 | Each natural key has a stated text form; title, slug and natural id are minted by the platform | §1 (the table); §6 |
| 4 | Superseded value rows are kept; `supersedes_id` is unique | §6; Testing strategy R6 |
| 5 | `datasets` is unique on provider and dataset id; the version is on the evidence row | §4 |
| 6 | A text mention reaches a place by an identical written id; variants need ADR-187's reviewed lists | §8; Goals R8; open questions 10 and 11 |
| 7 | Data reads, run-record reads and an extension's app-plane route use `corpus_ro` | Constraints; §9 "Roles" |
| 8 | A run's natural id includes the attempt; `JobRun` has no `app`; a retry after a restart is a fresh attempt | §7; open questions 4 and 5 |
| 9 | The worker, data jobs and run records are phase 1a, ahead of the entry point | Rollout |
| 10 | A per-type flag decides whether item reads list the type | §1; §10; Goals R11 |
| 11 | An artefact has a URI; a rendered artefact lists its inputs in phase 2 | §2; §5; Rollout phase 2 |
| 12 | `unit` is in the type's table; `climatology` is on the evidence row | §4, after the R4 table |
| 13 | The box rule is the south-west corner, minimum inclusive and maximum exclusive | §9 "The box rule"; open question 8 |
| 14 | A failed `validate` marks the item `unusable`, keeps its evidence and records a `validation_failed` outcome | §3 "If `validate` fails" |
| 15 | Only an operator path writes `licence`, `licence_url`, `show` and `show_basis`; a dataset with no operator record stays `to_verify` | §2; §4 "Who sets the R12 fields" |
| 16 | The phase-1a worker opens `pipeline_rw` and the plane engines | §7 "Engines the worker opens"; open question 12 |
| 17 | The deployment's grants are listed; superseded value rows about double the volume and may be pruned | Rollout "Deploy note: grants"; §6; open question 6 |
| 18 | Keys refuse empty components and reserved characters; `validate` can flag single value rows | §6; §3 |
| 19 | A derived event from a refused dataset gets no item; places sharing a name share one entity | open questions 10 and 11 |
| 20 | Phase 1a as built: `DataJob` with `max_attempts` and `backoff_s`; a slot and run id in `JobRun`; the worker's own schedule; job rows marked by `job_kind` (corpus_0040) and left out by pipeline readers | §7 "Amendment, phase 1a as built" |
| 21 | Phase 1a+: an entry's `catch_up` runs missed slots, `after` runs one entry after another, `JobRun.outcome` writes per-unit outcomes, and a `jobs_rw` role holds the run records | §7 "Amendment, phase 1a+" |
