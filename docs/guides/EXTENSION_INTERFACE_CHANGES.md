# Extension interface changes

This page lists every change to the interface an extension builds on, newest first, and says what
may change between two commits on `main`. Read it before you move your extension's pin to a newer
commit. The interface is the `Extension` dataclass and its types in
`src/podcast_scraper/extensions.py`, and `ContentType` in `src/podcast_scraper/content_types.py`.

## What may change between commits

- **No interface version.** The `Extension` dataclass has no API version and the loader checks none.
  `version_info` only reports your extension's version on `GET /api/version`. Pin a commit hash:
  the last release tag, `v2.6.1`, predates the interface.
- **Fields are added, not removed.** From the first installed-extension commit (2026-11-03) to the
  newest change below, no change to `extensions.py` or `content_types.py` removed or renamed a
  field, a type or a function. One changed a type: on 2026-11-28 the return type of
  `ContentType.fetch_body` widened from `SourceItem | None` to `FetchedBody`, which also allows
  `NotFetched`. A hook that returns a `SourceItem` or `None` still works. This is the record so
  far, not a promise.
- **A default can mean "refused".** Each field added after a type was first published has a
  default, so an extension written against an older commit loads. Loading is not the whole check.
  `ContentType.keeps_versions` defaults to `None`, and the corpus writer refuses the documents of
  a type that leaves it `None`, at the first write, not at load. The changes below mark each such
  requirement **Required**.
- **Names outside these two files also change.** On 2026-12-25 `DOCUMENT_VERSIONS` was removed from
  `podcast_scraper.db.corpus_writer`. Search your extension for every `podcast_scraper` import, not
  only those from `extensions` and `content_types`.
- **Database schemas move forward.** A newer commit can add corpus, kernel and shared revisions. Your
  module's tables are not touched by them; see
  [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md).

Not covered by this page: changes to modules an extension imports beyond the two above, such as
`podcast_scraper.stage_hooks`, `podcast_scraper.read_hooks` and the Alembic helper
`podcast_scraper.db.migrations._env`. Diff them between your two pins, as in step 1 of
[Upgrade an extension to a newer platform commit](UPGRADING_AN_EXTENSION.md).

## Changes

Dates are the commit dates on `main`.

### 2027-01-01

- **A module brings a vertical: its data as files, its readers as code**
  ([RFC-148](../rfc/RFC-148-typed-things-and-stored-links.md),
  [ontology design](../architecture/corpus/ontology-design.md#where-the-ontology-lives)). Six new fields on
  `Extension`, all empty by default:
  - `ontology`: files of ontology modules (entity types, relationship types, questions), each name with
    the module's prefix (`security.technique`);
  - `mappings`: files of mappings, one mapping for each of its readers;
  - `sources`: files of sources, in the form of a deployment's own list;
  - `reference_lists`: lists of a form the platform can check, by name;
  - `settings`: files of settings a person may change;
  - `dataset_readers`: the readers of its sources' file formats, by a short name.

  The five kinds of data are loaded into the database, which is what the platform reads; no type is
  declared in code. `podcast_scraper.modules.security` is an example: it also brings a content type
  through `content_types`, which is no longer a built-in of the platform. The corpus schema gains 28
  tables and `entities.entity_type` (`db upgrade`). A dataset shows nothing until an operator sets it:
  `podcast_scraper knowledge show <name> yes --by <who>`.
- **The kinds of source are an open list.** `ContentType.source_kind` was checked against a fixed list in
  the platform (`SOURCE_KINDS`, removed). A module that brings a content type now declares the kind of its
  sources in its ontology file, under `source_kinds` (name, label, definition); the platform declares
  `podcast` and `news`. A type whose kind nobody declares is refused when the types are registered, not
  when the type is built. An extension whose type used `social`, `advisory` or `report` declares that kind.
  A content type is code that an installed module brings, so its kind is checked against the ontology
  files of the installed modules: the module that brings the type brings the kind. The database holds the
  kinds with the rest of the ontology, and registering the types never waits for it. A module's ontology
  file that cannot be read leaves out that module's types, with an error in the log, and no other type.
- **A module declares the properties of its types** (ontology design,
  [where the ontology lives](../architecture/corpus/ontology-design.md#where-the-ontology-lives)). A new
  list in a module's ontology file, `properties`: the type each is of (`security.group`, or `security.*` for
  all of the module's), its name, the words for it, the kind of its value and a definition. The core declares
  eighteen for any type. `GET /api/knowledge/types` gives each type's properties, and Studio shows an
  entity's and a relationship's properties by them: its own list of 22 property names is gone. An event's
  page (`GET /api/attacks/one`) has a new part, `stated`: every relationship of the event that no other part
  reads, in the type's own words. A property that no type declares is kept, not shown, and counted in the
  load's report (`undeclared`); a value that is not of its property's kind is kept and counted too (`unfit`).
  `role: event_day` on a property says that an event of the type is dated by it. One more table, `ontology_properties`.
- **A module declares how its types are drawn, and brings the icons.** A new list in a module's ontology
  file, `looks`: for an entity type a colour, a border, a shape, a size and an icon; or, for all of a
  vertical's types, the icon of the entities whose id begins with a given text. An icon is a PNG or SVG file
  beside the module's file and says its form (`whole`, `lines` or `on_disc`). It is stored with the ontology
  (`ontology_looks`), and a module's hash covers its icons. `GET /api/knowledge/types` gives each type's
  `look` and the `looks_by_id`; `GET /api/knowledge/icons/<id>` gives an icon's file. Studio's table of 18
  module types and its icon folders are gone: the icons moved into the modules that own them, with their
  licences. An icon is named by its file only (a module that writes `icon_data` itself is refused), a look
  by the beginning of an id begins with `object:<catalogue>:`, and an icon says whose it is (`icon_credit`),
  which Studio shows with the entity.
- **A module says what makes two entries of a kind one, and which pairs it knows.** Two new things in a
  module's ontology file. `same_by_reading` on an entity type: the rule a checker of proposed joins is given
  for that kind (kinds of one family state one rule; none means the kind is never checked). `known_pairs`:
  pairs of ids the module knows to be `same` or `apart`, with why, which the joining rules read. The checker
  itself is the platform's and names no vertical: `knowledge same check --config <file>` asks the configured
  summary provider and keeps the answers (`entity_same_checks`). The joining rules are `reference-joins/2`: a
  name that any dataset uses twice joins nothing.
- **A stylesheet entry of Studio's graph may say when its rules change.** `GraphStylesheetEntry.version()`
  is optional: a number read reactively. When it changes, the canvas builds its stylesheet again for what is
  drawn. For rules that depend on what arrives after the graph is drawn, as the looks of catalogued types do.
- **A module's relationships are in the graph with no graph code**
  ([ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md), decision 10). The
  graph engine has one reference layer, the preset `slice.reference`: a catalogued entity with what
  datasets state of it, as a `graph-slice/1`. Its edge types are the ontology's relationship types, so a
  relationship type that a module declares in its ontology file is served, and is listed in
  `GET /api/graph/reference/catalogue` (an admin's, as the preset is), when that module is loaded. With
  `with=derived` the layer also gives what the rule *exposure* derives for an event, as edges of the class
  `derived`. `GET /api/knowledge/entity` is
  removed; Studio reads the preset.
- **Studio: a module adds a main tab, and a view inside a tab.** Two new points in
  `web/workbench/src/extensions`: `mainTabs` (a tab after Graph, with `adminOnly` for a page whose routes
  ask for an admin) and `tabViews` (a view inside a tab that hosts views, named by the tab's id). The Risks
  tab is registered through the first; its views, among them the asset inventory's, through the second. A
  view emits `go-view` with another view's id to have the page open it, and `go-graph` with a node id.
- Studio's `graphTypeTraits.chrome` takes an optional `icon`, the address of an image shown in the
  panels in place of the type's letter. Its optional `iconOf(nodeId)` gives one node its own, before
  the type's.

- **A catalogued item's text can be read in Studio.** One new field on `ContentType`:
  `shows_text: bool = False`. A stored document is not permission to serve it
  ([ADR-179](../adr/ADR-179-article-text-extracted-never-served.md)): only a type that sets it has
  its text shown, in pages, by `GET /api/corpus/items/document`, with the transcript route's viewer
  rule (an item in review is an admin's alone). News is never read there. Without it the item still
  opens, with its entities and, for a type with `serves_gi`, its insights without their quotes.

  A hit of a written type now carries `metadata_relative_path` (for a catalogued type) and
  `passage`, the best-matching paragraph, so it opens there. The index holds the first 400
  paragraphs of each document kind, so a longer document is found, and opened at a passage, by
  those alone.

- **A content type can be shown in Studio**
  ([RFC-146](../rfc/RFC-146-identity-from-several-feeders.md), W1, W2 and W4). Two new fields on
  `ContentType`, both with defaults, so nothing changes for a type that sets neither:
  - `catalogued: bool = False`. `True` lists the type's items in Studio: the artifact listing and
    graph, "load more" on a node, the Library (one source per type) and the digest. It does not
    add them to the Player's catalog, and a type outside that catalog still needs `entity_items`
    to be read by the entity readers.
  - `label: str = ""`. The type's plural name on screen (`Memos`); derived from `name` when empty.

  ```python
  ContentType(
      name="memo",
      # ... the fields a written type already declares ...
      card_kind="memo",  # what one item is called in the graph
      catalogued=True,
      label="Memos",
  )
  ```

  What Studio needs of a catalogued type's items:
  - A metadata path (`type_attrs.metadata_relative_path`): an item without one is listed nowhere,
    and coverage counts it as not listed.
  - Audio, a transcript, a feed and artwork are not needed. Another type's artwork is not shown.
  - To be offered in the search Type filter, an `index_spec` with `searchable=True` and a `part`,
    whether or not the type is catalogued.

  Coverage counts every type the corpus holds, catalogued or not, and expects KG and insights only
  of a type whose `stage_profile` runs them.

  The artifact listing names at most the newest 2,000 items of each such type and says so in
  `hints`; an older item is still read by its path.

  An item of another type imported by `db import-corpus` now has `has_gi` and `has_kg` set from its
  rows. **Items imported before this change keep both `false` until imported again.**

- **The identifiers an organisation node states are now stored and join**
  ([RFC-146](../rfc/RFC-146-identity-from-several-feeders.md), I4). No signature changes. For a
  content type's identifiers to count:
  - State them in `kg_extend`, on an `Organization` node with an `org:` id, as
    `properties.identifiers`: a list of `{"scheme": "...", "value": "..."}` with no other key,
    both non-empty strings, a scheme of at most 128 bytes and a value of at most 1,024. A node the
    extraction already made can be given them. Persons' identifiers are not read.
  - State an identifier only of the organisation the node names, never a parent's on a unit.
  - Write each value the same way everywhere: nothing is normalised, so `0001` and `1`, or `CIK`
    and `cik`, are different identifiers.
  - Two written ids with one `(scheme, value)` are joined by the next identity build, unless a
    keep-apart, a list, a served canonical or a second value of a scheme stands against it.
  - An entry holding a NUL is dropped, from the node's properties too.
  - An item imported before this change states nothing until it is imported again.
  - The corpus schema gains `entity_identifier_claims` and `entity_identifiers.build_id`
    (`db upgrade`).

- The identity build now applies what `Extension.identity_evidence` states
  ([RFC-146](../rfc/RFC-146-identity-from-several-feeders.md)). No signature changes. What a
  producer should expect:
  - An `identifier` or `reviewed` group joins. An `alias` group is reported as a proposal and joins
    nothing, with or without `alias_rule`.
  - A join or a keep-apart that would move or split a served cluster is held and reported.
  - A group, pair or `alias_rule` holding a NUL or a lone surrogate is dropped (`unstorable_text`).
  - A keep-apart two ids still meet past, or one against the platform's lists or ledger, is dropped
    and reported. So is a group that contradicts one of those, and both entries when two extensions
    contradict each other.
  - Once a build took evidence from your extension, a build where it states nothing is refused
    (`evidence_lost`), an uninstalled package included, until an operator withdraws it.
- The hook is now called by every identity build from rows, outside any database transaction and
  with the build's leases held, so keep it short. A hook that raises fails the build.
- The identity evidence document (version 1, `podcast_scraper.identity.evidence`) changed before any
  build applied it:
  - A keep-apart pair's `source` is `reviewed` or `declared`, a new value. `identifier` and `alias`
    are no longer pair sources; a pair that names one is dropped (`unknown_source`).
  - A `reviewed` pair requires `reviewer` and `reviewed_at`; without them it is dropped. Send
    `declared` for a pair no named person decided.
  - A `declared` pair loses to a `reviewed` group holding both ids and is dropped
    (`contradicts_reviewed`); a `reviewed` pair drops any group holding both.
  - An unknown top-level key no longer refuses the document: it is dropped and reported with its
    `key`.
  - `SOURCES` is replaced by `GROUP_SOURCES` and `APART_SOURCES`.

### 2026-12-28

- `Extension.identity_evidence`, with the type `IdentityEvidenceHook`, the functions
  `has_identity_evidence()` and `collect_identity_evidence()` and the error
  `IdentityEvidenceFailed`: an extension states which organisation ids are one, and which are not
  ([RFC-146](../rfc/RFC-146-identity-from-several-feeders.md)). The document's schema, version 1,
  is in `podcast_scraper.identity.evidence`. So far the platform collects and validates it; no
  identity build applies it yet. Without the field nothing changes.
- An installed extension whose entry point fails to load raises the same exception as before, now
  logged and annotated with the entry point's name.
- `DatasetSpec(refresh=False)`: set it to `True` and the `knowledge` data job keeps the dataset up to date.
  `Reader(discover=None)`: a function that returns the datasets a publisher has put out by now. See
  [Public knowledge sources](PUBLIC_KNOWLEDGE_SOURCES.md).
- `DataJob(writes_corpus=False)`: set it to `True` when your job writes corpus rows through
  `pipeline_rw`. A worker given `PODCAST_DATABASE_JOBS_RW_URL` opens `pipeline_rw` only for such
  a job; any other job that asks for it gets `DatabaseNotConfigured`. A worker without that URL
  is unchanged, so set it now if your job writes the corpus.
- A `data_jobs:` entry may name `after: <entry>` in place of `cron`, to run for the same slot
  once that entry's slot ends. Its row's summary has `trigger: after` and `after`, the
  upstream attempt's id. An entry without it is unchanged.
- A `data_jobs:` entry takes `catch_up: N` (0 to 31, default 0): the worker runs the newest `N`
  slots it missed while down, at start. A job can tell them apart by nothing but `slot`; its
  row's summary has `trigger: catch_up`. Nothing changes for an entry without it.
- `JobRun.outcome(key, outcome, detail=None, *, item_id=None)`: a data job records each unit's
  outcome as a `run_item_outcomes` row. The field has a default, so a `JobRun` your tests build
  without it still constructs and records nothing.
- `JobSkipped(reason)` and `SKIP_REASON_MAX`: a data job raises `JobSkipped` to end its attempt
  `skipped` with a reason instead of succeeded or failed. It needs corpus revision
  `corpus_0044_job_skipped`, which adds `ingestion_runs.end_reason`. See
  [the data jobs worker](SERVER_GUIDE.md#data-jobs-worker-rfc-141-7).

### 2026-12-27

- `ContentType.gi_reads`: the document kinds the insight step reads for the type, in order. Default
  `None` reads the item's primary text, as before.
- `ContentType.gi_max_insights`: the type's own ceiling on insights per item. Default `None` keeps the
  pipeline's setting.
- `ContentType.attribution` is now read when a search hit of a written type is served.

### 2026-12-26

- `IndexSpec.part`: the type's own part of the search index build.

### 2026-12-25

- `Extension.data_jobs`, with the new types `DataJob` and `JobRun` and the function `data_jobs()`:
  jobs that run in a worker process, `python -m podcast_scraper.cli jobs run`, instead of the server. See
  [the data jobs worker](SERVER_GUIDE.md#data-jobs-worker-rfc-141-7).
- `ContentType.text_shape`, `document_kinds`, `keeps_versions`, `serves_gi`, `attribution` and
  `index_spec`, with the new type `IndexSpec`: a type declares its documents and how they are
  indexed ([ADR-190](../adr/ADR-190-a-content-type-declares-its-documents.md)).
- **Required** for a type whose items hold text documents: `text_shape`, `document_kinds` and
  `keeps_versions`. Without them the type loads, and the corpus writer refuses its documents:
  `content type 'memo' states no document version policy (ContentType.keeps_versions)`, or
  `content type 'memo' declares no 'body' documents (ContentType.document_kinds: [])`. The built-in
  podcast type declares `text_shape=TIMED`, `document_kinds=(TRANSCRIPT,)` and
  `keeps_versions=False`; the news type `WRITTEN`, `(ARTICLE,)` and `True`. All four names are in
  `podcast_scraper.content_types`.
- **Removed:** `podcast_scraper.db.corpus_writer.DOCUMENT_VERSIONS`. The type's own
  `keeps_versions` replaces it.
- `ContentType.entity_items_naming`: the type's items that name given entities, read from the
  database. A type with `entity_items` and without this hook cannot be read by entity id.

### 2026-12-12

- `ContentType.entity_items`: what the entity readers read for a type the catalog does not hold.

### 2026-12-11

- `ContentType.join_scope`, `group_weight` and `is_shown`: the type's join scope, its weight in
  groupings, and whether an item may be shown.

### 2026-12-10

- `ItemContext.source_url`.

### 2026-11-29

- `podcast_scraper.db.corpus_writer.DOCUMENT_VERSIONS`: each content type's document version
  policy, by type name. The writer refused the documents of a type the mapping did not name.

### 2026-11-28

- `ContentType.fetch_body` returns `FetchedBody`: a `SourceItem`, `None` (skipped) or the new type
  `NotFetched` (`reason`, `transient`), which says why no text came and whether a later run may
  succeed. Before, it returned `SourceItem | None`.
- `SourceItem.cursor`, and `Transport.cursor_key`, `max_items` and `report_listing`.

### 2026-11-19

- `ContentType.fetch_body`, `shape_metadata`, `kg_extend`, `restore_item`, `stage_skip_reason`
  and `also_listed`; `SourceItem.raw` and `raw_suffix`; `ItemContext.fields`.

### 2026-11-16

- `Extension.prompt_dirs`, `content_types`, `transports`, `corpus_scoreboard` and `config_model`,
  with the type `CorpusScoreboard` and the functions `corpus_scoreboards()` and
  `extension_config_models()`. The module `content_types.py` is first published, with
  `ContentType`, `StageProfile`, `SourceItem`, `Transport` and `ItemContext` ([ADR-177](../adr/ADR-177-content-types-and-transports-are-seams.md),
  [ADR-182](../adr/ADR-182-extension-owned-configuration.md)).

### 2026-11-09

- `Extension.pipeline_hooks` and `read_hooks`
  ([ADR-176](../adr/ADR-176-extension-seams-for-the-split.md)).
- `RouterMount.advertises`: the `/api/health` flags a router serves.

### 2026-11-08

- `Extension.corpus_migrations`: an extension's corpus migrations, numbered with the platform's
  ([ADR-174](../adr/ADR-174-extension-corpus-migrations.md)).

### 2026-11-06

- `Extension.database`, with the type `DbModule`: the extension's own tables and Alembic history
  ([ADR-172](../adr/ADR-172-module-migration-histories-and-readiness.md)).

### 2026-11-05

- `Extension.app_data_files` and `version_info`, with the function `extension_versions()`.

### 2026-11-03

- The first installed-extension interface: `Extension` with `name`, `routers`, `account_deleted`,
  `account_created`, `enrichment`, `groupings`, `share_cards`, `app_configured`, `server_started`,
  `job_kinds`, `cli_commands`, `engagement_series`, `oauth_providers` and `cache_stats`, loaded from
  the entry-point group `podcast_scraper.extensions`
  ([ADR-168](../adr/ADR-168-installed-extensions.md)).

## Related

- [Upgrade an extension to a newer platform commit](UPGRADING_AN_EXTENSION.md)
- [How extension jobs and tables fit the platform](EXTENSION_JOBS_AND_TABLES.md)
- [Add a content type](ADDING_A_CONTENT_TYPE.md)
