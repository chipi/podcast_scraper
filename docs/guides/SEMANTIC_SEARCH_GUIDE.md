# Corpus search (RFC-090 Hybrid over LanceDB)

Meaning-based retrieval over **transcript chunks**, **summary bullets** (and each episode's
title, description and short summary), and **Knowledge Graph** **Topic** / **Entity** nodes
(when `kg.json` is present) in a pipeline output directory.

**What a public install indexes.** The index builder in this repository
(`src/podcast_scraper/search/indexer.py`) writes `transcript`, `summary` (bullets),
`summary_short`, `episode_title`, `episode_description`, `kg_topic` and `kg_entity` rows.
**Insight** and **quote** rows come from grounded insights (GI), a stage that an installed
extension provides ([ADR-168](../adr/ADR-168-installed-extensions.md); public registers no
built-in stages, `builtin_stage_hooks.py`); the extension contributes them through the
`index_rows` stage hook. Without one, a corpus has no insight or quote rows, the insight tier
is empty, and everything below that mentions insights, quotes or `.gi.json` applies only
where an extension wrote them.

**Hybrid retrieval (RFC-090) is the single search path (v2.7+):** a two-tier index —
transcript segments + insights — with **BM25 + dense vector fused via RRF** over an
embedded **LanceDB** backend, plus **compound results** (a segment and its linked insight
merged, where insights exist). FAISS was retired in #995 (ADR-099); LanceDB is now the only index and there is
no fallback. See [Hybrid retrieval](#hybrid-retrieval-rfc-090) below. **Qdrant** and other
remote/platform-scale backends are no longer planned —
[RFC-070](../rfc/RFC-070-semantic-corpus-search-platform-future.md) was **Superseded** by
[RFC-090](../rfc/RFC-090-hybrid-retrieval.md) (LanceDB-first hybrid).

## Hybrid retrieval (RFC-090) {#hybrid-retrieval-rfc-090}

The single serving path. When a two-tier LanceDB index exists at
`<output_dir>/search/lance_index`, `GET /api/search` and `python -m podcast_scraper.cli search` route through the
two-tier **`RetrievalLayer`** (BM25 + dense vector → RRF, with compound dedup). When no
usable index is present, the caller reports `no_index` (FAISS was retired in #995; there is
no fallback).

- **Tiers:** Tier 1 = transcript **segments**, Tier 2 = **insights** (an extension's GI rows;
  empty on a public-only corpus), plus a full-coverage **aux** tier (`kg_entity` / `kg_topic` /
  `summary` / `summary_short` / `episode_title` / `episode_description`, and `quote` where an
  extension writes it). Compound results merge a segment and its linked insight when both match.
- **Translated episodes:** an episode translated into English also indexes its source-language
  title and description, each under its own vector id (`<item>#original`) and with a
  `matched_field` ending `_original`. A transcript hit on the source-language text (the source
  layer) follows the language of the query: when the query is in the source language the hit
  keeps its text as spoken; otherwise it shows the English render of the same moment, with
  `language` `en` and `matched_language` the source's, and a hit with no English for its moment
  is dropped (`search/corpus_search.py`, `_english_for_source_layer`).
- **Who sees a hit:** the index is audience-blind. It is built over every served item, and the
  audience rule ([HTTP API](../api/HTTP_API.md), "Who sees a show") is applied when a hit is read: a show held in review never reaches a
  public listener, and an admin's hit says its audience. The operator's own `search` command
  reads as an admin, so it sees every served item.
- **Build the index:**
  - Build the two-tier index (populates insight↔segment links + compounds):
    `make index-two-tier CORPUS_DIR=<corpus>` (runs `python -m podcast_scraper.cli index-two-tier`).
    The build reads the corpus **database** rows, not the corpus files
    (`search/two_tier_rows.py`), and needs `PODCAST_DATABASE_PIPELINE_RW_URL` (the `pipeline_rw`
    role). Without it the build raises `NoCorpusDatabase`, and the pipeline's post-run index
    fails loudly instead of skipping. To index a file corpus (fixtures, a local dir), import it
    first: `python -m podcast_scraper.cli db upgrade --plane player`, then
    `python -m podcast_scraper.cli db import-corpus --root <corpus> --unlisted public` (as
    `pipeline_rw`, on the same `PODCAST_DATABASE_PIPELINE_RW_URL`). A show no feeds spec names
    refuses the import unless `--unlisted public|review` says its audience.
  - Incremental skip: per-item fingerprints are rows of `corpus.index_fingerprints` (scope `item`,
    and `storyline` per storyline). An index directory with no `index_meta` counts as fresh, so
    deleting `lance_index` rebuilds everything. A stored fingerprint is trusted only while the
    index still has the item's rows in every tier its documents go to. A build into an empty
    directory is a fresh build. `index-two-tier` is a full reindex, and takes the same index write lock as the pipeline's update (exit 5 when it is held).
  - Vectors live in `corpus.embeddings` and are reused through `db.embeddings.get_or_embed`: a text
    embedded before is not embedded again. An item no longer served loses its index rows and
    fingerprint. A full walk ends with a sweep: every vector of the build's kinds and model that no
    served item or storyline has any more, and that was stored before the build started, is
    deleted, whatever the index held (a deleted or cleared index leaves no dead vector behind).
    The build logs the size of that key set and the peak RSS after each walk.
  - The insight and quote documents come only from an extension's `index_rows_from_rows` stage
    hook, which its package entry point registers. A corpus with GI rows and no package
    providing that hook is refused with `MissingInsightRowsHook` (exit 2 from `index-two-tier`,
    an error from the pipeline's index step) before anything is written. The alternative would
    be an index with no insights or quotes. Install the GI extension as a package; a checkout on
    `PYTHONPATH` alone registers no entry point. A corpus with no GI rows (public alone) builds
    without it.
  - Derive the relational edges into the corpus (`Person→Insight`, `MENTIONS`, `HAS_EPISODE`; #874):
    `make enrich-relational-edges CORPUS_DIR=<corpus>`, a target of the extension's Makefile (not in
    this repository's Makefile).
- **Config (`config/search.yaml`):** `router.mode` (`rules` | `ml`).
- **Not a retrieval signal:** KG-proximity was evaluated and **rejected** (RFC-091 Decision
  Record); the KG's value is the relational edges above, consumed by viewer surfaces (PRD-033 /
  RFC-094), not by ranking.

### Written types

News and the written types an extension registers are kept out of the podcast tiers.

- **Opting in.** A `ContentType` is indexed when its `index_spec` names a `part`
  ([ADR-190](../adr/ADR-190-a-content-type-declares-its-documents.md)). A written type uses
  `content_types.written_index_part` (`search/written_index.py`).
- **Tables.** `written` holds one row per item title and per paragraph of each document kind the spec
  names, when the spec is `searchable`; at most 400 paragraphs per item and kind. `written_aux` holds
  one row per item and KG topic, whether or not the type is searchable. Their vectors are the
  `written` and `written_topic` kinds of `corpus.embeddings`; a row whose text is unchanged keeps its
  vector.
- **Searching.** `GET /api/search?content_types=<type>` fuses a keyword and a vector leg over the
  type's rows ([HTTP API](../api/HTTP_API.md#search-get-apisearch)). A hit is built from the item's
  served row at read time and passes the audience rule and the type's own `is_shown` rule. The
  indexed text is never returned.

### Telling whether the index served a query

A stale/broken `lance_index`, an embed failure, or a dim mismatch makes the index unusable; in
that case the caller reports `no_index` rather than silently degrading. Two signals on
`GET /api/search` confirm the hybrid path is live:

- **Score shape:** the hybrid path returns **RRF** scores `1/(60+rank)` — the top
  hit is ≈ `0.016`–`0.03`, always **< 0.1**.
- **Response fields:** hybrid sets `source_tier` (`insight` / `segment` / `aux`) on every podcast hit
  plus top-level `lift_stats` and `query_type`.

The Tier-3 walk's **V6** spec (`e2e/validation/real-corpus.spec.ts`) asserts exactly this, so a
regression fails CI loudly. (Note: prod corpora carrying a legacy `lance_native/` dir
rather than `lance_index/` report `no_index` — reindex with `make index-two-tier` to
move them onto the current layout.)

### Metadata parity + schema versioning

A hybrid hit must carry the **same consumer-facing metadata fields** every consumer expects, or
shared consumers break silently. Established contract:

- `publish_date` — the shared `since`/date filter drops any hit lacking it (this zeroed out the
  digest topic-bands, which always pass a `since` bound, under lance).
- `source_id` — the viewer's "Show on graph" affordance resolves the graph node from it; missing
  it = no handoff.

**Rule:** any new field a consumer reads off a search hit must be added to the lance schema
(`search/backend.py` docs + `backends/lancedb_backend.py`, populated in `two_tier_indexer.py`),
and you must **bump `LANCE_SCHEMA_VERSION`**. The version is stamped into
`search/lance_index/index_meta.json`; `lance_index_is_stale()` then makes old indexes
self-heal — the read path skips a stale index (reports `no_index`) and reindex moments
(`build_two_tier_index`, upgrade migration 0002) rebuild rather than upsert into incompatible
tables.

## When to use it

- Cross-episode questions: “What do my podcasts say about X?” without exact keywords.
- Ad hoc CLI search: **`python -m podcast_scraper.cli search`** with filters (`--type`, `--feed`,
  `--since`, `--speaker`, `--grounded-only`, `--top-k`, `--format`). `--speaker` and
  `--grounded-only` filter quote and insight rows, so they matter only where an extension wrote
  them.

## Enable indexing

### Config (YAML or CLI)

In your config file (see `config/examples/config.example.yaml`):

```yaml
vector_search: true
# Optional overrides:
# vector_index_path: search          # default relative dir under output_dir
# vector_embedding_model: sentence-transformers/all-MiniLM-L6-v2   # the default
# vector_chunk_size_tokens: 300
# vector_chunk_overlap_tokens: 50
```

`vector_search: true` runs the embed-and-index step after pipeline finalize (when
metadata and content are available). Default index directory is **`output_dir/search`**.

### Multi-feed corpus parent (GitHub #505)

When **`output_dir`** is a corpus parent with a **`feeds/`** directory (two or more feeds in
one run), the indexer discovers episode metadata under each
**`feeds/<stable_id>/…/metadata/`** tree (including nested `run_*` folders). Artifact paths
in metadata are resolved relative to each episode’s workspace (the directory that contains
that feed’s `metadata/`). Vector row ids and fingerprint keys use a composite
**`(feed_id, episode_id)`** scope when `feed_id` is present in metadata, so GUID collisions
across feeds cannot clobber index rows.

Per-feed pipeline runs set **`skip_auto_vector_index: true`** internally when
`vector_search` is enabled; after all feeds complete, the CLI or service builds
**one** index at **`<corpus_parent>/search`**.

### Manual index / rebuild

```bash
python -m podcast_scraper.cli index --output-dir /path/to/run
python -m podcast_scraper.cli index --output-dir /path/to/run --rebuild
python -m podcast_scraper.cli index --output-dir /path/to/run --stats
python -m podcast_scraper.cli index --output-dir /path/to/run --with-clusters
```

`index` builds from the corpus database rows, as `index-two-tier` (above) does, and needs
`PODCAST_DATABASE_PIPELINE_RW_URL` too. It is incremental: only items whose fingerprint changed are
indexed again, unless `--rebuild` is given. `index-two-tier` is always a full reindex.
`--with-clusters` also re-derives `search/topic_clusters.json` after the index. `--reindex-items FILE`
forgets the fingerprints of the items the file names (one natural id per line), so the build indexes
exactly those again from their rows; use it when a value the fingerprint does not cover has changed.
Other flags: `--index-path`, `--embedding-model`, `--embedding-provider {sentence_transformers,ollama}`,
`--embedding-endpoint`, `--vector-index-types`.

For a multi-feed tree, **`--output-dir`** should be the **corpus parent** (the directory that
contains **`feeds/`**), not an individual feed subdirectory.

**Environment variables** of the index build and the search:

| Variable | Default | Meaning |
| --- | --- | --- |
| `PODCAST_INDEX_LOCK_WAIT_SECONDS` | 7200 | How long an index update waits for another one to finish. |
| `PODCAST_INDEX_TIMEOUT_SECONDS` | 7200 | Time limit of the index update that follows a pipeline run. |
| `PODCAST_INDEX_CHECKPOINT_EPISODES` | 25 | An incremental build saves its progress every this many re-embedded episodes, so a build that is killed keeps its work. |
| `PODCAST_EMBED_DEVICE` | `cuda` when available, else `cpu` | Device of the local embedding model. `mps` is never picked by itself, because it can crash the process. |
| `PODCAST_SEARCH_CONFIG` | `config/search.yaml` | Path of the search config file. |
| `PODCAST_SEARCH_INDEX_DIR` | `<corpus>/search/lance_index` | Absolute path of the index ([Server Guide](SERVER_GUIDE.md#environment-variable)). |

### Index upgrade / stale rows (multi-feed)

If you **change embedding model**, **chunking settings**, or **composite fingerprint scope** (feed +
episode keys — GitHub #505), existing index rows may no longer match metadata on disk. Rebuild the
parent index with:

```bash
python -m podcast_scraper.cli index --output-dir /path/to/corpus_parent --rebuild
```

Until you rebuild, search may return hits that no longer map cleanly to current files, or miss new
episodes. See [CORPUS_MULTI_FEED_ARTIFACTS.md](../api/CORPUS_MULTI_FEED_ARTIFACTS.md) for manifest /
summary contracts.

### A running server and a changed index

The API keeps one open index handle per index directory (`search/index_pool.py`). When a build
changes the index in place, requests keep using the old handle, which stays readable, while one
background thread opens the new one; no request waits for it. If opening it fails, the old handle
stays and the next request tries again. Two cases still open the index on the request: the first
search of a process, and the first after the directory was deleted and recreated (`index --rebuild`).

### Index lifecycle: compaction + clean-slate reindex

LanceDB is **MVCC** and the indexer upserts **one document at a time**, so every build appends
many small data fragments + superseded table versions. Left unmanaged these accumulate without
bound — a corpus reindexed daily can balloon to gigabytes of stale fragments. Two mechanisms keep
the on-disk index bounded; both are automatic:

- **Compaction on every build.** `build_two_tier_index` calls `LanceDBBackend.compact()` at the
  end (`Table.optimize(cleanup_older_than=0)`) — it merges fragments and prunes all-but-current
  versions. This bounds the **incremental** reindex the pipeline runs after each batch (it upserts
  new episodes into the existing index, then reclaims the fragments that creates) as well as a full
  rebuild. Fewer fragments also means faster reads (less to scan).
- **Clean slate on a full reindex.** `index-two-tier` (and `index --rebuild`) clears the index
  directory first (`drop_existing`), so a full rebuild can't inherit prior-run fragments. The
  incremental path keeps the existing index and relies on post-build compaction.

You should never need to compact by hand; if an index ever looks bloated (thousands of files under
`search/lance_index/*.lance/`), a full reindex (`index-two-tier` / `index --rebuild`) resets it.

## Corpus topic clustering

Topic clustering is provided by an installed extension. This repository's `index --with-clusters` and
`POST /api/corpus/topic-clusters/rebuild` call `build_topic_clusters_for_corpus`
(`search/groupings.py`), which returns nothing when no extension provides themes, so a
public-only corpus gets no **`search/topic_clusters.json`**. The `topic-clusters` subcommand and
its **`--merge-cil-overrides`** option (which writes merged **`topic_id_aliases`** into
**`cil_lift_overrides.json`**, see **Optional corpus overrides** below) are the extension's too;
see the [CLI reference](../api/CLI.md) — section **Topic clusters**. Public has no
`GET /api/corpus/topic-clusters` route.

When a cluster file exists, search reads it. Files from the extension carry distinct ids:
**`graph_compound_parent_id`** (`tc:`…, viewer **TopicCluster** parents only) and
**`cil_alias_target_topic_id`** (`topic:`…, **`topic_id_aliases`** merge target); older files
may use v1 keys (`cluster_id`, `canonical_topic_id`), and readers accept both
(`grouping_id` in `search/groupings.py`).

**Search responses:** Membership is **not** copied into index metadata at index time. On each
**`GET /api/search`** (and CLI search), the server **joins** **`search/topic_clusters.json`**
by **`metadata.source_id`** for **`doc_type`: `kg_topic`** rows and attaches
**`metadata.topic_cluster`** with **`graph_compound_parent_id`**, **`canonical_label`**, and
optional **`cil_alias_target_topic_id`** when present. If the JSON file is missing or the topic
is not in any cluster, the field is omitted.

### Id spaces (mental model)

The stack uses **several parallel id systems**; they stay aligned by convention, not by a single
global ontology:

| Lens | Role |
| ---- | ---- |
| **Embedding / vector** | Similarity search over chunk vectors; **`kg_topic`** rows use **`topic:{slug}`** as **`metadata.source_id`** (episode-local KG identity). |
| **`topic:…` (KG)** | Canonical **Topic** node ids in **`*.kg.json`** and in the index; CIL **aliases** can merge variants for lift and timelines. |
| **`tc:…` (TopicCluster)** | **Viewer-only** compound parent ids from **`graph_compound_parent_id`** in **`topic_clusters.json`** — grouping in Cytoscape, **not** an index key and **not** the same field as **`cil_alias_target_topic_id`**. |
| **Overrides** | **`cil_lift_overrides.json`** (and optional **`topic_id_aliases`** from **`topic-clusters --merge-cil-overrides`**) tune identity without rewriting KG files. |

## Query

```bash
python -m podcast_scraper.cli search "your question" --output-dir /path/to/run
python -m podcast_scraper.cli search "your question" --output-dir /path/to/run --format json --top-k 20
```

Use **`--index-path`** if the index is not under `<output_dir>/search`.

## Web UI (Workbench)

The Vue viewer can run the **same** corpus search as the CLI via **`GET /api/search`** when
the FastAPI server is up (`pip install -e ".[dev,search]"`: LanceDB and the embedding stack are in
the `[search]` extra, not `[ml]`) and
the index exists under `<corpus>/search/`. The Workbench opens on the corpus the server was
started with (`--output-dir`); if it asks for a **Corpus root**, enter that same pipeline output
directory. See
[web/workbench/README.md](https://github.com/chipi/podcast_scraper/blob/main/web/workbench/README.md)
(*Semantic search*) and [README.md](https://github.com/chipi/podcast_scraper/blob/main/README.md)
(*Workbench*).

Response hits are **JSON objects** with `doc_id`, `score`, `metadata`, `text`, optional
`supporting_quotes` (insight rows), optional **`lifted`** on **transcript** rows when an installed
extension's read hook applies the lift (see below), and optional **`metadata.topic_cluster`** on **kg_topic**
rows when **`topic_clusters.json`** exists (topic clustering join; see **Corpus topic clustering** above).

**Quote speaker fields (GitHub [#541](https://github.com/chipi/podcast_scraper/issues/541)):** On
**insight** hits (extension-written rows), each entry in **`supporting_quotes`** may include **`speaker_id`** /
**`speaker_name`** mirroring **`.gi.json`**; both are often absent when transcription segments
lack diarization labels. On **transcript** hits, **`lifted.speaker`** / **`lifted.topic`**
carry **`display_name`** from **`bridge.json`** when the graph id resolves; the matched
**`lifted.quote`** may still have audio timestamps while speaker display is missing. Canonical
rules: [Development Guide — GI quote `speaker_id`](DEVELOPMENT_GUIDE.md#gi-quote-speaker-id).

## Chunk-to-Insight lift and offset verification {#chunk-to-insight-lift-and-offset-verification}

The lift is the `lift_transcript_hits` **read hook** (`read_hooks.py`); public registers no read
hooks (`builtin_read_hooks.py`), so on a public-only install `lifted` is never set and
`lift_stats.lift_applied` stays `0`. The rest of this section describes the lift as it applies
where an extension provides it.

**Lift:** For hits whose metadata has **`doc_type`: `transcript`**, the server may attach a
**`lifted`** dictionary: **insight** (id, text, grounded, optional `insight_type` /
`position_hint`), **speaker** and **topic** (canonical id + **`display_name`** from
**`bridge.json`** when present), and **quote** timestamps from the matched **Quote** node.
Matching uses **half-open overlap** between the chunk’s **`char_start` / `char_end`** and a
**Quote** span, then walks **SUPPORTED_BY**, **ABOUT**, and **SPOKEN_BY** edges in `gi.json`.
No index rebuild is required; this is **query-time** enrichment.

**Response counters:** On successful search, the JSON may include **`lift_stats`** with
**`transcript_hits_returned`** (rows in that response with `doc_type: transcript`) and
**`lift_applied`** (those rows carrying a non-null **`lifted`** object). Counts apply to
the paginated **`top_k`** slice after server-side KG surface dedupe.

**Optional corpus overrides:** A file **`cil_lift_overrides.json`** at the corpus root
(same directory you pass as **`path`** / `--output-dir`) can tune lift without reindexing:

- **`transcript_char_shift`** (integer) — added to each transcript hit’s **`char_start`** /
  **`char_end`** before overlap with **Quote** spans (fixed offset when index and GI use
  different normalised text bases).
- **`entity_id_aliases`** / **`topic_id_aliases`** — string-to-string maps; **speaker** /
  **topic** ids from the graph are resolved through the map before **`bridge.json`**
  **`display_name`** lookup and before emitting **`lifted.speaker.id`** / **`lifted.topic.id`**.
  After topic clustering, the extension's **`topic-clusters --merge-cil-overrides`** can append
  **`topic_id_aliases`** derived from **`topic_clusters.json`**; keys already in the file
  keep their values (hand overrides win).

**Prerequisite:** **Quote** offsets and **index** transcript chunk offsets must refer to the
**same normalised transcript text**. Public ships the verifier, but it has Quote nodes to check
only on a corpus whose `.gi.json` an installed extension wrote (otherwise the verdict is
`no_quotes`). Validate on a real indexed corpus with:

```bash
python -m podcast_scraper.cli verify-gil-chunk-offsets --output-dir /path/to/corpus --strict --min-overlap-rate 0.95
```

or **`make verify-gil-offsets-strict`** (override **`GIL_OFFSET_VERIFY_DIR`**). The verifier
walks discovered **`*.metadata.json`** paths (including **feed-nested** `feeds/.../metadata/`)
so multi-feed outputs are included.

**Verifier JSON:** The tool prints `verdict`, `overlap_rate`, `quotes_total` (all Quote nodes
in scanned GI), `quotes_verifiable_against_index` (quotes in episodes that have at least one
transcript chunk in the index), `quotes_skipped_no_transcript_index`, per-episode breakdown, and
`warnings`. **`overlap_rate`** is **only** over verifiable quotes (episodes with no transcript
vectors in the index are skipped for the ratio so partial indexing does not count as misalignment).

Useful labels:

- **`aligned`** — Overlap rate at least **0.99** on the verifiable subset (episodes without
  indexed transcript chunks may still appear in the report with
  `quotes_skipped_no_transcript_index` on the row).
- **`mostly_aligned`** — Overlap rate at least **0.85** but not meeting `aligned`.
- **`divergent`** — Overlap rate below **0.85**; treat as blocking for lift until offsets or
  indexing are fixed.
- **`no_quotes`** — No Quote nodes in the GI files that were scanned (empty or missing GIL).
- **`no_indexed_transcript_for_quotes`** — GI has Quotes but no transcript chunk rows in the
  index for those episodes (strict mode passes; nothing to compare).

If transcript text normalisation (BOM, newlines, Unicode) differs between indexing and GIL
generation, overlap drops; use the report to align the two pipelines.

**Flags:** `--index-path DIR` (default `<output-dir>/search`), `--strict` (non-zero exit when
overlap is below `--min-overlap-rate` or verdict is `divergent`; `no_quotes` and
`no_indexed_transcript_for_quotes` exit zero),
`--max-samples N` (cap sample quote ids listed per episode when there is no overlap). For
**`make verify-gil-offsets-strict`**, set **`GIL_OFFSET_VERIFY_DIR`** for the corpus root and
optionally **`GIL_OFFSET_MIN_RATE`** (default **0.95**).

## `gi explore` and `gi query`

The `gi` subcommands (`gi explore --topic`, `gi query`) are added by an installed extension;
public has no `gi` command (`python -m podcast_scraper.cli gi` answers `no command named 'gi'`).
Where an extension provides them, they use the index in `<output_dir>/search` when it exists.

## Requirements

- **`pip install -e ".[search]"`** for sentence-transformers and LanceDB (`lancedb` is in the
  `[search]` extra only, not in `[ml]`).
- Embedding models must be available locally (or cached); search uses
  **`allow_download=False`** — cache the model first, or build with
  `index-two-tier --allow-download`.

## Related docs

- **RFC-061 (FAISS Phase 1, retired):** [RFC-061](../rfc/RFC-061-semantic-corpus-search.md)
- **RFC-090 (LanceDB-first hybrid, current):** [RFC-090](../rfc/RFC-090-hybrid-retrieval.md)
- **RFC-070 (platform / Superseded by RFC-090):** [RFC-070](../rfc/RFC-070-semantic-corpus-search-platform-future.md)
- **PRD-021:** [PRD-021](../prd/PRD-021-semantic-corpus-search.md)
