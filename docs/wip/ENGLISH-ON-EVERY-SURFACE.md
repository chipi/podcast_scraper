# English on every UI surface (#2776, batch 3 item 12)

- **Status**: design note, reviewed by ingestion; the operator's decisions in §8 (2026-12-10); the readers of the served titles (§4a) before the import change
- **Owner**: Player session; the translation stage with ingestion
- **Date**: 2026-12-10
- **Related**: #2169 (multilingual epic), ADR-157, `docs/architecture/MULTILINGUAL_ARC.md` (D-36,
  D-42), RFC-124, batch 3 items 9 and 10

## 1. The rule

The operator, 2026-12-10: the app is English. The transcript is the only place a listener chooses a
language, so every other surface shows English: episode titles, episode descriptions, show names,
show descriptions and categories. The original stays beside each English value, for the transcript
surface, for search and for provenance.

## 2. What happens today (read on public `origin/main` 9c5d66e)

| Text | Stored | Served from | English today |
| --- | --- | --- | --- |
| Episode title | `content_items.title` (`db/corpus_rows.py:465`) | `CatalogEpisodeRow.episode_title` (`server/catalog_rows.py:90`) | translated (`title_en`, `translation_stage.py:757`) into `<stem>.translation.json` only; no serving reader |
| Episode description | `content_items.type_attrs.description` (`corpus_rows.py:115, 390-394`) | `episode_description` (`catalog_rows.py:109`) | never; passed to the stage and unused (`translation_stage.py:204, 246, 526`) |
| Show name | `sources.title` (`corpus_rows.py:153, 207-221`) | `feed_title` (`catalog_rows.py:88`) | never, by decision D-42 (`MULTILINGUAL_ARC.md:749`) |
| Show description | `sources.type_attrs.feed_description` (`corpus_rows.py:226-258`) | `feed_description` (`catalog_rows.py:108`) | never |
| Category | `sources.category` (`corpus_rows.py:218`) | `feed_category` (`catalog_rows.py:110`) | never |
| Search | `episode_title` / `episode_description` rows (`search/indexer.py:592`, `rows_source.py:306-313`) | aux tier | source text only |

The translation file reaches the rows whole, as `item_sidecars(kind='translation')`
(`db/importers/podcast_modules.py:132`, `db/schema.py:958`); Player reads only its `status`, `model`
and `source_language` (`episode_rows.py:28-48`). Both rows carry the source language
(`content_items.language`, `sources.language`).

Item 10's run (ingestion, five shows: es, pt, de, fr, it): `/api/app/episodes` served the source
title, show name and description for all five; search for "Obdachlosigkeit" hit SWR's title.

## 3. Where the English comes from

- **The translation stage translates five texts**, besides the transcript:
  - episode title (as today, `_translate_title`: the title as sentence 1 with two transcript
    sentences of context, only the first translated sentence kept);
  - episode description (plain text already; ingestion found no markup in item 10's): one
    pseudo-turn, split with the stage's sentence splitter, packed with the transcript's per-unit
    sentence cap, the units' English joined in order (a unit-level alignment taken whole);
  - show name and show description, **once per feed** (below); a category that is not one of
    Apple's category names (which are English) is mapped to one, and translated only when it maps
    to none (§8 item 3).
- **Episode texts** go into the episode's `<stem>.translation.json`: `title_en` as today and
  `description_en`, each with its source text's sha256 (`*_source_sha256`), so a changed source is
  retranslated and an unchanged one is not.
- **Show texts once per feed** (ingestion's review): translated at feed level, after the RSS parse
  and before the episode fan-out, into one feed-level file, `feeds/<feed>/show.translation.json`,
  keyed by source sha256: `title_en`, `description_en`, `category_en`. One writer per feed per run
  (the corpus lock covers runs), so concurrent episodes cannot produce two names (vLLM at
  temperature 0 differs on about 9% of identical requests, `translate_provider.py:365-367`). Not
  `show.json`: that is a derived, never-raising, backfillable sidecar
  (`workflow/show_metadata.py`) and holds no model output.
- **The metadata file keeps the source untouched**: Common's speaker checks read the raw
  `feed.title` (`kg/speaker_coherence.py:434`), and the source stays the evidence.
- **Independent of the transcript's translation, not of a transcript**: with a translator, every
  non-English show's texts are translated, and every non-English episode's title and description
  when the episode has a transcript path (`run_translation_stage`). They come with the
  transcript's translation, also when its English is then withdrawn (`english_withdrawn`); and
  alone when the transcript is skipped as `no_transcript` (no source body at the path),
  `not_a_diarized_screenplay` or `nothing_to_translate` (`_METADATA_ONLY_REASONS`), context
  sentences then from the source transcript. An episode with no transcript path, or skipped for
  any other reason, gets no English title or description (fable review P-L1; #2776 step 4's
  commit message, 326c3d761, said "every non-English episode's title and description").
- **Clean-up**: the English title keeps the source's final punctuation (item 10: `title_en` adds a
  full stop the source never had). A description's English is kept only if every URL, e-mail
  address and @handle of the source is in it unchanged; otherwise the source is served.
- **Failure**: each text is best effort, as the title is today: a failed translation leaves the key
  empty, the source is served, and the stage records it in its metrics. It never blocks the episode.

## 3a. The files the stage writes (ingestion, 2026-12-11; the import's contract)

**`feeds/<feed>/show.translation.json`** (`translation/show_texts.py`, written by
`translation_stage.run_show_translation`, called once per feed per run after the language gate
and before the episodes): only for a feed whose language is not English and with a translator
configured. One flat object: `version` ("1.0"), `source_language`, `model`, `written_at` (UTC),
and per text (`title`, `description`, `category`) `<field>_en` and `<field>_source_sha256`, plus
`category_how` (`apple`: one of Apple's category names, kept from an `itunes:category` without a
call or matched after translation; `translated`: it maps to none). The hash is sha256 over the
UTF-8 of the stripped source the rows store (`corpus_catalog._feed_display_title`,
`_feed_description`, `_feed_category` of the metadata `feed` block), as lowercase hex. A text
with no source has `<field>_en` and its hash both null (a non-null `_en` with a null hash is
read as stale). A file whose three hashes
match is not rewritten; a changed text alone is translated again.

**The import's rule** (`show_texts.english_of`): `<field>_en` is used only when it is a non-empty
string, differs from the source, and its hash equals the source's; otherwise the source is
served and no `*_original` is set (a stale file never pairs an English text with the wrong
original). The originals come from the metadata `feed` block, not the file.

**The episode's `<stem>.translation.json`** gains `description_en`, `title_source_sha256`,
`description_source_sha256` (over the metadata `episode.title` / `episode.description`) and
`skip_reason`. It is written for every non-English episode with a transcript path and a
translator, also when the transcript is not translated (not a diarized screenplay, no source
body, nothing to translate): no units then, `status` "skipped", `skip_reason` the stage's reason.
Such a ledger records no swap: the importer reads `<stem>.txt` as `en` only when the ledger has
units and is not "skipped" (`ledger_records_swap`). The stage hashes and translates the strings
the metadata file stores (the description as `extract_episode_metadata` gives it, one line), never
the episode model's paragraphed one. A title or description whose source is unchanged and whose
English exists is not sent again; one that failed or lost a link (English null, hash set) is sent
again on the next run, for the show's texts as for an episode's. The English title ends as the
source does; a description that loses a link, address or handle is written as null. A dry run
translates and writes no show texts.

**Descriptions need Common.** A description (the episode's and the show's) is split into sentences
by the transcript's splitter, Common's `speaker_turns` stage hook. Public alone has no splitter,
so it translates no description (titles, names and categories still are); prod always runs public
with Common.

**What the stage records**: each text's outcome, one of `translated`, `reused` (source unchanged,
nothing sent), `failed`, `lost_link` (a description whose link, address or handle did not survive)
or `no_source`. An episode's are in the translation stage's manifest metrics as `metadata_texts`;
the show's are one log line per run ("show texts in English: {...}", a WARNING when one failed),
and a category kept as Apple's without a call reads `apple`.

## 4. Rows and the API

- **The served columns hold English; the original moves beside it.** At import (`corpus_rows.py`),
  when the item's translation sidecar has an English value:
  - `content_items.title` = `title_en`; `type_attrs.title_original` = the source;
  - `type_attrs.description` = `description_en`; `type_attrs.description_original`;
  - the source row, from the feed's `show.translation.json` (a new show-level sidecar on rows):
    `sources.title` = its `title_en`, `type_attrs.title_original`; `feed_description` and
    `category` the same way.
- **Why in place**: the serving readers take these fields by name (by grep: 8 public modules read `episode_title`, 8
  read `feed_title`, at least 7 in Player, more in Common). Writing English into the served
  columns gives every one English with no change; a parallel `*_en` column would need all of them
  changed and leave every missed one in the source language.
- **API shape**: the field names stay. New, optional: `title_original`, `description_original`,
  `podcast_title_original`, `podcast_description_original`, each null for an English item;
  `language` is already there. Studio's corpus schemas get the same `*_original` fields.
- **Search**: the English text is indexed as `episode_title` / `episode_description` as now; the
  original is indexed as a second row of the same kind (`matched_field` `title_original`), so
  "Obdachlosigkeit" still finds SWR's episode and "Sesiones de Sendero" still finds the show.

## 4a. The readers of the served titles (database's review; audited on `origin/main` 2026-12-10)

Every reader that uses a stored title, description or show name to match, compare, key or hash,
with what it must read. Display-only readers (catalog, cards, OG, digests, Player's and Common's
labels) take the English value as intended and are not listed.

| Reader | What it does | Reads |
| --- | --- | --- |
| Item identity: `db/corpus_keys.py` (`item_natural_id`, `external_item_id`, `item_slug`, `_feed_slug`), `search/corpus_scope.py:296` dedup | keys on episode id, guid, feed id; "Title and run suffix never affect it" | unaffected (no title) |
| `workflow/metadata_generation.py:429-475` `generate_episode_id` | hashes the RSS title for a guid-less episode | the RSS item; it must never be given the English title |
| Filename matching (`utils/filesystem.py:37`, `run_index.py`, `scraping.py:517`) | stems built from the RSS title | metadata files; unaffected |
| Importer `_upsert_item` (`db/importers/corpus_items.py:299-302`) | refuses a re-import whose row differs | English made inside `item_row` from the translation file (§4): the same every run, so no refusal |
| Writer `upsert_item` (`db/corpus_writer.py:419`) | rewrites a changed column on each sync | the same: English from `item_row`, so a sync keeps it |
| `merge_source` / `source_row_for` | the source's title is the newest served item's `source_attrs.title` | one English name per feed (`show.translation.json`, §3), written into each item's `source_attrs` and the `sources` row alike, so it cannot flip |
| **Common identity ledger** (`identity/db/ledger_inputs.py:98-110`, `publisher_text.py:130-133`) | tests whether a person's name is written in the show and episode text | **must read the originals** (`title_original`, `description_original`, the feed's), falling back to the stored value; the source text is its evidence |
| `kg/speaker_coherence.py:434-446` (`names_the_show`) | the show name against a speaker | metadata files today (no rows caller found); if ever given rows, the original |
| `gi/relational_edges.py:182` (`podcast:<slug of the show title>`) | a show node key from the title | metadata files; unaffected while it reads them |
| **Workbench** `PodcastNodeView.vue:60-83` | falls back to matching `display_title` against the GI show node's title slug | **the original name** for the fallback (the `source_id` match first is unaffected) |
| Search index (`search/rows_source.py:268-314`, `two_tier_indexer.py:263` fingerprints) | embeds title and description rows | English, plus the original as a second row (§4); a changed text is re-embedded once |
| Enrichment fingerprints (`db/artifacts_from_rows.py:269, 285, 363`, `enrichment/staleness.py:98-120`) | hash the rows-built GI and KG, titles included | **the original** (`artifacts_from_rows._written_title`): the documents stay the files', so no fingerprint changes and no enricher reruns |
| Catalog token (`server/catalog_cache.py:62`) | count, newest `updated_at`, `corpus_revision` | a rewrite through the writer bumps `updated_at`; nothing else needed |
| Player `app_news_rail.py:327`, `app_favorites_view.py:136` | word and substring match for a listener's search in their lists | English (the listener types English); the original is found through search (§4) |
| Studio `PersonConnections.vue:160-222`, `quality/naming_coverage.py:174` | group by show title string | English; two shows with one English name would merge in these views (noted, not changed) |

Show texts sit in three places (`sources`, each item's `content_items.source_attrs`, and for news
`sources.type_attrs.feed_title`); the catalog reads `source_attrs` (`catalog_rows.py:107-110`), so
all of them take the English value together. Prod holds no translated item today (§7), so none of
the one-time re-embeds happen until the first non-English feed.

## 5. Show names: amending D-42

D-42 (operator, 2026-09-30) kept show names untranslated because "a show's NAME is its identity ...
in search, and in every listener's saved library". The operator reversed it on 2026-12-10. What the
amendment records:

- **Identity is the feed id, not the name**: follows, saved items, boards and collections are keyed
  by feed id and item slug, so they do not change; verify by test (a followed show keeps its follow
  across the import that renames it).
- **Findable by the original**: search indexes the original name (§4); the show page shows it under
  the English one.
- **One name per show** (§3), so it cannot drift.
- **The transcript keeps the show name as spoken**: `translation_protect_names` still protects the
  show name inside the transcript body; only the name field is translated.
- **A quoted programme title stays as its brand** (operator, 2026-12-16; no code change). SWR's
  show, `"Das Wissen" | SWR`, came back from the translator unchanged: item 10's corpus4
  `feeds/rss_www.swr.de_15ad8e92/show.translation.json` (google/translategemma-12b-it,
  2026-12-13T08:18:24Z) holds `title_en` byte for byte the source, and its driver log's line 8
  reads `show: 2 unit calls -> title_en='"Das Wissen" | SWR'`. The description's English keeps
  `"Das Wissen"` quoted as a name too. Nothing in the stage held the name back:
  `_translate_title` sends it with no protected terms (`attach_protected_terms` runs on the
  transcript units only). `english_of` (`translation/show_texts.py`) returns None when the
  English equals the source, so the app serves the source name with no "Original" line, which is
  the intended display for such a name. El Hilo ("The Thread") and A Voz do Brasil ("The Voice of
  Brazil"), unquoted, were translated.

The amendment goes into `MULTILINGUAL_ARC.md` as D-42's successor, and ADR-157's evidence section
gets a line pointing to it.

## 6. Player and Studio

- English flows through the same field names; no surface changes to show English.
- **The original**: Studio shows both columns; Player shows English only (§8 item 2).
- **Display check** (item 10's, folded in): Player and Studio pages for item 10's episodes (es, pt,
  de; fr when done): the language marker, the translated transcript, quotes with their translation
  marker, and the titles and descriptions. Baseline before the change, the same pages after, on a
  local stack over a copy of item 10's corpus and database.

## 7. The existing corpus: nothing to migrate

Prod's counts (database, 2026-12-10, `corpus_ro`, read only): `item_sidecars` of kind
`translation`: 0 rows, so no `title_en`; `sources.language`: 80 `en` (every podcast) and 20 null
(every news source); no non-English podcast source. So no title migration and no DGX backfill: the
issue (#2776) takes effect through the stage and the import, from the first non-English feed on (the 20-50
new feeds). If a translated episode reaches prod before the import change, the rows migration this
note first planned (from `item_sidecars.body->>'title_en'`) is the fallback; not built until then.

## 7a. News

Prod holds 4 non-English news articles (`content_items.language` `fr` 3, `it` 1) whose title and
summary are served in the source language, and news sources carry no `language`. English on every
surface covers them too: §8 item 5.

## 8. The operator's decisions (2026-12-10, through database)

1. **Show names are translated**: the amendment supersedes D-42 (§5).
2. **The original title and description show in Studio only**; Player is English only, and search
   still finds the original (§4).
3. **A non-English category is mapped to an Apple category**, falling back to the translated text
   when it maps to none.
4. **The title's final full stop matches the source** (§3).
5. **News**: a path to translate news (the news ingest translating an article's title and summary
   through the same path, the original kept beside) is wanted, but built and tested in a later
   batch, after podcasts work; no non-English news source is added for now (the operator,
   2026-12-10). Open until then: the 4 non-English articles already on prod (§7a), and news
   sources' `language`.

## 8a. Files mode

The served catalog and the search index are also built from the metadata files (files mode; the
rows-versus-files parity test, `tests/unit/podcast_scraper/search/test_rows_source.py`, holds the
two equal). Files mode reads the same translation file beside the transcript, through the same
`with_english`, at the catalog builders (`server/corpus_catalog.py`, `_episode_title` callers) and
the files indexer (`search/indexer.py`, `_episode_text_rows`), so a surface is English whichever
way it is served.

## 9. Order

1. This note reviewed; §8 answered.
2. Public: the import change (§4) and files mode (§8a), after the readers list (§4a), tests first,
   with the committed corpus's Spanish and Italian shows (p10-p14 carry `title_en`). **Done:
   74bbf69ca.**
3. Public: the API `*_original` fields and the search rows. **Search rows done (2026-12-11)**:
   `_episode_text_rows` adds the source title and description as rows of the same kind, doc id
   ending `:original`, `matched_field` `title_original` / `description_original`, from rows and
   files alike; an English episode gets none, so only a translated episode's index rows change.
   Player shows the served English text for such a hit (`app_search._attach_consumer_slugs`);
   Studio shows the hit's own text, the original (§8 item 2). **Episode API fields done
   (2026-12-11)**: `CatalogEpisodeRow.episode_title_original` / `episode_description_original`,
   from rows (`type_attrs`) and files (`_english_of`) alike, served on
   `GET /api/corpus/episodes/detail`. `podcast_title_original` and
   `podcast_description_original` wait for the show-level file (step 4). **List and digest
   routes done (2026-12-11)**: `GET /api/corpus/episodes` items and `GET /api/corpus/digest`
   rows carry `episode_title_original`, `feed_display_title_original` and
   `feed_description_original`. Studio reads them (step 7).
4. Public (with ingestion): the stage's new texts, the description units, the feed-level `show.translation.json`, and metadata translation independent of the transcript. **Stage done (2026-12-11, §3a)**. **Import done (2026-12-11)**:
   `source_row` / `source_attrs` / `source_row_for` take the feed's show file
   (`english.with_show_english`, the rule `show_texts.english_of`), read once per feed by the full
   import and per item by the nightly writer; `sources.title`, `category` and
   `type_attrs.feed_description` are English with `title_original`, `category_original`,
   `feed_description_original` beside; the files catalog reads the same file
   (`_show_english_of`), so both catalogs agree (`test_show_english_served.py`); the detail route
   serves `podcast_title_original` / `podcast_description_original`. `with_english` refuses an
   episode English whose `*_source_sha256` names another source. **The show's original name
   findable (2026-12-11)**: `aggregate_feeds` carries `title_original`, and Player's shows list
   (`/api/app/podcasts?q=`, its only name search for shows) matches it beside the English name.
   **A `skipped` ledger in Player (2026-12-11)**: the segments route serves such a transcript as
   its source language, not a machine translation, on files (the tagged source file decides the
   swap) and rows (the importer's variant); detail reports `skipped`
   (`test_app_translation_surface.py`). Player's web app reads no `translation_status` at all, so
   nothing is displayed for any status; showing one is a product decision not taken here.
5. News: a later batch, after podcasts work (§8 item 5).
6. Item 10's display check (§6) on the new code. **Player done (2026-12-11)**: a copy of item 10's
   corpus (es, pt, de, fr, it; one episode each) imported into a local embedded database with
   batch-3/public c497b1704, Common 633cd10 and Player 1cf81bee, served on loopback, the episode
   pages walked in headless Chromium. On all five: the English title (the model's added full stop
   gone), the language marker (ES, PT, DE, FR, IT), the transcript in English with the switch to
   the source, and every quote "Translated from <language>" (43 of 43). Item 10 ran before the
   description and show stages, so its descriptions and show names are the source's. For those,
   a hand-written English show name and episode description (marked SYNTHETIC, in the copy only,
   hashed over the stored strings) were added to El Hilo: the page and the About sheet show both
   in English and no original, as decided (§8 item 2). Not covered: no baseline on the old code,
   Studio (step 7), a phone, and real translator output for descriptions and show names.
7. Studio: the original beside the English (§8 item 2). **Done (2026-12-11, Player)**: a
   labelled "Original …" line under the English (`components/shared/OriginalText.vue`) in episode
   details (title, show name, description, show description), Library and Digest rows (title,
   show name) and the Show rail's episode rows (title); nothing for an English item. Search hits
   already show the original (step 3). **The rest (2026-12-11)**: `/api/corpus/feeds` serves
   `title_original` (its response model had dropped what `aggregate_feeds` carries), and the Show
   rail's header and the Shows grid's cards draw the original show name under the English. The
   graph's episode nodes keep the English label on the canvas; selecting one opens the episode
   details (`GraphCanvas.vue` `subject.focusEpisode`), where the original title shows. Checked by
   unit tests only, not in a browser on a translated corpus. **Studio's half of item 10's display
   check (2026-12-13, ingestion)**, in a browser on real translator output:
   - The corpus: a copy of item 10's corpus (corpus4; corpus3, which Player read, unchanged), the
     show texts and episode titles and descriptions translated by the current stage
     (`run_show_translation` and the stage's `_translate_metadata_only`, called by a scratch
     driver, not by a feed run). The translator was `google/translategemma-12b-it` on the DGX
     through the dev gateway, gpu-mode prod and not changed. It sent 20 translation calls
     (counted 20 beforehand) and 84 `/tokenize` calls. Imported with batch-3/public 954f70bd0 and
     Common 3df41e5 into a local embedded database and served on loopback with Player bff5e517.
     Studio was batch-3/studio 0ff18f2, walked in headless Chromium.
   - Shown in English, each with its "Original …" line: the Library rows (title, show name), the
     Shows grid (name, description, language badge) and the episode details (title, show name).
     El Hilo reads "The Thread", A Voz do Brasil "The Voice of Brazil". SWR's show stays
     `"Das Wissen" | SWR`, as the translator returned it.
   - The transcript dialog offers "English" and "Original (ES)", and each shows its own text. On
     12-11 it had no switch.
   - **Gap: the episode's English description is not shown.** The details show only the
     "Original description". The rows hold the English (`content_items.type_attrs.description`,
     for it, es, de), but `/api/corpus/episodes/detail` serves only `episode_description_original`
     (`CorpusEpisodeDetailResponse`; `corpus_library.py` sets no English field), and
     `EpisodeDetailPanel.vue` renders only the originals. The show's English description is served
     (`feed_description`) and shown in the Shows grid. **Fixed in 218eb0e22**: the route serves
     `episode_description` and the details show it above the original; seen on corpus4.
   - Seen in passing, a stored ASR artifact, not a display fault: El Hilo's first segment (0 to
     29.6 s, an English-language ad) is Dutch in the Spanish transcript (`.es.txt`,
     `.es.segments.json`; requested and reported language `es`). The Original view shows it.
     **Measured (2026-12-13): one ad, not a pattern.** The tree's own detector
     (`text_language.detect_language`: function words; en, de, es, pt, fr, it and nl; undecided
     under 15 words) read the five stored source transcripts, with segments joined into windows
     of 15 words or more (ingestion scratchpad `item10/lang_drift.py`). Windows read as the
     requested language, undecided, or as another language:

     | show (requested) | requested | undecided | other |
     | --- | --- | --- | --- |
     | Italiano ON-Air (it) | 54 | 23 | 6 |
     | El Hilo (es) | 313 | 58 | 3 |
     | RFI (fr) | 65 | 6 | 0 |
     | SWR (de) | 176 | 4 | 0 |
     | Voz do Brasil (pt) | 211 | 150 | 31 |

     Of each of the 40 "other" windows, the first 70 characters were read by eye (not the whole
     window). One is another language: El Hilo's 0 to 30 s ad. In the other 39 those characters
     are the requested language, misread by the detector, which tells Portuguese and
     Italian from Spanish poorly on short windows. No window reads as English. Not covered: the
     241 undecided windows (a short passage in another language could sit there); one episode
     per show, too few to rule out a pattern on new feeds; the detector is too weak to guard a
     run.
   - No `/api/corpus/media` request was made, so the 12-11 405 did not recur. The dialog's audio
     element showed the duration (51:44); its source URL was not read.
   - Errors: 404 only, from the enrichment, topic-cluster and storyline routes (no enrichment ran
     on this corpus).
   - The orchestration call site (`orchestration.py:3392`), which the driver bypasses, had no
     test. `test_show_translation_feed_run.py` (e65e0c398) covers it: a feed run through
     `service.run`, which fails with the call disabled.
   - Not covered: a phone; no baseline on the old code.
   - Quotes' translation marker in Studio (2026-12-14, Public): there was none. Studio's graph
     rail is the Workbench's `NodeDetail.vue`, which showed a quote's English text and read
     nothing of the `translation` the GI puts on a translated episode's quote
     (`artifacts_from_rows.py`, from the evidence's `translated_from`); no file in the
     Workbench or Studio read it. The rail now says "Translated from Spanish" under such a quote
     (`node-detail-translated-from`, its `data-lang` the source language), nothing for a quote
     said in English. Checked by a unit test (red before, green after), not in a browser on
     corpus4; Studio shows it once its Public checkout includes this change.

## Not covered

- The naming stage was not read; that nothing reads `title_en` rests on a grep for the key.
- The time per call for a description or show text (item
  10 timed transcript units only: 1.9 to 7.4 s each at 4 in flight).
- Where `AppPodcastItem` (the shows list) is built; Studio readers of `description` / `category`
  under other names.
- The next free migration id (0067 by filename; not confirmed against every package).
- The HTML stripping at ingest was not traced; item 10's five descriptions had no markup.
