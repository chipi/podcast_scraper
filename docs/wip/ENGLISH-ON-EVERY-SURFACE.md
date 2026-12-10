# English on every UI surface (#2776, batch 3 item 12)

- **Status**: design note for review (database, public, ingestion); the operator's decisions in §8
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
  - show name, show description and category (category only when it is not one of Apple's
    category names, which are English), **once per feed** (below).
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
- **Independent of the transcript**: metadata translation runs for every non-English episode and
  show, also when the transcript is not translated (skipped as not a diarized screenplay, refused,
  or `english_withdrawn`); context sentences come from the source transcript then.
- **Clean-up**: the English title keeps the source's final punctuation (item 10: `title_en` adds a
  full stop the source never had). A description's English is kept only if every URL, e-mail
  address and @handle of the source is in it unchanged; otherwise the source is served.
- **Failure**: each text is best effort, as the title is today: a failed translation leaves the key
  empty, the source is served, and the stage records it in its metrics. It never blocks the episode.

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

The amendment goes into `MULTILINGUAL_ARC.md` as D-42's successor, and ADR-157's evidence section
gets a line pointing to it.

## 6. Player and Studio

- English flows through the same field names; no surface changes to show English.
- **The original**: the episode page shows "Original title: ..." under the title and the show page
  "Original name: ..." under the name, only when they differ; Studio shows both columns. Whether
  Player shows the original at all is §8 Q2 (D-36 kept a "translated from" label out of v1).
- **Display check** (item 10's, folded in): Player and Studio pages for item 10's episodes (es, pt,
  de; fr when done): the language marker, the translated transcript, quotes with their translation
  marker, and the titles and descriptions. Baseline before the change, the same pages after, on a
  local stack over a copy of item 10's corpus and database.

## 7. The existing corpus

- **Titles: a deterministic migration, no model.** The English title is already on rows inside each
  translated item's sidecar (`item_sidecars.body->>'title_en'`). A rows migration writes it to
  `content_items.title` and the source to `type_attrs.title_original`, with the clean-up of §3. Dry
  run with counts, receipts per row, undo from receipts, a change record, then search rows for
  those items rebuilt in place. The import change lands first, or a re-import puts the source back.
  - `title_en` is kept whatever the body's outcome (`english_withdrawn`, a `status` other than
    `translated`): the title is translated independently of the body units (ingestion's review).
- **Descriptions, show names, show descriptions, categories, and titles with no `title_en`: model
  calls on the DGX.** No stored translation exists. The operator raised this exception himself
  (2026-12-10); it runs only with its own plan and his go on prod: the stage's new path in a
  `translate-metadata` mode over every non-English item and show (one call per text, show texts
  once per feed), writing the sidecar keys and the feed-level file, then the import path of §4.
  The plan carries the counts, the measured time per call (not measured yet: item 10 timed
  transcript units only), a dry run, and undo (the sidecar keys and the rows' receipts).
- **Counts first**, read-only through database, three groups apart: non-English served items with a
  translation sidecar and a non-empty `title_en` (the rows migration); with a sidecar and no
  `title_en` (best-effort failures, the DGX run); with no translation sidecar at all (the DGX run);
  and the shows with a non-English `sources.language`.

## 8. Decisions for the operator

1. Show names translated (D-42 amended as §5)?
2. Player shows the original title and show name under the English one, or only in Studio?
3. A non-English category translated, or mapped to the nearest Apple category?
4. The trailing full stop: strip it as §3 says?

## 9. Order

1. This note reviewed; §8 answered.
2. Public: the import change (§4), tests first, with item 10's fixtures (`app-validation-corpus`
   p10-p14 are Spanish and carry `title_en`).
3. Public: the API `*_original` fields and the search rows.
4. Public (with ingestion): the stage's new texts, the description units, the feed-level `show.translation.json`, and metadata translation independent of the transcript.
5. The title migration (§7), prod on the operator's go.
6. The metadata translation run (§7), its own plan, prod on the operator's go.
7. Player and Studio: the original under the English one (per Q2); the display check after.

## Not covered

- The naming stage was not read; that nothing reads `title_en` rests on a grep for the key.
- How many translated items prod holds; the time per call for a description or show text (item
  10 timed transcript units only: 1.9 to 7.4 s each at 4 in flight).
- Where `AppPodcastItem` (the shows list) is built; Studio readers of `description` / `category`
  under other names.
- The next free migration id (0067 by filename; not confirmed against every package).
- The HTML stripping at ingest was not traced; item 10's five descriptions had no markup.
