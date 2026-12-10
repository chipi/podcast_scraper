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
  - episode description (plain text already; ingestion found no markup in item 10's), split into
    units as the transcript is;
  - show name, show description and category (category only when it is not one of Apple's
    category names, which are English).
- **Where it writes them**: the episode's `<stem>.translation.json`, new keys beside `title_en`:
  `description_en`, `feed_title_en`, `feed_description_en`, `category_en`, each with the source
  text's sha256 (`*_source_sha256`) so a changed source is retranslated and an unchanged one is not.
  The metadata file keeps the source text untouched: Common's speaker checks read the raw
  `feed.title` (`kg/speaker_coherence.py:434`), and the source must stay the evidence.
- **One English name per show**: the show's three texts are translated once per show and source
  text. The stage reuses the English value an earlier episode of the same feed stored for the same
  source sha256; it calls the model only when none exists. So a show's name cannot change from one
  episode to the next by sampling.
- **Clean-up**: the English title keeps the source's final punctuation (item 10: `title_en` adds a
  full stop the source never had).
- **Failure**: each text is best effort, as the title is today: a failed translation leaves the key
  empty, the source is served, and the stage records it in its metrics. It never blocks the episode.

## 4. Rows and the API

- **The served columns hold English; the original moves beside it.** At import (`corpus_rows.py`),
  when the item's translation sidecar has an English value:
  - `content_items.title` = `title_en`; `type_attrs.title_original` = the source;
  - `type_attrs.description` = `description_en`; `type_attrs.description_original`;
  - the source row (merged from its items, `corpus_writer.merge_source`): `sources.title` =
    `feed_title_en`, `type_attrs.title_original`; `feed_description` and `category` the same way.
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
  those items rebuilt in place. The import change lands first, so a re-import gives the same result.
- **Descriptions, show names, show descriptions, categories: model calls on the DGX.** No stored
  translation exists. The operator raised this exception himself (2026-12-10); it runs only with its
  own plan and his go on prod: the stage's new path in a `translate-metadata` mode over the
  translated items only (one call per text, show texts once per show), writing the sidecar keys,
  then the import path of §4. The plan carries the counts (episodes and shows to translate), the
  measured time per call, a dry run, and undo (the sidecar keys and the rows' receipts).
- **Counts first**: how many served items on prod are translated (`item_sidecars` of kind
  `translation`), how many have `title_en`, how many shows have a non-English language. Read-only,
  through database.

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
4. Public (with ingestion): the stage's four new texts and the sidecar keys.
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
