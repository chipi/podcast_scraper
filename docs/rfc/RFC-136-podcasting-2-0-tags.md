# RFC-136: Podcasting 2.0 tags as show and episode metadata

- **Status**: Draft, 2026-11-30
- **Release**: after, or with, E06 (the corpus cut-over to Postgres): the store is the
  `corpus` schema. Built on `feat/podcasting-2-0` in each repo, branched from
  `feat/corpus-database-release`. This RFC covers step 1 (§1-§3, §6.1) and its prod migration
  (§7); each later step is scoped with the operator before it starts, since it changes screens.
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator; the ingestion, database and Player workstreams
- **Related ADRs**:
  - [ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md) (the corpus moves to the
    database; ids never change)
  - [ADR-181](../adr/ADR-181-a-content-types-own-fields.md) (a content type's own fields),
    [ADR-184](../adr/ADR-184-the-corpus-schema-and-its-histories.md) (the corpus schema)
- **Related RFCs**:
  - [RFC-135](RFC-135-corpus-migrations-on-rows.md) (migrations on rows: the prod backfill in §7)
  - [RFC-124](RFC-124-multilingual-transcription-and-translation.md),
    [RFC-130](RFC-130-episode-language-other-than-its-show.md) (an alternate enclosure can be
    another language)
- **Related Documents**:
  - `apps/player/docs/wip/ANALYSIS-2026-11-30-video-podcasts.md` (video, which rests on
    `podcast:alternateEnclosure`)
  - The Podcasting 2.0 namespace:
    [docs/1.0.md](https://github.com/Podcastindex-org/podcast-namespace/blob/main/docs/1.0.md),
    the tag pages under `docs/tags/`, and the JSON chapters format
    [jsonChapters.md](https://github.com/Podcastindex-org/podcast-namespace/blob/main/docs/examples/chapters/jsonChapters.md)

## Abstract

- **What:** read every Podcasting 2.0 (`podcast:`) tag a feed carries and keep it as metadata, at
  the show level and the episode level; then use what our feeds actually carry, first to make
  existing features better, then for new ones.
- **Why:** the namespace is how publishers say what an episode has beyond one audio file: other
  versions (video, smaller audio), chapters, clips they chose, the people in it, a trailer, how to
  support them. We read three of its tags today and drop the rest at parse time, so nothing
  downstream can use them, and a later feature has no history to start from.
- **How:** a lossless capture of the namespace at parse time beside typed fields for the tags we
  act on; then the features in two waves (§4 and §5), each its own change.

## Problem statement

The RSS parser (`src/podcast_scraper/rss/parser.py`) reads, of the namespace:

- `podcast:transcript` (`find_transcript_urls`, `parser.py:143-170`). Used: a usable publisher
  transcript (VTT/SRT) replaces our transcription and diarization
  (`publisher_transcript_choice`, `workflow/episode_processor.py:5314`;
  `use_publisher_transcripts`, `config.py:1232`).
- `podcast:person`, item level only, name and role
  (`extract_episode_people_stated`, `parser.py:832`). The one consumer is speaker detection, and
  only for the host role (`apps/common/.../speaker_stage/detection.py:386-394`). `img`, `href`,
  `group`, guests and the channel-level element are dropped.
- `podcast:license` (`rss/licence.py:241`), shown on the Player's licence pages, gating nothing.

Everything else in the namespace is dropped. The enclosure is the first element whose tag ends in
`enclosure` and has a `url` attribute (`find_enclosure_media`, `parser.py:179-195`), so
`podcast:alternateEnclosure` (its address is in a child `podcast:source`) is skipped by
construction. A repo-wide search over `src`, `apps/player/src`, `apps/player/web/src` and
`apps/common/src` finds no reader of any other `podcast:` tag (2026-11-30).

### What our feeds carry (measured 2026-11-30)

All 80 corpus feeds fetched; 79 answered (Round Table China failed mid-read on the second run).
Counts are over what each feed lists now (feeds expose their recent items, not the whole back
catalogue), by a regex over the XML.

| Tag | Feeds | Occurrences | Example |
| --- | --- | --- | --- |
| `transcript` | 17 | 5,645 | `type`: vtt 2,750, text/plain 1,355, application/srt 1,313, x-subrip 128, html 50, json 49 |
| `locked` | 19 | 19 | `<podcast:locked owner="…">no</podcast:locked>` |
| `guid` (channel) | 10 | 10 | one seen is a UUIDv7, not the UUIDv5 the spec asks for |
| `episode` | 7 | 1,080 | `<podcast:episode>12</podcast:episode>` |
| `season` | 5 | 430 | `<podcast:season>2</podcast:season>` |
| `medium` | 5 | 5 | all `podcast` |
| `txt` | 5 | 24 | `purpose="ai-content"` `false`; `purpose="verify"` |
| `person` | 4 | 202 | `role="Host" href="…" img="…"` (Complex Systems 188) |
| `funding` | 4 | 4 | `url="https://www.patreon.com/…"` "Support this Podcast" |
| `alternateEnclosure` + `source` | 3 | 308 | BizNews, Business of Africa: `audio/x-m4a` "Low quality" 28 kbps (189); The Every Podcast: HLS video (119) |
| `license` | 3 | 3 | one value is a person's name, not a licence id |
| `updateFrequency` | 3 | 3 | `rrule="FREQ=MONTHLY;INTERVAL=1"` |
| `location` | 2 | 38 | `rel="creator" geo="geo:-1.30,36.83" osm="R9185096" country="ke"` |
| `podping` | 2 | 2 | `usesPodping="true"` |
| `image` | 1 | 127 | `aspect-ratio="16/9"` (The Every Podcast) |
| `images` (deprecated) | 1 | 17 | `srcset="… 3000w"` |
| `chapters` | 1 | 49 | In Moscow's Shadows (Buzzsprout); JSON with `startTime` and `title` |
| `contentLink` | 1 | 6 | "Watch on YouTube" |
| `soundbite` | 1 | 4 | `startTime="1180.0" duration="55.0"` |
| `trailer` | 1 | 1 | Disrupting Japan |
| `value` / `valueRecipient` | 1 | 1 | a placeholder address |

Not seen in any feed: `integrity`, `socialInteract`, `podroll`, `remoteItem`, `liveItem`,
`block`, `chat`, `publisher`.

Classic tags beside them: `itunes:episode` is already read (`_extract_episode_number`,
`parser.py:683`); `itunes:season` and `itunes:episodeType` are not. Nine feeds carry no
season/episode/episodeType at all (among them The Pragmatic Engineer, Dwarkesh, Lenny's).

## Goals

1. Keep every `podcast:` element a feed carries, at the level it was found (show or episode),
   with nothing lost, so any later feature can use it without another fetch.
2. Typed fields for the tags with a use in §4 and §5.
3. Existing features better with what feeds already say (§4).
4. A short list of new features the tags make possible, ordered by what our feeds carry (§5).

## Non-goals

- Value-for-value payments (`podcast:value`, Lightning). One feed, a placeholder address; an
  app-store and payments question first.
- Live items, chat, social comments, podroll, publisher feeds: no feed of ours carries them. The
  lossless capture keeps them if one starts.
- Writing the namespace (we are a reader, not a host).
- Video playback itself: the video analysis covers it; this RFC only reads its alternate
  enclosures.
- Any relabel, re-transcription or LLM pass over prod (the prod corpus rule).

## Constraints and assumptions

- **Ids do not change** (ADR-169). `feed_id` stays the hash of the normalised feed URL
  (`metadata_generation.py:396-412`); `podcast:guid` is stored beside it, never in place of it.
- **The store is the database.** This lands after, or with, the corpus cut-over (E06). A show is
  a `corpus.sources` row and an episode a `corpus.content_items` row; each has a `type_attrs`
  JSONB for the fields only displayed (`db/corpus_rows.py`, DECISIONS rule 16; ADR-181). The
  pipeline still writes the episode metadata JSON it imports from (`EpisodeMetadata`,
  `FeedMetadata`, `metadata_generation.py`), so the parser's output goes there first and the
  importer carries it into the rows.
- **Back catalogue.** Most feeds list recent items only, so tags for older episodes are not in
  the feed any more. A backfill reads what the feed lists now; older episodes keep what they have.
  Re-reading a feed is deterministic and calls no model.
- **Feeds lie a little.** A licence that is a name, a guid that is the wrong UUID version,
  `season 0`. Every typed field keeps the raw value beside the parsed one and a parse status.

## Design

### 1. Capture: the whole namespace, lossless

At parse time, every element in the namespace URI `https://podcastindex.org/namespace/1.0`, on the
channel and on each item, is kept as a list of records `{tag, attrs, text, children}` (children
the same shape, for `alternateEnclosure`/`source`/`integrity`, `value`/`valueRecipient`,
`podroll`/`remoteItem`, `liveItem`). Order is kept. Unknown future tags are kept the same way.

- Channel-level: a `podcast_ns` block on `FeedMetadata` and in `show.json`.
- Item-level: a `podcast_ns` block on `EpisodeMetadata`.
- Caps: 64 KB per episode block, element text cut at the spec's own maxima (4,000 for `txt`).
- Classic tags beside it: `itunes:season`, `itunes:episodeType` and `itunes:new-feed-url` are
  read too (the first two for §4.4, the last for §4.6).

### 2. Typed fields (the ones a feature reads)

| Field | From | Level |
| --- | --- | --- |
| `alternates[]`: type, length, bitrate, height, lang, title, rel, codecs, default, sources[uri, contentType], integrity | `alternateEnclosure` | episode |
| `chapters_url`, `chapters_type` (+ the fetched JSON, §5.1) | `chapters` | episode |
| `soundbites[]`: start, duration, title | `soundbite` | episode |
| `season` {number, name}, `episode` {number, display}, `episode_type` | `podcast:`/`itunes:` | episode |
| `people[]`: name, role, group, img, href, level | `person` | show and episode |
| `images[]`: href, alt, aspect_ratio, width, height, purpose | `image` (and `images` srcset, deprecated) | show and episode |
| `content_links[]`: href, text | `contentLink` | episode |
| `podcast_guid`, `locked` {value, owner}, `medium`, `new_feed_url` | `guid`, `locked`, `medium`, `itunes:new-feed-url` | show |
| `funding[]`: url, text | `funding` | show and episode |
| `location[]`: name, rel, geo, osm, country | `location` | show and episode |
| `update_frequency` {rrule, text, complete}, `uses_podping` | `updateFrequency`, `podping` | show |
| `trailers[]`: url, pubdate, length, type, season, title | `trailer` | show |
| `txt[]`: purpose, text | `txt` | show and episode |
| `transcripts[]` gains `language`, `rel` | `transcript` | episode |

The person rule from the spec: item-level people replace channel-level people for that episode.

### 3. Storage

- **The pipeline's metadata:** optional `podcast_ns` on `FeedMetadata` and `EpisodeMetadata`
  (`rss/podcast_ns.py`: `{"elements", "fields"}`). `SCHEMA_VERSION` stays 1.2.0: the fields are
  optional and readers that ignore them are unchanged.
- **The rows (`corpus_rows.py`):** the lossless block and the typed fields that are only displayed
  go into `type_attrs`: `sources.type_attrs.feed_podcast_ns` for the channel (named like the
  other feed keys there), and `content_items.type_attrs.podcast_ns` for the item.
- **Operator view:** the Workbench show rail and the graph's show node list a show's tags
  (`PodcastingTagsPanel.vue`, from `GET /api/corpus/feeds`: `podcast_ns`,
  `podcast_ns_episode_tags`); Studio builds from the same viewer source, so it shows the same. The few a screen filters or joins on get a
  column in a `corpus_NNNN` migration (ADR-184), when a later step needs them, not in step 1:
  candidates `sources.podcast_guid`, `sources.medium`, `content_items.season`,
  `content_items.episode_number`, `has_video` and `has_chapters` beside the existing flags.
- **Ids:** `natural_id`, `raw_feed_id` and `slug` are untouched (ADR-169).
- **API:** the catalog rows (`server/corpus_catalog.py`) and the Player's podcast and episode
  items gain the typed fields a screen needs, nothing more.

### 4. Existing features, made better

Ordered by what our feeds carry and how little it takes.

1. **Downloads and mobile data: the smaller audio.** BizNews and Business of Africa list a 28 kbps
   `audio/x-m4a` "Low quality" version of every episode. Decided 2026-11-30 (Player PRD-049,
   "Audio versions"): a Device setting "Smaller audio when the show offers it" (Never default, On
   mobile data, Always) for streaming and downloads, and a per-episode version choice in the
   player. Same clock as the main file, measured on 4 episodes of both shows (0 ms offset). The
   API half is done: `AudioSourceResponse.alternates` and `has_video` (commit 026bac46f); episode cards carry `has_video` too (`AppEpisodeSummary`, from the catalog row's alternates).
2. **Transcripts.** Use `language` to pick the right file when there are several (RFC-124/130);
   add `text/plain` (1,355) and `application/json` (49; the namespace's JSON transcript can carry
   speakers) to what `choose_transcript_url` can normalise, after measuring their quality as the
   VTT path was; treat `application/srt` as SubRip.
3. **People.** Read guests and the channel-level hosts, and `img`/`href`: a guest named by the
   publisher feeds the roster as hosts do today; a person page gets the publisher's photo and
   link before Wikipedia's. Measure guest roles as host roles were (6 of 6, 2026-10-24).
4. **Seasons and numbers.** "S2 · E12" on episode rows, the show page grouped by season where a
   show has them, `trailer`/`bonus` episode types marked (the classic `itunes:` tags are in many
   more feeds than the `podcast:` ones).
5. **Artwork.** `podcast:image` with `aspect-ratio="16/9"` or `purpose="banner"` is the show
   page's banner (the header now blurs the square cover); `width` picks the size to download
   instead of the original up to 3000² (`utils/corpus_artwork.py:63`).
6. **Feed identity.** Store `podcast:guid` and `itunes:new-feed-url`; a feed that moves is the
   same show (today a new URL is a new `feed_id`). How a move rewrites the URL without changing
   the id is its own small design (an alias table), not in this RFC's first change.
7. **Licence and provenance.** Check `podcast:license` against the namespace's licence list and
   mark an unknown value instead of showing it as a licence; show `podcast:txt
   purpose="ai-content"` and `locked` beside the licence as the publisher's own statements.
8. **Fetch schedule.** `updateFrequency` (a monthly show) and `podping` say when to look:
   per-feed intervals on the scheduler (today one global cron, `server/scheduler.py`).
9. **Medium.** A feed whose `medium` is `music`, `audiobook` or a list type is flagged at add
   time instead of being transcribed as a podcast.

### 5. New features the tags make possible

1. **Chapters** (`chapters`, 1 feed now, common on Buzzsprout/Transistor/Fountain-hosted shows): a
   titled section list on the episode page and in the player, Step by chapter, a chapter row in
   the car; and an evaluation set for free: the publisher's chapter starts against our insight
   starts (`player/insights.ts:229`). Same clock caveat as alternate enclosures (ads inserted).
2. **The show's own clips** (`soundbite`): a "picked by the show" clip beside our Moments and short
   listens, marked as the publisher's, not grounded in an insight.
3. **Watch on …** (`contentLink`): a link out to the episode's video when it is elsewhere
   (YouTube), which is where most shows' video lives (The Pragmatic Engineer's, for one, is
   linked only in its show notes).
4. **Video** (`alternateEnclosure` with a video type): the video analysis; this RFC gives it its
   data.
5. **Start here** (`trailer`): a show's trailer as the first thing to play for someone who does
   not follow it yet (Discover, the show page).
6. **Support the show** (`funding`): a link on the show page. App Store rules on external links
   for donations to be checked before it ships on iOS.
7. **Places** (`location`, 2 feeds): where a show is made or what it is about, beside the KG's
   place entities; a filter in Discover. Low until more feeds carry it.

### 6. Order of work

1. Capture (§1), the typed fields (§2) and the rows (§3) for every new and re-run episode; then the
   prod backfill (§7). Nothing visible; everything after reads it. Public repo only.
2. The smaller audio for downloads (§4.1) and alternate enclosures in the episode API (feeds the
   video work).
3. Seasons and numbers (§4.4), artwork banners (§4.5), people (§4.3).
4. Chapters (§5.1), then the show's clips (§5.2), Watch on (§5.3), Start here (§5.5).
5. The rest when a feed's use makes them worth it.

**Cutoff for Player 1.2** (the operator, 2026-12-01): 1.2 holds steps 1 and 2 and the video work.
Steps 3 and 4 move to Player 1.3 (`apps/player/docs/wip/BACKLOG-1.3.md`), in the order seasons and
numbers, Start here, Watch on, the show's clips, chapters, people; the banner is mostly served by
the episode-art banner already (UXD-033). Their data is stored by step 1 and migration 0063, except
the chapter files, which are fetched. Why the cut: every public module they touch (the app API
models, the catalog rows, the feed parser) is in the code the change gate fingerprints for 0055 and
0063, so an edit before the cut-over has applied both re-stales their outcomes; after it their
records close and the gate stops comparing code.

### 7. The prod backfill (a migration on rows, RFC-135)

The episodes already in the corpus get their tags by a row migration in the `upgrade` framework
(RFC-135): ledger, a dry run as the apply rolled back, verify by SQL assertions, receipts and an
undo, run as `migrator` under the corpus lease, with the outcome table, an independent review and
the operator's go before it runs on prod.

- **Its evidence is the feeds, fetched again.** The corpus does not keep the raw RSS of past
  fetches; the RSS conditional cache (`rss/feed_cache.py`), where enabled, holds only each feed's
  latest body. So the migration's plan step reads each source's feed once (HTTP GET, no model, no
  DGX), parses the namespace with the step 1 parser, and matches items to rows by the item `<guid>`,
  else by the id `generate_episode_id` derives for an item without one: together that is the
  `external_item_id` the row holds (record 0063, step 4). The fetched bodies and their
  hashes are kept with the run, so the apply, the verify and an undo work from that stored copy,
  not a second fetch. This is new ingest of fields we never stored, not a correction of stored
  data; the operator's rule for prod fixes (stored evidence only) is named here so the go covers it.
- **Writes:** `sources.type_attrs.feed_podcast_ns` and `content_items.type_attrs.podcast_ns` (merge,
  never replace other keys), one receipt per row with the before value.
- **Reach:** only the items a feed still lists. The plan reports, per source, items matched,
  items in the corpus the feed no longer lists (left as they are) and feed items not in the
  corpus (ignored: adding episodes is ingestion's job).
- **Verify:** every touched row has the block; no row outside the plan changed; no other
  `type_attrs` key changed (SQL over the receipts).
- **Derived surfaces:** none in step 1; nothing reads the block yet. A later step that reads it
  says which views or index rows it needs refreshed.

## Proof

- Parser tests on real feed fixtures for each tag in the table (the feeds named there), including
  the bad values (a name as licence, a UUIDv7 guid, `season 0`).
- The backfill's dry run (§7) reports per feed: tags found, items matched, items not listed any
  more, fields that failed to parse.
- `corpus_rows` tests: the block lands in `type_attrs` and no existing key moves.
- Each §4/§5 change carries its own tests and, for the Player, its screen checks.

## Rollout and rollback

- Fields are optional and additive: a reader that ignores them is unchanged. The backfill undoes
  from its receipts (RFC-135); the capture is rolled back by reverting the parser change.
- Each feature ships behind its own change and can be turned off without touching the capture.

## Risks

- **Clock alignment:** chapters, soundbites and alternate files are on the publisher's clock; with
  dynamic ad insertion our transcript's clock can differ. The existing `audio_time_map` covers
  the main file only.
- **Size:** a feed with long `txt` or many `person` elements grows every episode file; the caps
  in §1 bound it.
- **Quality:** feeds misuse tags (seen above); typed fields keep the raw value and a status.
- **Store policy:** funding links and any payment flow on iOS.

## Proposed ADRs

- The `podcast_ns` block: lossless capture of the namespace at both levels, its caps, and that
  typed fields derive from it.
- Feed identity: `feed_id` stays the URL hash; `podcast:guid` and `new-feed-url` alias it.

## Not covered yet

- The JSON transcript and SRT quality measurements (§4.2) and guest-role accuracy (§4.3).
- Whether chapters and soundbites line up with our transcript on shows with inserted ads.
- Round Table China's tags (its feed failed to read on the second run).
- How many of our episodes the backfill reaches: feeds list recent items only, so the older part
  of each back catalogue keeps no tags unless a feed lists it again.
- Where the podcast type module's own fields belong if they move out of `corpus_rows.py`
  (ADR-181): this RFC writes where the podcast fields are written today.
- `podcast:images` is deprecated; how many feeds still use it beyond the one seen.
- App Store guidance on donation links.
