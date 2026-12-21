# App validation corpus (`v3`) — full-fidelity synthetic corpus

A **committed** corpus that is **schema-current and full-fidelity** — built to be swappable for a
real corpus: fire the app (and the MCP server, and the search/graph capabilities) against it and
everything works, offline, with no pipeline and no ML **to read it**. It began as the consumer
Learning Player e2e fixture and was realigned (RFC-097) so every read surface — player, viewer,
`GET /api/*`, the MCP tools, search, graph — has real data of the current shape.

> **Reading needs nothing; regenerating summaries needs a model.** Until 2026-08-16 this file said
> the corpus was built "with no pipeline and no ML", full stop. That was true of the *build* — and
> is exactly why every committed `summary.raw_text` was the transcript's opening greeting
> ("Welcome back to Singletrack Sessions. Today we're talking about…") rather than a summary, so
> the fixture exercised none of the summarization the product actually runs. Summaries and episode
> durations now come from a **real pipeline run** (Deepgram nova-3 ASR + the LiteLLM gateway for
> summary/GI/KG) and are committed as data. Consumers are unaffected: still no pipeline, no ML, no
> network. See `--pipeline-run` in `scripts/build_app_validation_corpus.py`.

- **What it is:** 14 shows (`p01`–`p14`), 1-6 episodes each, every one `ready` with a transcript, GI
  insights, KG topics/people, **diarization diagnostics**, and per-episode + corpus-scope
  enrichments. Sorted keys, stable content-hash episode ids and fixed dates, so a rebuild from the
  same inputs yields the same tree.
- **Why 55 and not 36:** it used to be 36. `--max-episodes-per-feed` defaulted to 4 and took the
  first four of each show, so `p02_e05`, `p05_e05`, `p06_e05` and `p06_e06` had transcript, audio
  and ground truth and were in no build — including the corpus's only single-speaker episode and
  its only code-switching one. The default is gone; the flag remains for building something
  smaller on purpose. The last five are p01's counterparts in other languages: `p10`
  (es), `p11` (it), `p12` (fr), `p13` (de) and `p14` (pt). Taking `p10` as the example —
  same trail-building show, same host, one episode — added so the corpus carries a
  non-English feed. Its analysis layer is ENGLISH like every other episode's (D-38), so
  its topics and summary sit in the same token space; only the transcript, title and
  `language` are Spanish.
- **A rebuild is safe now, and it was not before (2026-10-01).** Real summaries used to exist in
  exactly one place — the built `metadata.json`, an OUTPUT — so running the builder without
  `--pipeline-run` silently replaced 38 of them with the transcript's opening line, and the only
  way back was another Deepgram + LLM run over the whole corpus. That happened during the
  multilingual arc and cost a `git checkout` of this directory, which then also reverted an
  unrelated migration applied to the same files.

  Those summaries are committed as INPUTS now, under `tests/fixtures/pipeline-summaries/v3/`, and
  the builder replays them. Verified: a plain `python scripts/build_app_validation_corpus.py`
  reproduces all 45 summaries exactly (38 replayed + 7 authored, 0 stand-ins). Precedence is
  authored ground truth → a live `--pipeline-run` → the captured replay → the stand-in, and the
  stand-in is now a BUILD FAILURE rather than the expected output: an episode reaching it has
  neither an authored nor a captured summary, which is a real gap whatever flags were passed.

  **The loop, in two commands.** A real run is rare and expensive; replaying it is neither.

  ```bash
  # ONCE, after a genuine pipeline run — turns its output into committed fixture inputs
  python scripts/build_app_validation_corpus.py --pipeline-run <run-dir> --capture-summaries
  git add tests/fixtures/pipeline-summaries/      # this is the step that closes the loop

  # EVERY time after that — no GPU, no run, no loss
  python scripts/build_app_validation_corpus.py
  ```

  Supplying `--pipeline-run` WITHOUT `--capture-summaries` is allowed and prints a reminder: those
  summaries exist only in this build's output, which is how 38 of them were lost once.

  Durations are unaffected either way — they are measured from the mp3s by `build_corpus_feeds.py`,
  not from a run.
- **Summaries:** **38 of 45 are real pipeline output**; the other seven are AUTHORED ground truth.
  `p06_e05` and `p06_e06` are 44 and 46 words, so their only sentence long enough to survive
  excerpt filtering is also the transcript's opening — an echo is structurally guaranteed and no
  model can do better. `p10_e01` is authored for a different reason: it is hand-made, so no
  pipeline run covers it, and the stand-in path fed English excerpt filtering Spanish text —
  which produced three bullets that were the transcript's first three lines, sponsor read
  included. Their summaries are hand-written in
  `ground-truth/v3/ground_truth/`, and authored beats generated there for the same reason gold
  beats silver. Zero stand-ins.
- **`p01_e02` is no longer an exception.** It used to keep a stand-in: the #1386 guard rejected any
  summary containing `"braking earlier"`, and this episode is *about* braking technique. That
  fragment rule was replaced (2026-08-16) with whole-sentence copy detection, so a correct summary
  now passes — confirmed by running `_looks_copied_from_example` over the committed text
  (returns `None`; the verbatim style example returns `1.0`). `FIXTURES_SPEC.md` §8 has the detail;
  [#1671](https://github.com/chipi/podcast_scraper/issues/1671) still tracks the wider question of
  fixtures quoting prompts.
- **Versioned:** laid out under `v3/`, matching `tests/fixtures/FIXTURES_VERSION` (`v3`).

## Media / audio — NOT in this tree

This corpus carries every artifact **except the audio bytes**. That split is deliberate (audio is
large and shared across fixture consumers), and it is the single most confusing thing about this
directory — so, explicitly:

| | Where | Note |
| --- | --- | --- |
| Episode audio | `../audio/<FIXTURES_VERSION>/<episode_id>.mp3` — currently `../audio/v3/` | One file per episode id, covering **all** episodes in this corpus. Versioned: **check [`../FIXTURES_VERSION`](../FIXTURES_VERSION) first.** |
| How it reaches a client | `make serve-e2e-mock` (loopback `:18765`, serves `/audio/<episode_id>.mp3`) or the [`docker/mock-feeds/`](../../../docker/mock-feeds/README.md) nginx sidecar on the compose network | Both simulate a real podcast host: RSS + episodes + audio. |
| Everything about the fixture trees | [`../README.md`](../README.md) | Its title — *Offline Podcast Fixtures (RSS + Transcripts + Audio)* — is the map. |

**`content.media_url` in this corpus is currently a placeholder data URI that no browser can
decode.** It is not a real enclosure and it is not the audio above; the consumer Playwright suite
works around it with a route stub. Rewiring it to the mock host is
[#1618](https://github.com/chipi/podcast_scraper/issues/1618).

> Do not synthesise audio for this corpus. It already exists in `../audio/v3/`. An agent that
> searched only inside `v3/` on 2026-08-13 concluded otherwise and hand-built an MP3 encoder before
> being stopped — the reason this section exists.

## Schema — current, not loose (changed in the realignment)

Unlike the older loose synthetic shape, `v3` emits the **current** artifact schemas:

| Artifact | `schema_version` | Notes |
| --- | --- | --- |
| GI (`*.gi.json`) | `"3.1"` | Insight `{text, episode_id, grounded, insight_type ∈ (claim/observation/recommendation), position_hint}`, Topic `{label}`, MENTIONS + ABOUT edges, Quote provenance (`char_start/char_end/timestamps/transcript_ref`). |
| KG (`*.kg.json`) | `"2.0"` | Episode `{podcast_id, title, publish_date}`, Topic `{label, slug}`, MENTIONS edges, `extraction.model_version = "provider:synthetic-validation-corpus-v1"`. |

## Layout

```text
v3/
  feeds/<show>/run_*/metadata/<ep>.{metadata,gi,kg}.json
  feeds/<show>/run_*/metadata/<ep>.speakers.diagnostics.json   # diarization: talk-share, roster
  feeds/<show>/run_*/metadata/enrichments/<ep>.insight_{density,sentiment}.json
  feeds/<show>/run_*/transcripts/<ep>.{txt,segments.json}
  enrichments/                    # corpus-scope (RFC-088 envelopes)
    topic_similarity.json  topic_consensus.json  topic_theme_clusters.json
    topic_cooccurrence_corpus.json  temporal_velocity.json  grounding_rate.json
    guest_coappearance.json  run_summary.json
  search/
    topic_clusters.json           # committed (Profile interests picker + cluster ops)
    metadata.json                 # committed index metadata
    lance_index/                  # NOT committed — built at test setup (offline MiniLM)
  .viewer/enrichment_{health,status}.json
  sources/news_article/<source>/run_*/metadata/<stem>.{metadata,kg}.json   # news items (below)
  sources/news_article/<source>/run_*/transcripts/<stem>.txt               # the body, never served
```

### Diarization diagnostics (`*.speakers.diagnostics.json`)

Every episode carries one — `summary.num_speakers`, `summary.exposed[]` (per-speaker
talk-share fraction + host/guest role), `voice_census`, `unattributed_talk_share`. This is
what the MCP `episode_speaker_roster` / `episode_digest` tools read (there is no HTTP route for
it), and it's the gap that drove the realignment.

## The search index is built, not committed

`search/lance_index/` is **not** in git — no binary lance blob, no lance-format-version
coupling. The test layers below build it at module setup via
`podcast_scraper.cli index-two-tier --output-dir <corpus>` (offline, cached MiniLM), and skip
cleanly if the embedding model isn't available (model-less unit CI). It runs fully in the ML
tier / locally.

The build reads corpus database rows, not the files, and needs `PODCAST_DATABASE_PIPELINE_RW_URL`
(without it: `NoCorpusDatabase`). The corpus is imported first: `cli db upgrade --plane player`,
then `cli db import-corpus --root <corpus> --unlisted public` (a fixture show is public).
`make build-app-validation-index` does both in a
throwaway database (`scripts/tools/dev_db.py`; outside CI it refuses when `PODCAST_DATABASE_URL`
is set). `scripts/tools/count_indexed_episodes.py` counts podcast episodes only: news articles
are indexed by the news build and are not recorded in `search/metadata.json`.

## Regenerate

```sh
.venv/bin/python scripts/build_app_validation_corpus.py   # metadata + GI/KG + diarization
make enrich CORPUS=tests/fixtures/app-validation-corpus/v3 # corpus-scope + per-episode enrichers
```

Prefix both commands with `HF_HUB_OFFLINE=1` — the build is deterministic and must not reach
the network for models.

**The committed corpus is a rebuild followed by the realign** (2026-10-13). Until then a rebuild
did not reproduce it (2026-10-11: 153 files differ — later fixes lived only in the committed files),
so corpus-wide corrections were MIGRATIONS of the committed files. On 2026-10-13 the corpus was
rebuilt from the builder (rebasing onto main's D-44 English analysis of translated episodes) and
the realign applied on top; a second realign changes nothing. To regenerate, one command:

```sh
make regen-fixtures            # dry run: added / changed / removed files vs the committed corpus
make regen-fixtures WRITE=1    # copy added + changed files in; removed ones are listed, not deleted
```

`scripts/tools/regen_app_fixture.sh` runs exactly the steps below, checks the second realign, and
counts a file as changed only when its content changed (an enrichment run's timestamps, run ids
and run-log lines alone are not a change). On an up-to-date fixture it reports 0 / 0 / 0
(2026-10-17). By hand:

```sh
S=$(mktemp -d); cp -R tests/fixtures/app-validation-corpus/v3 $S/v3
rm -rf $S/v3/search/lance_index
HF_HUB_OFFLINE=1 .venv/bin/python scripts/build_app_validation_corpus.py --output $S
.venv/bin/python scripts/tools/realign_fixture_gi.py --corpus $S/v3 --apply  # GI + envelopes
.venv/bin/python scripts/tools/realign_fixture_gi.py --corpus $S/v3          # must change 0
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m podcast_scraper.cli enrich --output-dir $S/v3 \
  --only grounding_rate,guest_coappearance --corpus-only --force   # the corpus enrichers on GI
# then copy the changed files back into tests/fixtures/app-validation-corpus/v3
```

The translated shows' captured ad-free files (`tests/fixtures/pipeline-renders/v3`) are re-derived
where ad detection lives: it is an installed extension's, not public's.

`realign_fixture_gi.py` grounds every insight in the transcript line that says it (ADR-165):
insights are claims (no questions, greetings, sponsor reads, connective templates or host
prompts), chosen speaker-balanced and topical first; a translated episode is grounded in its
English ad-free turns (D-44), as the builder builds its GI, and its quotes carry translation
provenance. It is idempotent — a second `--apply` changes nothing.

A translated line is judged through its English: the English render's sentences inside the line's
time span (the renders are on the source timeline, below). Until 2026-10-12 only an opening stretch
was paired, so the translated shows' later episodes kept nothing but connective templates as
insights ("Before we get into it —", "And it ties into what we cover today"); the filler rules
(`build_synthetic_validation_corpus._FILLER_MARKERS`) also carry the renders' paraphrases of those
templates, and the host's closing "<guest>, thanks for the conversation." in every show. 62
insights in 42 episodes were replaced with the episode's next claims.

**No ad in a short listen** (2026-10-12). Two fixture faults made clips play ads, both fixed:

- The translated shows' (p10-p14) English renders were captured from a pipeline run on other
  audio, so their timings (a 1,710 s timeline) disagreed with the episode's source segments and GI
  quotes (a 294 s grid). A clip cut from the render at a quote's time played the wrong line —
  "Start at strava.com/podcast" for a point about drainage. The builder now puts a replayed render
  on the source timeline (`retime_english_render`: sentence -> source segment through
  `translation.json`'s turns; text untouched), and the committed corpus was migrated:

  ```sh
  .venv/bin/python scripts/tools/retime_fixture_english_renders.py          # dry run
  .venv/bin/python scripts/tools/retime_fixture_english_renders.py --apply  # start/end only
  ```

- The break lead-in ("We'll be right back after a short ad break") was an insight in all five
  translated shows: the builder's ad filter was English-only. `is_ad_copy` now knows it in each
  language here, and `realign_fixture_gi.py --apply` replaced those five with the episode's next
  claim.

The app side (clips stop at an ad wherever the corpus comes from) is
`server/app_moments.build_clip` with `app_episode_search.episode_ad_spans`.

**Topics are natural** (2026-10-12). An episode carries its ground-truth topics and the topics a
real pipeline run extracted from its transcript — nothing else. The builder used to STAMP two
"shared umbrella" topics (lifelong learning, expert interviews) on every episode and two
"cross-cutting" ones on every show (risk management on 12 of 14), so test themes would overlap;
they made every count-ranked surface in the app lead with topics on 100% of episodes, which real
data never has (prod, read-only 2026-10-12: the most common topic is on 1.0% of 3,528 episodes).
The committed files were migrated, and the builder no longer stamps:

```sh
.venv/bin/python scripts/tools/drop_stamped_fixture_topics.py            # dry run
.venv/bin/python scripts/tools/drop_stamped_fixture_topics.py --apply    # KG, GI, bridge + the
                                                                          # builder's 4 enrichments
HF_HUB_OFFLINE=1 .venv/bin/python -m podcast_scraper.cli enrich --output-dir \
  tests/fixtures/app-validation-corpus/v3 --only topic_cooccurrence_corpus \
  --corpus-only --force                                                   # the framework's one
make build-app-validation-index && \
  make build-validation-topic-clusters CORPUS=<public>/tests/fixtures/app-validation-corpus/v3  # themes, the extension's Makefile
```

The tool re-authors the four enrichments the builder writes (`temporal_velocity`,
`topic_theme_clusters`, `topic_similarity`, `topic_consensus`) with the builder's own functions,
over every topic each episode's KG carries — ground truth and extracted, as production counts
them. They stay deterministic (`computed_at` 2026-01-01; the framework's `temporal_velocity`
embeds a wall-clock `now`, which is why the builder authors it). The builder now counts the
same topics (it counted the ground truth alone before). Still 57 topics are shared by two or more shows; the
themes (82) cluster them, none covering every episode.

**Storylines** (`enrichments/topic_theme_clusters.json`, 2026-10-11) come from
`build_app_validation_corpus.STORYLINES`: three DISJOINT storylines of four topics each (the app maps a
topic to one storyline). *Managing risk across domains* (since 2026-10-12: risk management, systems thinking, correlated
bets, decision making under uncertainty — the last two replacing two stamped topics) and
*Second-order effects* have grounded clips
(a reel and a seven-day path each); *Building trails that last* has none, so the reel and Learn doors
are proven to stay away. Regenerate the file from the committed graphs with the builder's own
functions — it refuses if an existing storyline would change:

```sh
.venv/bin/python scripts/tools/regen_fixture_storylines.py            # dry run
.venv/bin/python scripts/tools/regen_fixture_storylines.py --write
```

The generator reuses the viewer generator's construction helpers
(`scripts/build_synthetic_validation_corpus.py`: `build_gi`, `build_kg`,
`parse_diarized_segments`, …) so GI/KG can't drift from what the readers expect.

**The shape this corpus targets** (from the 2026-09 full-fidelity realignment — check against
these before assuming a validation failure is a generator bug):

- **GI `schema_version` "3.1"** — Insight carries `episode_id`, `insight_type`
  (claim / observation / recommendation) and `position_hint`; Episode matches the v3
  `additionalProperties: false` shape and carries `feed_id`; insights carry `ABOUT` topic edges.
- **KG `schema_version` "2.0"** — Episode is `{podcast_id, title, publish_date}`; Topic carries
  `slug`; the edge is `MENTIONS`, not the older `RELATES_TO`; extraction `model_version` is
  `provider:…`.
- `topic_theme_clusters` v1.1.0 carries the `super_theme_id` / `super_theme_label` rollup.

**The two-tier search index (`search/lance_index/`) is built at test setup and is NOT
committed.** A stale one left behind here gets copied into the e2e corpus and silently indexes
the wrong episode count — that failure presents as a search bug and is not one.

## News items (`sources/news_article/`)

Seven invented news items over two invented sources, written by
[`build_news_items.py`](build_news_items.py) (run it from the repo root; it rewrites
`v3/sources/news_article/` and `publishers.fixture.yaml`). Each follows the accepted item contract
([`news-item-1.0.md`](../../../docs/architecture/corpus/news-item-1.0.md)); each KG file is KG 3.0,
validated strictly when built. The names and domains are invented (RFC-134 §12).

| Source | Item | What it covers |
| --- | --- | --- |
| Daily Example (one publisher, RSS; translates, `translate: true`) | `risk-desks` | `serveable: summary`, analysis, a byline, the podcast topic `risk-management`, mentions the podcast guest Skanda Amarnath |
| | `soil-report` | `serveable: metadata`, paywalled, `text_status: teaser` (no summary: not the whole text), two bylines |
| | `withheld` | `serveable: none`: it must appear on no surface |
| | `mercados` | Spanish, opinion, translated (its summary is English) |
| Link Board (an aggregator, JSON API; does not translate) | `wire-reliability` | links to Other Wire's domain: the publisher comes from `publisher_id` (and its domain); a roundup (`news_article.roundup`) |
| | `trail-video` | links to an unknown domain: no publisher, so the item names its `site`; `text_status: video` (no summary) |
| | `untranslated` | German and not translated: `unusable: true` (`translation_off`); like `withheld`, it must appear on no surface, and its title `UNUSABLE-ITEM-TITLE` is checked for |

Every body holds `NEWS-BODY-MARKER-<n>`, which no served response may contain (RFC-134 §10).
Podcast reads leave `sources/` out (RFC-134 §5), so the podcast counts in this README (55 episodes)
do not include these items. The e2e server is given `publishers.fixture.yaml` as its publisher
registry.

**News in themes and storylines** (2026-11-18, the news release's piece J). The grouping files
carry the news fields Common's builders write (Common `news-themes` 0a5ab13, run by the database
session over a copy of this corpus with `publishers.fixture.yaml` and the `news_aux` topic rows):

- `search/topic_clusters.json`, schema 3: `news_item_ids` on every member (`[]` where none),
  `news_members` on every theme (all `[]` here), and the top-level `news_topic_count` /
  `news_topics_in_themes`. `tc:risk-management`'s member `topic:management-risk` names
  `risk-desks`, `mercados` and the `withheld` item (a theme may name a `serveable: none` item; no
  surface shows it); `tc:reliability` names `wire-reliability` and `tc:soil-erosion` names
  `soil-report`.
- `enrichments/topic_theme_clusters.json`, schema 2: `news_item_ids` per member, `news_count` /
  `news_scores` per storyline (`thc:managing-risk`: `risk-desks` and `mercados`, 1.5 each), and
  `data.news`.

Only those fields were taken from the rebuilt files: the rebuild also regrouped the themes (71 for
82) and adds the storyline registry, which this corpus does not carry. Everything outside the news
fields is byte-for-byte what it was (checked by parsing both and comparing with the news fields
removed).

## The public corpus (`public/`), derived from this one

`public/` is what a public-only install keeps of `v3` (E04 step 8; the private extension's
artifacts left out). It is derived, never edited by hand:

```sh
.venv/bin/python scripts/tools/build_public_fixture_corpus.py           # after any change to v3
.venv/bin/python scripts/tools/build_public_fixture_corpus.py --check   # exit 1 when stale
```

- **What is left out:** GI and bridges, speakers (diagnostics, metadata roster, segment labels
  and the `Name:` prefix on transcript lines), the ad-free base, KG people seated as host, guest
  or speaker, and every corpus enricher but `topic_cooccurrence_corpus`. The script's docstring
  has the full rules.
- **Segment offsets are remapped** so each range still slices its own text.
- **The guard:** `tests/integration/test_public_fixture_corpus.py` fails when `public/` is stale
  or breaks a rule.
- **Not yet checked against a real public-only run** (deploy gate c). Where that run's output
  differs, the rules change.

## Used by — the tier-3 layers that rely on this corpus (for other agents)

This corpus is the shared fixture for four tier-3 layers. When you change the corpus shape,
these are what re-validate it; when you add a read surface, add a case here so it's covered.

| Layer | File | What it proves |
| --- | --- | --- |
| **Corpus invariants** | `tests/integration/test_app_validation_corpus_invariants.py` | Every enrichment artifact is present + non-degenerate (similarity has neighbours, consensus has cross-person pairs, theme clusters + super-themes form, velocity/co-occurrence/grounding-rate discriminate, sentiment has spread, a topic spans ≥3 shows). Static JSON — no index needed. |
| **Search capability** | `tests/integration/search/test_search_capability_against_fixture.py` | `structured_corpus_search` SSOT: two-tier stamping, tier filters, query classification, lift-stats shape, grounded/topic/speaker filters, + the `cluster_hits` / `consensus_pairs_for_hits` operators and two-subject `compare_subjects`. Builds the index at setup. |

Run the two index-building Python layers:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest \
  tests/integration/search/test_search_capability_against_fixture.py \
  tests/integration/test_mcp_pivot_chain_e2e.py -q
```
