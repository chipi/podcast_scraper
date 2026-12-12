---
id: 0075_insight_voice_flags
class: full
status: open
issue: none (the operator opens issues; batch 3 item 20, database's queue, 2026-12-12)
touches:
  - src/podcast_scraper/upgrade/migrations/m0075_insight_voice_flags.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0075: every served insight's voice flags are what the writer stamps from its quotes (rebuild of withdrawn 0060)

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class. Every
section is filled before the step after it starts.

Number and version: id `0075_insight_voice_flags`, `to_version` 2.8.25 (database, 2026-12-12:
"ingestion's quotes rebuild (0059's) is now 0074, 2.8.24, and your insight-flags rebuild (0060's)
is now 0075, 2.8.25, and its final measurement runs after 0074 on the clone"). Batch 3 item 20,
option (a). The work files are in [0075_insight_voice_flags/](0075_insight_voice_flags/).

## 1. Intake

- **What 0060 was.** Common's 0060 (`docs/wip/changes/0060_insight_voice_flags.md` on
  batch-3/common, withdrawn 2026-12-10, never applied on prod): every served insight's speaker and
  voice flags are what the GI writer stamps from its quotes. Its §1, restated: `speaker_voice_type`
  is the voice type under the first grounded quote (`gi/pipeline.py` `_voice_flags_for_insight`,
  :1367, through `_voice_type_for_char_range`); `surfaceable: False` when that type is in
  `VOICE_TYPE_NOT_SURFACEABLE` (commercial, unknown, unidentified; :892, :1165); `routing_tag` and
  `salience` follow `surfaceable` and `tier` (`_apply_route_and_tag`, :2220); an insight with no
  grounded quote has no voice type.
- **Order.** 0059 (now ingestion's 0074) removes and trims quotes and leaves the insights' fields
  read from them as they were; 0059 §1 rule 3: "0060 owns the voice flags". 0073 (2.8.23) changes
  segment types and, through 0072's per-voice writer, the flags of insights first quoted on its 7
  listed voices. So 0075 measures after 0073 and 0074 on a clone.
- **On rows** there is no insight `speaker` column: who said an insight is `insight_attribution`,
  derived from the quotes' `speaker_id` (`db/corpus_attribution.py`), not from the flags. 0060's
  `speaker` half has no rows counterpart; to confirm in §3 that no reader takes an insight's
  speaker from the flags.

## 2. Outcome and baseline

Wanted: on every served podcast insight, `speaker_voice_type`, `surfaceable`, `routing_tag` and
`salience` are what the writer stamps from its first supporting quote's segment.

First census, on m0068_measure before 0073 and 0074 (`census.sql`, `census_m0068.out`, 4 s;
not the baseline, which is the clone after 0074): 171,691 served insights, 133,904 untyped.
Disagreeing with the rule:

| Stored to the writer's | Insights | `surfaceable` differs |
| --- | ---: | ---: |
| untyped to `unknown` (quoted) | 516 | 516 |
| untyped to `unidentified` | 120 | 120 |
| `commercial` to none (quoted, a named voice) | 38 | 38 |
| `commercial` to none (no quote) | 53 | 53 |
| `commercial` to `unidentified` / `unknown` | 9 / 6 | 0 |
| `unknown` to `unidentified` | 6 | 0 |
| `commercial` / `unknown` / untyped to `cameo` | 4 / 1 / 1 | 4 / 1 / 0 |

0060's own baseline (harness-20261128 with 0056-0059, files) had untyped to `unknown` 516,
untyped to `unidentified` 121, `commercial` to none 91.

By ingest day (`ingested_at`, the pipeline's day; `created_at` is 2026-12-08 for every episode
the cut-over imported), from 2026-12-01: 1 disagreeing insight on 12-05 and 1 on 12-06; 0 of
2,171 insights (47 episodes) on 12-10 and 0 of 780 (16 episodes) on 12-11. No live cause shows
after the cut-over: 0075 repairs older rows. 63 episodes is a small sample; the reading is "none
seen", not a proof that the writer cannot produce one.

## 3. Diagnosis

- **Readers of the flags on rows** (grep of `src/podcast_scraper` for `speaker_voice_type` and
  `surfaceable`, migrations and schema left out):
  - `db/intents.py:1485` `_attribute`: an insight GI routed `connect` (stored `surfaceable` false)
    is unattributed on the served episode;
  - `db/intents.py:1460` `_fallback_ok`: an unattributed insight is shown as the fallback only when
    its type is not `commercial` and its tier is at least `TIER_USEFUL`;
  - `enrichment/enrichers/_loaders.py:195`: the enrichers read only insights whose `surfaceable`
    is not false;
  - `db/artifacts_from_rows.py:354-359` and `grounded_insights_view.py:37`: the GI artifact
    restated from rows carries both fields.
  So a wrong flag changes what a listener is shown and what the enrichers read. `insight_attribution`
  (`db/corpus_attribution.py`) reads neither flag: it derives from the quotes' `speaker_id`. 0060's
  `speaker` half has no column on rows, so 0075 writes the flags only.
- **The rule on rows**, as the writer stamps it (0060 §1): the first supporting quote by `ord`, then
  evidence id (the order `db.graph.first_speakers` uses); its adfree segment's `voice_type` when the
  segment's label is a name is that type as stored (the writer reads it), else the segment's type,
  `unknown` when untyped; `surfaceable` false for commercial, unknown, unidentified, else NULL (a
  named or shown voice, as 0072 writes it); `routing_tag` and `salience` from 0072's `route_and_tag`
  (Common `_apply_route_and_tag`); no quote, no type.
- **Causes** (0060 §1, unchanged on rows): m0038 set an insight's type and surfaceability from its
  first quote at the time, and later label and type changes (m0012, m0016, m0025; 0057's classes)
  moved the segments without the insights; m0048 ungrounded the ad-only insights and left a
  `commercial` type on 53 of them with no quote now. None after the cut-over (§2's by-day count).
- **After 0073** (applied on the chain clone): the rule's segment pass types untyped voice-id labels
  `unknown`, which the writer's reading already gave them, so it moves no insight by itself; 0073's
  per-voice writer moves 30 (23 hidden, Dalrymple's 7 shown). 0074 (quotes) then changes first
  quotes; the baseline is the clone after 0074.

## 4. Prediction

_TODO (after 0074 lands on the clone)_

## 5. Acceptance

_TODO_

## 6. Build

_TODO_

## 7. Measure

_TODO_

## 8. Verdict

_TODO_
