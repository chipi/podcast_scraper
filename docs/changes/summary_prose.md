---
id: summary_prose
class: full
status: open
issue: "#2818 (batch 4 item 64)"
touches:
  - src/podcast_scraper/workflow/metadata_generation.py
  - src/podcast_scraper/schemas/summary_schema.py
  - src/podcast_scraper/server/corpus_catalog.py
  - src/podcast_scraper/db/corpus_rows.py
  - src/podcast_scraper/config.py
---

# summary_prose: the episode summary is prose from its own call, in every scenario

Method: [CORPUS_CHANGE_METHOD.md](../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

This record is the design, for the operator's review and the evaluation's registration. No code
is written before both. The interim rows migration (§6, step 6) gets its own record.

## 1. Intake

Issue #2818 has the full finding. In short:

- The episode "Summary" readers see is bullets 1-2 joined (`SummaryMetadata.short_summary`,
  `workflow/metadata_generation.py:907-915`).
- No prose summary is stored for any LLM-summarized episode. On the production-corpus clone,
  `summary_text` equals bullets 1-2 joined on 3,960 of 3,960 rows that carry a summary.

What each scenario does today:

| Scenario | Summary call | Prose asked for | Prose stored |
| --- | --- | --- | --- |
| `staged` (production) | `summarize`, prompt `bullets_json_v1` | no | no |
| `bundled` | `summarize_bundled`, prompt `bundled_clean_summary_*` (installed extension) | yes, 2-4 or 4-6 paragraphs (the system and user prompts disagree) | no: `_validate_and_create_schema` ignores `summary` when bullets exist (`summary_schema.py:295-314`) |
| `mega_bundled` | `summarize_mega_bundled`, an inline prompt in the extension | yes, 4-6 paragraphs (and 4-6 bullets) | no: re-serialized through the same schema (`metadata_generation.py:2843-2851`) |
| `extraction_bundled` | the staged summary call, after the extraction bundle | no | no |
| ML: `transformers` | LED/BART map-reduce | prose | only by accident: parsed as "degraded", the prose kept in `raw_text`, and the bullets are its sentences (`summary_schema.py:567-596`) |
| ML: `summllama` | inline prompt, bullets style by default | paragraph style only by a registry option | as for `transformers` when paragraph style |

## 2. Outcome and baseline

The operator's direction (2026-12-22, recorded in #2818):

1. The summary and the bullets are separate concepts: two prompts, two LLM calls.
2. There is one way to make a summary. The joined-bullets logic is deleted completely, config
   included, and so is every fallback.
3. Every scenario produces a summary. The ML summarizers and all pipeline modes stay, aligned.
4. Every stored summary is regenerated. How is discussed before it runs, and it runs on the
   operator's go.
5. Nothing ships before the evaluation has measured the new summaries against today's and the
   prompts are tuned.

The outcome: every episode carries a prose summary in its own field, made by its own call from
the episode's summary input, and no reader shows anything else as the summary.

The baseline is 0 episodes with a stored prose summary on the clone (3,960 rows), against a target
of every newly summarized episode having one.

## 3. Diagnosis by loss

- **Not asked for:** `staged`, production's mode, uses `bullets_json_v1` (`config.py:2115-2116`,
  `2426-2427`, and the other providers' fields). This has been the default since #476
  (2026-03-31).
- **Asked for and dropped:** in `bundled` and `mega_bundled`, `SummaryMetadata` has no prose field
  (`metadata_generation.py:884-900`).
- **Shown in its place:** `short_summary` joins bullets 1-2 (since #417, 2026-02-09).
  `_summary_body_text` serves `raw_text`, else `short_summary` (`server/corpus_catalog.py:382-396`),
  and `raw_text` is a failed parse's reply (`metadata_generation.py:3356`). The news writer joins
  bullets 1-2 too (`news/document.py:49-56`).
- **Kept by accident:** the ML prose survives only as a "degraded" parse in `raw_text`, and
  `_reconcile_entities_in_summary` can overwrite it with a re-parse of two bullets
  (`metadata_generation.py:4131-4218`; read from code, not run).

## 4. Prediction

Dated: 2026-12-22T09:54Z

Registered with the evaluation on 2026-12-22. The registration cites this record and #2818, and it
pins the judge, the two sets, the scoring guard, S5's baseline, the calibration and a counted log
of tuning rounds. The bars:

- S1 form;
- S2 length: the short summary 45-70 words, amended to 40-80 words in one paragraph by the operator
  after the 60's results were known (§7); the long summary 250-750 words (the operator's
  decision, 2026-12-22, about 16:30Z). The 60's generation and judging had already run
  (13:43Z-15:34Z, under the earlier go); no S2 result on the 60 had been computed when the bar
  was set. Who knew what then: the operator had not been told the 60's judge outcomes; the
  evaluation had read the short-form judge outcomes and each arm's bullet shape, not the long-form
  outcomes or any long lengths (the evaluation's amendment); this record's recommendation of
  250-750 used the 20 only. The long prompt still
  asks for 250 to 650 words as frozen; the bar accepts up to 750 because, on the 20, the same
  rules gave the `staged` arm 508-742 words (11 of 20 within 650) and the bundles 254-491;
- S3 independence (summary ≠ bullets joined);
- S4 coverage;
- S5 against today's shown text, pairwise;
- S6 faithfulness;
- S7 no ads;
- S8 cost, reported only.

Tuning uses 20 qualifier episodes; the verdict uses 60 held-out episodes, opened once. Both sets
use #2808's ad-free input.

- **S3** stays as a regression check (summary ≠ bullets 1-2 joined, 60 of 60), even though no code
  path can produce the join after D3.
- **The judge:** pairwise, held with the evaluation and cited there by version. It scores:
  - segment coverage, in order;
  - the episode's own terms;
  - position changes;
  - recurring guests;
  - faithfulness;
  - no ads.

  Length is not merit inside the range. If calibration forces a change, the changed judge gets a
  new scorer id; the old one is never edited. The operator reads about 10 pairs blind before
  S4 and S5 are trusted.
- **Length ranges:**
  - **Short:** matched to what readers are shown today (the operator, 2026-12-22). On the clone's
    3,960 rows, today's shown text (bullets 1-2) runs 45 words at p10, 55 at the median and 66
    at p90 (324, 389 and 464 characters), with only 32 rows over 80 words. The short range is set
    from that. Proposed: one paragraph of 45-70 words, which also fits the briefs that clip at 400
    characters.
  - **Long:** only if there is a place to use it (the operator asked for that to be checked).
    Full-text readers exist: the episode page's Summary tab, the recap panel, the card's hover
    window, the notes, capture and knowledge-base exports, the email, and this repository's
    Workbench episode detail. Whether those layouts suit 4-6 paragraphs is not checked.
- **Judging** (the operator, 2026-12-22; no paid judging):
  - the deterministic bars and the performance table;
  - a judge hosted on the same hardware ranks the arms. Every arm runs production's model, so the
    judge's same-family bias falls on all arms alike, but it still favours production's own style
    against an absolute standard;
  - the operator reads about 10 pairs blind, which checks that.

  The judge is production's own model, served in the same slot as the generation. It judges
  pairwise, in both orders, from the transcript and the two texts. S4 pointwise is dropped: the
  ranking and the blind reads replace it. That is at most 1,560 judge calls (1,680 with long
  tuning), about 3.5-11 hours estimated. A single order on the non-deciding comparisons would save
  about 360 calls. A 5-call timing probe measures a call before the operator approves the hours
  (the probe's go: the operator, 2026-12-22).

  **The probe** (2026-12-22 10:38Z; 5 sequential calls on production's model, a quiet server):

  | Call | Episode | Prompt tokens | Output tokens | Wall time |
  | --- | --- | --- | --- | --- |
  | 1, cold | the longest of the 60 | 38,845 | 46 | 13.61 s |
  | 2, candidates swapped | the same | 38,845 | 40 | 2.17 s |
  | 3 | the same | 38,845 | 46 | 1.25 s |
  | 4 | the shortest | 2,335 | 40 | 0.82 s |
  | 5, swapped | the same | 2,335 | 40 | 0.72 s |

  - **Prefix cache:** the server's counters show 81,056 of 121,205 prompt tokens hit (66.9%).
  - **Projection:** with judge calls grouped by episode and the transcript first, judging takes
    about 40-70 minutes, not the 3.5-11 hours estimated before.
  - **Generation:** not probed. It is decode-bound, about 3-5 hours at the measured 10-30 s a call.
  - **Not covered by the probe:** only two episodes; short candidates (long summaries add about
    2,000 prompt tokens a call); longer judge replies; concurrency; production traffic evicting the
    cache.
- **Scoring:** runs only under the evaluation's guard, which refuses any installed copy of this
  package other than a named checkout of this repository. A stale install scored without that
  guard on 2026-12-22.

Not covered:

- An episode with no ad-free file, which falls back to the raw transcript.
- The ML summarizers. S1-S8 are defined on the LLM path only. The ML profiles' summary comes from
  the local model, and no bar measures it.
- The bullet guide's length band on providers that cannot count tokens (D7). The gemini and
  anthropic providers have no `count_tokens`, so the guide's band would come from `estimate_tokens`
  (`ceil(chars / 3.15)`), which reads 1.10 to 1.56 times the evaluation's count on the 80 episodes
  (median 1.37). Measured 2026-12-22 on the 80 qualifier and final episodes:
  - within 10% of 3,000 or 25,000 tokens: 9 by the evaluation's count, 11 by `estimate_tokens`;
  - in a higher band by `estimate_tokens` than by the count: 15 of 80, none lower. Bands under 3k,
    3k-25k and 25k+ hold 8, 65 and 7 by the count, and 3, 60 and 17 by the estimate.
- The bullet guide in the bundled and megabundle prompts is not measured there (D7: the operator's
  decision). Only the `staged` prompt's text was measured.
- The guide's N is not in the summary's prompt metadata: the metadata records the template's hash
  and the configured parameters, not `bullet_rule`.
- The prompt store renders a missing variable as empty, so a caller that does not pass
  `bullet_rule` sends no count line and nothing fails. Every caller today is covered by a test
  (the six providers' staged build, the private stages package's bundled calls and megabundle).
- A `bundled` call on a very long transcript (no clip outside Ollama): only the `max_tokens` clamp
  bounds it, and the clamp shrinks the reply as the prompt grows. Past some length the reply cannot
  hold the short summary, the long summary and the bullets. None of the 80 reached it (on the 20,
  the evaluation's bundled call sent a 191,277-character transcript whole and it finished
  normally); the length where it starts is not measured.
- The dry render used the evaluation's token count. Whether production's `/tokenize` count gives
  the same band on every episode is not checked.

## 5. Acceptance

- The evaluation's registration: done, 2026-12-22 (§4).
- _TODO_: the operator's review of this design, and the answers to §8's open questions and the
  length ranges.

## 6. Build

The design. Each line marked **Proposed** is for the operator's review.

### D1. The summary is its own field

- `SummaryMetadata` gains `summary: Optional[str]`, the prose. It is written only from a summary
  call's reply.
- `short_summary` is deleted. **Proposed:** if the short and long experiment ships both,
  `summary` is the short one and `summary_long` the long one; otherwise `summary` alone.
- `raw_text` keeps one meaning, the reply that failed to parse, for diagnosis. No reader shows it.

### D2. A summary in every scenario

Prompts are fixed in code by name: `summarization/summary_v1`, and `summary_long_v1` if both
ship. Each is provider-agnostic in `prompts/shared/summarization/`. There is no setting that
selects a summary prompt.

| Scenario | Summary | Bullets |
| --- | --- | --- |
| `staged` | the summary call | the bullets call (`bullets_json_v1`), as today |
| `extraction_bundled` | the summary call (it already runs the staged path) | the bullets call |
| `bundled` | the bundle's own `summary` field, stored | the bundle's `bullets` |
| `mega_bundled` | the bundle's own `summary` field, stored | the bundle's `bullets` |
| ML `transformers` | its prose, written to `summary` directly | none |
| ML `summllama` | a paragraph-style reply written to `summary` | none |

- **Bundled modes** (the operator, 2026-12-22): the purpose of bundling is to bundle everything, so
  the summary stays inside the bundle as its own field and is stored. The bundle's summary
  instruction is the same text as the staged summary prompt's, rendered from one shared template
  part, so there is one summary spec. This also removes today's disagreement between the bundled
  system prompt (4-6 paragraphs) and user prompt (2-4).
- **ML bullets** (the operator left it to the simplest sensible option): none. Today's ML bullets
  are the prose split into sentences, a summary turned into bullets. `SummaryMetadata.bullets`
  becomes optional, and readers show no bullets when there are none.
- **Short and long:** both ship, `summary` and `summary_long` (answer 4, 2026-12-23).

### D3. Deleted (the operator's ruling)

- `SummaryMetadata.short_summary`.
- `_summary_body_text`'s `raw_text` and `short_summary` fallback. `summary_text` becomes
  `summary` or absent.
- `_summary_short`, the `summary_short` `type_attrs` key and its search rows.
  **Proposed:** the search index gets one `summary` row from the prose; the `summary_short` kind
  goes, which needs the check constraint changed (`db/schema.py:973`).
- `news/document.py:49-56`'s bullets join. News is in scope (the operator, 2026-12-22): every
  content type's summary works the same way, so news articles get the same `summary` from the same
  call and the same readers' rules.
- `summary_schema.py:310-314`, which splits prose into bullets when a reply has none.
- The 22 per-provider `*_summary_system_prompt` and `*_summary_user_prompt` fields (11
  providers; an earlier count here said 24), the custom `summary_prompt` override
  (`metadata_generation.py:2788-2789`), and the prose alternatives `long_v1`,
  `long_v1_substantive_focus_v1` and `system_v1`. **Proposed:** `long_v2` too, once its asks are in
  `summary_long_v1`.

  As built (commit 6; the operator, 2026-12-23: "Delete; old keys fail loudly"): the 22 fields,
  `summary_prompt`, `--summary-prompt`, the `prompt` summarize param and the 20 templates
  (`long_v1`, `long_v2`, `long_v1_substantive_focus_v1`, `system_v1`) are gone. `Config` is
  `extra="forbid"`, so a config that still sets one fails validation by name. The board and
  storyline `*_summary_*_prompt` fields stay: they select a use case's prompt, not the episode
  summary's. Each provider builds the bullets prompt from `_SUMMARY_PROMPT_NS` (`openai`, and
  `deepseek` for DeepSeek). Not changed: DeepSeek's reply floor stays 0, and `SummarizationParams`
  ignores unknown keys, so a stale `prompt` param is dropped without an error. Outside this
  repository, the private evaluation harness's experiment runner sets the removed fields; it pins
  this library at an older commit and breaks only when that pin moves past this one.
- `context_digest_builder.py:109-118`'s `summary`, `long_summary`, `short_summary` chain, which
  becomes `summary`. `append_resume.py:36-43` and `show_metadata.py:161-166` read `summary` and
  `bullets` explicitly.

### D4. Budgets

- The summary call gets its own reply budget, set from the measured length plus a margin. A cut
  reply (finish_reason length) gets the same one retry as today.
- The bullets floor stays keyed to `bullets_json_v1`.

As built, the staged path's summary call is a `summarize` use case
(`summary_prompt.summary_use_case`), one per form. `SummaryUseCase` gained two fields for it, both
off by default, so the board and storyline use cases are unchanged:

- `transcript_param`: every provider renders its own transcript, after its clip to the window,
  into this param;
- `retry_when_cut`: the one cut-retry, at twice the budget.

**Database's rulings, 2026-12-23 (reversible):**

1. **A summary call that fails or returns no text** leaves that form out with a WARNING. The
   episode keeps its bullets and the other form.
2. **An ML summarizer makes no staged summary calls.** Its reply is the summary already (D2), and
   a seq2seq model takes a use case only as a document, which the summary call has none of.

Not covered:

- The cut-retry exists only in `OpenAICompatibleProvider`. The Anthropic, Gemini, Grok, Mistral
  and Ollama providers had none for the bullets call either, so "the same one retry as today"
  is none for them.
- No live LLM call was made for the build. Every test runs against fakes.
- The staged path now makes 3 calls per episode where it made 1. Its cost is not measured.
  Production moves to `bundled` in the last commit. **2026-12-24:** it did not, and it will not:
  production stays `staged` (§8, answer 7's note).

### D5. Readers show the prose, else what they show today

**The operator's rule, 2026-12-23** (in my chat), replacing both "the summary or nothing" and the
earlier fallback to the first two bullets: "after we deploy batch 4 all summaries everywhere should
stay as they are, BUT after we backfill prose summaries they should simply take over everywhere."

As built (commit 4b): every reader shows the stored prose `summary` when the episode has one
(`summarization/summary_prose.prose_summary(summary_block)`, the prose stripped, else `None`), and
otherwise exactly its own rule from before item 64:

| Reader | Without prose (unchanged) | With prose |
| --- | --- | --- |
| Catalog `summary_text` (`corpus_catalog`, three builders) and the rows writer (`corpus_rows`) | `raw_text`, else `short_summary` (`_summary_body_text`) | the prose |
| News `summary` (`news/document.shape`) | the first two bullets, else `raw_text` (`_summary_text`) | the prose |
| Digest `summary` (`context_digest_builder`) | `long_summary`, else `short_summary`, else a bare string | the prose (the chain already read `summary` first; not edited) |
| OG blurb (`server/og/build._summary_blurb`) | the first bullet, else `summary_text` | the prose, when the row's `summary_is_prose` is true |
| `has_summary` (`content_source.row_to_summary`) | title, bullets or `summary_text` | the same |
| `append_resume`, `show_metadata` presence | bullets or `raw_text`; `short_summary` or bullets | prose counts too |

`summary_is_prose` is an explicit flag, so the OG blurb does not have to guess prose from the text:

- the catalog row (`CatalogEpisodeRow`) carries it;
- the rows writer stores it in `type_attrs` only when there is prose;
- the rows reader takes it only as `true`.

A row written before item 64 has no flag, so it shows the first bullet, as today.

**Commit 4 (6a8d22623) did not hold to this.** It showed the first two bullets where an episode has
no prose and read no `raw_text`. The read-only count on rhx_clone_rebuild4 (served episodes, from
the rows; `item64_display_count.py`) found:

- the catalog and the digest's `short_summary` step unchanged for all 3958 episodes;
- the OG blurb changed for 3957 of them, one bullet to two;
- one news article whose summary is an unparsed JSON reply (`item:news_article:00d1f2e9bc809acf5907`,
  on item 30's list), which commit 4 could have blanked.

Commit 4b restores today's display everywhere. The 12 existing tests that commit 4 moved are back
to their originals, byte-identical to cfb2b6cb0, on the operator's yes in my chat.

Tests: `test_summary_prose_readers.py`, 33 cases. On 6a8d22623 (commit 4), 16 failed. On cfb2b6cb0
(before item 64), 14 failed, each a prose case or a test of the new flag: every no-prose case that
does not read the new flag passes there. After: 33 passed.

**The long form, the operator's decision of 2026-12-23** (relayed by Database): `summary_long` is
generated and stored (rows `type_attrs` key `summary_long`, API `summary_long_text`) and shown
nowhere for now; where it is used comes later (backlog item 78). Checked at 68498cdd4: no Public
reader displays it, and the API field does not exist yet.

**The search row (commit 5).** The `summary_short:<scope>` row keeps its id and `source_id`. Its
text is the prose where the episode has prose, else today's `short_summary`. The incremental index
therefore re-embeds only the episodes whose text changed.

- The file build (`search/indexer.py`) reads `prose_summary(summary)` first.
- On rows (`search/rows_source._summary_row_text`) the row reads `summary_text` only when
  `summary_is_prose` is `true`, and `summary_short` otherwise. The rows writer keeps
  `summary_short` as today's text, so that text stays recoverable after the backfill (Database's
  ruling, 2026-12-23).

Tests: `test_summary_prose_search_rows.py`, 8 cases: 6 failed and 2 passed before, 8 passed after.
Mutants: 6 of 6 killed.

The backfill (Phase 5, which takes in D6 step 6) rewrites each episode's `summary_text`, its search
row and `summary_is_prose` as its prose lands, per episode, with receipts and an undo. Nothing is
removed before it.

The reader list this decision covers:

- **Public:**
  - the catalog and the episode detail route (`summary_text`);
  - the OG blurb (`server/og/build.py:513-516`);
  - the Workbench `EpisodeDetailPanel.vue:816-858`;
  - search;
  - the digest builder.
- **Outside this repository:** the installed extension's readers repeat the fallback. A client's
  panel shows its Summary tab only when `summary_text` exists, and the bullets in their own tab as
  today.

  ~~**Proposed** for the time before regeneration: episodes show bullets and no Summary tab.~~
  Dropped by the operator's rule above: until the prose backfill, they show what they show today.

### D5b. Choosing production's strategy, by measurement

The operator, 2026-12-22: before production changes, test which strategy production needs, and
compare it with how production works today, on quality and on performance.

| Arm | Calls per episode for summary and bullets |
| --- | --- |
| today (baseline) | `staged`, one bullets call; the shown summary is bullets 1-2 |
| `staged` new | a summary call and a bullets call |
| `bundled` new | one bundle carrying clean text, title, summary and bullets |
| `mega_bundled` new | one bundle carrying the summary, the bullets, and the insights, topics and entities |

Each arm runs on production's model, on the same episodes and the same ad-free input. Each reports:

- **Quality:** the summary bars (S1-S7) for the new arms, and the bullets compared with today's
  bullets, so that moving the summary into a bundle does not cost the bullets. For `mega_bundled`,
  the insights, topics and entities are compared with today's staged ones.
- **Performance:**
  - input and output tokens;
  - calls;
  - wall time per episode;
  - failure and retry rate (parse failures, cut replies);
  - the projected nightly time at today's episode volume.

The operator chooses production's arm from that table. The calls on production's model need the
operator's go and a slot agreed with production.

The evaluation's design for the comparison (registered with it, 2026-12-22):

- **Splits:**
  - The summary spec is tuned on the 20, on the new `staged` arm only, with every round counted.
  - One form-only pass of `bundled` and `mega_bundled` on the 20 catches rendering or parsing
    breakage. Nothing is judged and no prompt is edited from it; a breakage is a recorded code fix.
  - The strategies are compared on the 60, with the spec frozen and all four arms judged in one
    opening.
  - The 20 is not used for the comparison, because it would favour the arm the spec was tuned
    through.
- **The decision rule, fixed before the 60 opens:**
  - An arm is eligible only if it passes S1-S7.
  - Among eligible arms, quality is the summary judge's pairwise win rate between the new arms
    (both orders) and the bullets judge against today's bullets.
  - Performance comes from the table.
  - The operator's pick is recorded as a choice among pre-registered arms, so its numbers carry a
    selection caveat (three arms on 60 episodes).
- **Calls on production's model:** at most 460, about 2.5-4 hours, in a slot clear of the nightly:

  | Part | Calls |
  | --- | --- |
  | Tuning (up to 3 rounds × 40) | ≤120 |
  | The form-only pass | 40 |
  | Today's arm on the 60 | 0 new (stored runs, re-scored) |
  | New `staged` on the 60 | 180 |
  | New `bundled` on the 60 | 60 |
  | New `mega_bundled` on the 60 | 60 |

- **Judging:** no paid judging (see the judging line above); the earlier estimate was about $120 of
  paid calls.
- **`mega_bundled`'s insights, topics and entities** against today's staged ones: the operator
  chose (a), a deterministic comparison, on 2026-12-22, at the 120 calls this record estimated.
  The 120 was wrong: it counted one insight call and one KG call an episode and left out quotes,
  entailment and the value gate. The evaluation's dry run (2026-12-22) gives about 9.8 calls an
  episode for `staged` (insights, quotes, entailment, value gate, KG) and about 6.7 for
  `mega_bundled` (quotes, entailment, value gate): about 990 calls and 2.75 hours of the DGX, and
  the real `staged` count can be higher. The operator decided (2026-12-22): the generation (300)
  and judging (1,440 of 1,560) run now within the go; this comparison runs only if a mega arm
  passes S1-S7 and is in contention for production, then on the full 60, with a further go.
- **Transcript clip in the bundled modes:** every provider's `summarize_mega_bundled` clips by a
  fixed character budget (`transcript_budget_chars(65536, 16384)`, 151,603 characters) and counts
  no tokens. `summarize_bundled` clips only on Ollama (the same function, at Ollama's window); the
  other five providers, the OpenAI-compatible one included, send the whole transcript. On the 60,
  one episode is clipped (`mega_bundled`, 151,602 of 160,301 characters). An earlier version of this
  line said `summarize_bundled` clips too; that was wrong (read 2026-12-22 by AST over the private
  stages package's six providers).
- **News** (the operator, 2026-12-22): podcasts first; news is a follow-up measure after the
  podcast verdict. It needs a corpus-clone read (its own go), then 20 tuning and 40 held-out
  articles with their own S4 rubric, about 300 more calls.

### D6. Order of work

1. Failing tests on the path (`metadata_generation` → `corpus_catalog` → `corpus_rows`), red on
   today's code.
2. The summary field, the deletions and the readers (Public). The extension's provider methods,
   prompts and readers follow, then the clients outside this repository.
3. The prompts, tuned with the evaluation on the 20 qualifier episodes.
4. The verdict on the held-out 60, and the strategy comparison (D5b) for production's choice.
5. Merge after #2808 and #2797 (or before #2797 if it is not ready; database's ruling).
6. ~~The interim rows migration~~: dropped as its own step by the operator's rule (D5). Nothing
   is removed before the prose exists; step 7 rewrites each episode's rows as its prose lands.
7. The prose backfill (Phase 5): regenerate the summary forms, and per episode rewrite
   `summary_text`, `summary_is_prose` and the `summary_short:<scope>` search row, with receipts
   and an undo, on the operator's go.

### D7. The bundled modes' bullet count

The guide from #2797 (about 4 bullets under 3,000 transcript tokens, 6 to 25,000, 8 above) was
measured on the `staged` prompt only. The operator decided on 2026-12-22 that what production's mode gets,
every other mode gets too: no separate measure of the bundled prompts, and no paid or DGX runs for
it. So one bullet-rule part, rendered from one place like `summary_template_params()`, gives the
guide to:

- the `staged` prompt (`bullets_json_v1`);
- the 16 `bundled_clean_summary` templates (today "Aim for 6-8");
- the private stages package's megabundle prompt (today "4-6").

The part's text is the sentence the evaluation measured for #2797, so the `staged` prompt stays
byte-identical to its D arm. An earlier plan here, a paid measure on the `cloud_thin` and
`cloud_quality` models and a DGX one on qwen3.5:35b, was dropped by that decision. #2797 keeps its
record only; its §6-§8 check this build by commit (database, 2026-12-22).

The build:

- `summarization/bullet_rule.py`: `bullet_guide(tokens)` (4 under 3,000, 6 to 24,999, 8 from
  25,000), `transcript_tokens(provider, text)` (the provider's `count_tokens`, else
  `estimate_tokens`), and `bullet_template_params(tokens)`, which renders
  `shared/summarization/bullet_rule_v1.j2` as `bullet_rule`.
- `bullets_json_v1.j2` and the 8 `bundled_clean_summary_user_v1.j2` render `{{ bullet_rule }}` in
  place of their count lines. The 6 providers' `_build_summarization_prompts` pass it, counted on
  the text they render (after Ollama's own clip).
- Tests: `test_bullet_rule.py`, `test_bullet_rule_providers.py` and a check in
  `test_providers_are_equal.py`. Before the template and provider edits, 29 failed (20 template
  renders, 7 provider checks, 2 provider builds) and the 11 helper tests passed.
  After: 271 passed with the summarization and provider-equality tests.
- The dry render (#2797 §6): the built `staged` prompt against the evaluation's D arm (today's
  source with its count sentence replaced by the adapter's D sentence) on the 80 episodes, with and
  without a title: identical on 160 of 160. That run took N for both sides from `bullet_guide`, the
  function under test, so a wrong band would have matched itself. Public re-ran it with N from the
  evaluation's own band function and the D system's bands: 160 identical, 0 N mismatches (#2797
  record, 5276b05c7).
- Mutants: 8 of 8 killed (band edge, upper band, never the provider's count, no estimate, a
  provider unwired, the wrong text counted, the bundled template kept at 6-8, the rule's text).

## 7. Measure

Dated: 2026-12-23T00:13Z

The evaluation's results on the 60 held-out episodes, not re-run here. Dates as the evaluation
gives them: the 60 were generated and judged on 2026-12-22; the operator's blind picks, the
amended short bar and the choice of arm are 2026-12-23. The
bundled and mega arms ran on the private stages package before its bullet-rule commit (D7), so
their bullet counts describe the old asks ("Aim for 6-8" and "4-6"), not the rule production would
get.

**The judge is not used.** The operator read 6 short pairs; the judge agreed on 0 of 6 (4 ties in
both orders, 2 leaning the other way), so, as registered, its ranking does not count. The
operator's 6 picks, recorded as given and not as rates: `bundled` won all 3 of its pairs (against
today, `staged` and `mega_bundled`); today beat `staged` short 2 of 2 and `mega_bundled` 1 of 1. The
operator gave no opinion on the long form. Bullet quality is not judged.

**The short bar moved after the results were known.** The registered S2 short bar was 45-70 words
at 57 of 60. On it every arm failed (`staged` 44, `bundled` 46, `mega_bundled` 35). The operator
then set it to 40-80 words in one paragraph, still 57 of 60, in the evaluation's chat on
2026-12-23, with the 60's results known. Unlike the long bar (§4), this bar was set after its own results.

| Arm | S2 short, 40-80 (≥57/60) | short median words | S2 long, 250-750 in 4-6 paragraphs (≥57/60) | S1 long, no quote marks (≥59/60) | S7 ads | parse |
| --- | --- | --- | --- | --- | --- | --- |
| `staged` | 57 pass | 63 | 57 pass | 28 FAIL | 0 | n/a |
| `bundled` | 57 pass | 51.5 | 58 pass | 60 pass | 0 | 60/60 |
| `mega_bundled` | 49 FAIL | 65.5 | 58 pass | 60 pass | 0 | 60/60 |

- Every arm writes prose on both forms (60 of 60); none is the bullets joined (S3).
- The 3 ad-keyword hits were read in context and are false positives: content about advertising.
- Long medians: `staged` 642 words, `bundled` 336, `mega_bundled` 348.

**Performance**, 60 episodes in sequence:

| Arm | Calls | Wall time | Tokens in / out |
| --- | --- | --- | --- |
| `staged` (short, long, bullets) | 180 | about 29 min (about 29 s an episode) | not reported |
| `bundled` | 60 | 999 s (about 17 s an episode) | 799k / 45k |
| `mega_bundled` | 60 | 1,883 s (about 31 s an episode) | 784k / 94k |

`mega_bundled` also writes insights and the KG; those were not compared.

**Bullets:** `bundled` 7 (5-8) of about 26 words; `staged` 8 of 26; today 8 of 26; `mega_bundled`
always 6 of about 14 (see the code note above).

**Reading.** Under the amended short bar, `bundled` is the only arm that passes every deterministic
bar, and it passes S2 short exactly at the bar. `staged` fails S1 (quote marks in the long form, 28
of 60) and `mega_bundled` fails S2 short. The comparison of mega's insights, topics and entities
does not run (the operator's answer 6: mega is not eligible). The operator chose `bundled` for
production (answer 7 below), then, on 2026-12-24, `staged` (answer 7's note).

Not covered:

- the bundled and mega bullets under the bullet rule (they ran before it);
- the judge's quality ranking (unusable as calibrated), so quality rests on the operator's 6 picks;
- `staged`'s token counts;
- the 4-6 paragraph layout in the full-text readers (§4).

## 8. Verdict

_TODO_.

The operator's answers (2026-12-22):

1. **Bundled modes:** bundling bundles everything. The summary stays in the bundle and is stored
   (D2).
2. **News:** in scope. Every content type's summary works the same way (D3).
3. **ML bullets:** the simplest sensible option: none (D2).
4. **Short and long:** decided along the way. Decided 2026-12-23 (database's ruling as
   coordinator, from the bars the operator set; the operator may reverse it): both ship, `summary`
   (the short form, 40-80 words) and `summary_long` (250-750 words), as D1 proposed. The operator
   set a bar for each, `bundled` passed both, and its one call returns both.

5. **The long summary's length bar (S2):** 250-750 words, set before any S2 result on the 60 was
   computed (its generation and judging had already run); the prompt text stays as frozen.
6. **The GI/KG comparison:** summaries and judging run first, within the existing go. The
   comparison of `mega_bundled`'s insights, topics and entities runs only if a mega arm passes
   S1-S7 and is in contention for production, and then on the full 60, with a further go.
7. **Production's arm** (2026-12-23, in the evaluation's chat, from §7's table): `bundled`. It is the
   only arm that passes every deterministic bar on the 60 (short 57 of 60 at 40-80 words, exactly
   at the bar after the bar moved; long 58 of 60; no quote marks; no ads), and the operator's
   preferred arm in all 3 of its blind pairs. The pipeline code starts from it.

   Known gaps the build carries:

   - bullet quality under `bundled` is not measured (the judge is unusable, and the operator picked
     no bullets pair);
   - the `bundled` run used the private stages package before its bullet-rule commit, so
     production's `bundled` bullets will differ from what was measured;
   - `summarize_bundled` clips only on Ollama (D5b); on production's provider a very long
     transcript relies on the `max_tokens` clamp;
   - production's profile (`prod_dgx_full`) is `staged` today, so the switch is a profile change,
     and it shifts the nightly's timing (measured about 17 s an episode for `bundled`, against about
     29 s for `staged`'s short, long and bullets calls).

   **2026-12-24: production stays `staged`.** A later comparison measured the bullet quality this
   answer left unmeasured (C5): 16.4% of `bundled`'s bullets were bad, against 10.7% of `staged`'s,
   and `bundled` failed the Q1 and Q2 bars. The operator then chose `staged` for production.
   Production ran `staged` throughout: no commit ever set `llm_pipeline_mode: bundled` in
   `config/profiles/prod_dgx_full.yaml` (`git log -S 'llm_pipeline_mode: bundled'` on that file
   finds none), and C5's `bundled` arm called `summarize_bundled` directly. No configuration
   changes.

## The staged check on production's model (D13)

Dated: 2026-12-26T13:38Z

The build's tests run against fakes (§6). This check runs the staged summary path once against
the model production runs summaries on. It was run on the operator's go in the ingestion session
("Go", 2026-12-26). It answers batch 4 failure D13: item 64's real-model staged check had been
replaced by a mock server.

- **What ran:** `item64_staged_check.py` in the ingestion session's scratchpad (`item82/`, sha256
  `3bd2421be5efa2069a62a77603e87e6df83fa05826f7867df3c0558747e2b1c1`), on this repo at
  `2a6c4797c`. It calls `metadata_generation._generate_episode_summary`, the function
  `test_summary_prose_staged.py` drives with a fake. Here the summary provider is the real one,
  built from the `dev_dgx_full` profile, which the script checked before any call: provider
  `vllm`, mode `staged`, model `NVFP4/Qwen3-30B-A3B-Instruct-2507-FP4`. The route is the DGX's
  vLLM through the homelab LiteLLM gateway, with the gateway key from the main checkout's
  gitignored `.env`. No other stage ran.
- **Input:** three transcripts of `tests/fixtures/app-validation-corpus` (`p01_e01`, `p02_e01`,
  `p01_e02`).
- **The cap:** 3 `summarize` calls an episode and 9 in all; a further call raises before it is
  sent.
- **Result** (13:33-13:36Z, "CHECK PASS"):

  | Episode | Calls | `summary` | `summary_long` | Bullets | Time |
  | --- | --- | --- | --- | --- | --- |
  | 1 | 3 | 73 words | 535 words | 4 | 65.6 s |
  | 2 | 3 | 62 words | 561 words | 4 | 64.2 s |
  | 3 | 3 | 67 words | 532 words | 4 | 61.7 s |

  "calls in all: 9 (cap 9)". Against the decided bars (answer 4 above, and batch 4's list):
  `summary` at 62-73 words is inside 40-80, and `summary_long` at 532-561 is inside 250-750.
- **A failed first attempt** (13:32Z): the script did not call `provider.initialize()`, so the
  provider refused the first summary call ("OpenAIProvider summarization not initialized. Call
  initialize() first.") before sending any request: the guard is the first statement of
  `summarize`. No generation call went out. The script was fixed and run again.

Not covered by this check:

- the rest of the pipeline in staged mode (insights, quotes, KG);
- real episodes: these are 3 fixture transcripts, not the stratified sample of about 50 on the
  clone that batch 4's list plans (with the longest transcript, a translated one, and one with no
  ad-free text), and not its stamped per-episode lines with tokens;
- production's own runtime configuration: the call went through the dev gateway route to the same
  model;
- requests other than the 9 `summarize` calls: the cap counted only those, and whether the provider
  also sent a `/tokenize` or `/v1/models` request was not checked;
- the summaries' content: only their lengths and the call count were read.
