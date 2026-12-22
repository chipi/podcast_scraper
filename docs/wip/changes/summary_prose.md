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

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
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
of tuning rounds. The length ranges are pending the operator. The bars:

- S1 form;
- S2 length;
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
- **Length ranges:** pending the operator. Proposed: short, one paragraph of 60-180 words; long,
  4-6 paragraphs of 250-650 words.
- **Scoring:** runs only under the evaluation's guard, which refuses any installed copy of this
  package other than a named checkout of this repository. A stale install scored without that
  guard on 2026-12-22.

Not covered:

- An episode with no ad-free file, which falls back to the raw transcript.
- The ML summarizers. S1-S8 are defined on the LLM path only. The ML profiles' summary comes from
  the local model, and no bar measures it.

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

### D2. One summary call, in every scenario

Prompts are fixed in code by name: `summarization/summary_v1`, and `summary_long_v1` if both
ship. Each is provider-agnostic in `prompts/shared/summarization/`. There is no setting that
selects a summary prompt.

| Scenario | Summary | Bullets |
| --- | --- | --- |
| `staged` | the summary call | the bullets call (`bullets_json_v1`), as today |
| `extraction_bundled` | the summary call (it already runs the staged path) | the bullets call |
| `bundled` | **Proposed:** the summary call, beside the bundle | the bundle (clean, title, bullets); its `summary` field is removed from the bundle prompts |
| `mega_bundled` | **Proposed:** the summary call, beside the bundle | the bundle; its `summary` field removed |
| ML `transformers` | its prose, written to `summary` directly | **Proposed:** none (today they are the prose split into sentences, which is a summary turned into bullets) |
| ML `summllama` | a paragraph-style call written to `summary` | **Proposed:** a bullets-style call, as its own call |

**Proposed:** the bundled modes keep the summary out of the bundle. The operator's direction is
two separate LLM calls for the summary and the bullets. The alternative is to keep the bundle's
`summary` field and store it, which costs no extra call. It is rejected here because it gives
three prompts for one concept: `summary_v1`, the bundled prompt's paragraphs, and the mega
prompt's paragraphs.

### D3. Deleted (the operator's ruling)

- `SummaryMetadata.short_summary`.
- `_summary_body_text`'s `raw_text` and `short_summary` fallback. `summary_text` becomes
  `summary` or absent.
- `_summary_short`, the `summary_short` `type_attrs` key and its search rows.
  **Proposed:** the search index gets one `summary` row from the prose; the `summary_short` kind
  goes, which needs the check constraint changed (`db/schema.py:973`).
- `news/document.py:49-56`'s bullets join, if news is in scope (see §8, open question 2).
- `summary_schema.py:310-314`, which splits prose into bullets when a reply has none.
- The 24 per-provider `*_summary_system_prompt` and `*_summary_user_prompt` fields, the custom
  `summary_prompt` override (`metadata_generation.py:2788-2789`), and the prose alternatives
  `long_v1`, `long_v1_substantive_focus_v1` and `system_v1`. **Proposed:** `long_v2` too, once its
  asks are in `summary_long_v1`.
- `context_digest_builder.py:109-118`'s `summary`, `long_summary`, `short_summary` chain, which
  becomes `summary`. `append_resume.py:36-43` and `show_metadata.py:161-166` read `summary` and
  `bullets` explicitly.

### D4. Budgets

- The summary call gets its own reply budget, set from the measured length plus a margin. A cut
  reply (finish_reason length) gets the same one retry as today.
- The bullets floor stays keyed to `bullets_json_v1`.

### D5. Readers show the summary or nothing

- **Public:**
  - the catalog and the episode detail route (`summary_text`);
  - the OG blurb (`server/og/build.py:513-516`);
  - the Workbench `EpisodeDetailPanel.vue:816-858`;
  - search;
  - the digest builder.
- **Outside this repository:** the installed extension's readers repeat the fallback. A client's
  panel shows its Summary tab only when `summary_text` exists, and the bullets in their own tab as
  today.

  **Proposed** for the time before regeneration: episodes show bullets and no Summary tab.

### D6. Order of work

1. Failing tests on the path (`metadata_generation` → `corpus_catalog` → `corpus_rows`), red on
   today's code.
2. The summary field, the deletions and the readers (Public). The extension's provider methods,
   prompts and readers follow, then the clients outside this repository.
3. The prompts, tuned with the evaluation on the 20 qualifier episodes.
4. The verdict on the held-out 60.
5. Merge after #2808 and #2797 (or before #2797 if it is not ready; database's ruling).
6. The interim rows migration: remove the joined-bullets `summary_text` and `summary_short` and
   their search rows. It has its own record, an outcome table, a reviewer and the operator's go.
7. Regeneration of stored summaries, as discussed with the operator first.

## 7. Measure

_TODO_.

## 8. Verdict

_TODO_.

Open questions for the operator:

1. **Bundled modes:** the summary call beside the bundle (proposed), or keep and store the
   bundle's own prose?
2. **News:** the news writer joins bullets 1-2 into the article's summary the same way. In scope?
3. **ML bullets:** `transformers` produces no bullets (proposed), instead of sentence fragments?
4. **Short and long:** whether both ship comes after the experiment.
