---
id: b4_summary_bullet_rule
class: full           # it changes the summary text new items are shown
status: open
issue: 2797
touches:
  - src/podcast_scraper/prompts/shared/summarization/bullets_json_v1.j2
  - config/profiles/prod_dgx_full.yaml
---

# b4_summary_bullet_rule — one rule for how many bullets a summary has

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Batch 4, item 54 of the
post-batch-3 plan; Public #2797. A code change for new items only: no migration, and stored
summaries are not touched (fixing them is the operator's call under the stored-evidence rules).

## 1. Intake

- **#2797** (opened 2026-12-21): items 1500 and 1643 store 16 bullets each. The prompt asks for 6 to 8
  and nothing enforces it.
- **#2797, follow-up 1** (2026-12-21, Eval, counts only): 0 of bullets 9-16 repeat a bullet among 1-8
  in either item (best match: character ratio 0.10-0.39, word Jaccard 0.00-0.11); both halves come
  from the item's own transcript. Over-generation, not a doubled reply or a merge.
- **#2797, follow-up 2** (the rate): 104 of 3,960 stored summaries on a rehearsal clone have more than 8
  bullets; 4 have 15 or more (items 1499, 1500, 1643, 2312).
- **#2797, comment 7920344335** (prod, 2026-12-21, read-only): the resolved config of the 12-18 run
  and both 12-21 catch-up runs has `summary_prompt_params = {"bullet_min": 3, "max_words_per_bullet":
  45}` and `summary_prompt = null`; no config on the box sets `bullet_max`.
- **#2797, comment 7927630849** (Eval, summary model comparison): the prompt's count rule contradicts
  itself. Line 15 says "Add one bullet per meaningful theme or beat" and "Aim for 6–8 bullets for a
  typical episode". On long transcripts (15-37k tokens) stronger models follow the first: DeepSeek V4
  Pro 10.25 bullets per episode (about 33 words each), Kimi K3.1 Pro 8.95.
- **The operator's ruling for that comparison:** bullet count is not a product requirement.
- **The code at Public 813901e9c** (read for this record):
  - `prompts/shared/summarization/bullets_json_v1.j2:15-16`: the two count rules above. Lines 17-19
    render "Do not exceed {{ bullet_max }} bullets total" only when `bullet_max` is set.
  - `config.py:372-377`: the defaults set `bullet_min` and `max_words_per_bullet` only.
  - `config/profiles/prod_dgx_full.yaml`: no `summary_prompt_params`.
  - `schemas/summary_schema.py`: a JSON `bullets` list is kept whole; the 20-bullet cap applies to the
    prose fallback only (#2797's first comment, at 9c5d66e; not re-read at 813901e9c).
- **The prompt text** last changed 2026-04-05 (a59dd5a56); every stored summary since was made with
  "Aim for 6–8".
- **Related:** Public #2799 (item 59), the reply budget and prompt re-check before any summary model
  change; batch 3's 1,536-token reply floor for the default bullets.

## 2. Outcome and baseline

The change's own numbers, per summary, on a named episode set (Eval's to fix; the baseline below is
the stored corpus):

| Number | Definition | Baseline (the rehearsal clone, stored) |
| --- | --- | --- |
| B1 | summaries with more than 8 bullets | 104 of 3,960 |
| B2 | summaries with 15 or more bullets | 4 of 3,960 |
| B3 | bullets per summary: mean, median, p95, max | to measure (Eval) |
| B4 | words per bullet: mean and share over 45 | to measure (Eval) |
| B5 | coverage: the share of the episode's themes the bullets reach, by Eval's comparison method | to measure (Eval) |
| B6 | schema-valid replies (the JSON shape parses) | to measure (Eval) |

Gating scoreboard numbers: none of the corpus scoreboard reads summary bullets, as far as I found
(method §3 lists naming, roles, insights, ad cut). Eval confirms or names one.

## 3. Diagnosis by loss

One cause, found by reading, not by a ranking script: the prompt gives two count rules and no limit.
Over-generation follows the theme rule on long transcripts (Eval's comparison); the parser keeps
what the model writes. Not over-generation by a doubled reply (follow-up 1).

## The four options (the registration chooses one after Eval's measure)

| # | Option | Prompt | Config | What a long episode gets |
| --- | --- | --- | --- | --- |
| A | Drop "Aim for 6–8" | line 15 keeps "one bullet per meaningful theme or beat" only | `bullet_max` unset | as many bullets as themes; no limit |
| B | A range that scales with length | line 15 gives a range by transcript length (for example 4-6 under N tokens, 6-8 to M, 8-12 above; N, M and the ranges are Eval's to propose) | `bullet_max` set to the top of the range as the hard limit | a count that grows with the episode, bounded |
| C | 6-8 as the product rule | line 15 keeps "6–8", drops or softens "one bullet per theme" | `bullet_max: 8` in `prod_dgx_full.yaml` (the "Do not exceed" line renders) | at most 8 |
| D | A soft guide by length (Eval's, 2026-12-22) | line 15: "Add one bullet per meaningful theme or beat. As a guide, aim for about {n} bullets for an episode of this length; use more or fewer if the episode's themes call for it." {n} is about 4 under 3k transcript tokens, about 6 for 3k-25k, about 8 over 25k | `bullet_max` unset | a count that grows with the episode; no hard limit |

- A matches the operator's ruling (count is not a requirement) and removes the contradiction; it
  does not bound the count.
- C contradicts that ruling unless the product decides 8 is a requirement.
- No option adds a parser cap: a cap drops content the model chose, and #2797's first options list
  had it only as a fallback. Eval may argue for it.

### Eval's measure plan (2026-12-22)

Eval's plan is in the evaluation repository at 04e9e43b, `projects/summary-bullet-rule/PLAN.md`, with a dry render
beside it (`dry_render.txt`). Generation runs in the 2026-12-22 16:00-19:00Z window on prod's
model, checked against the batch-3 deploy.

- **Arms:** base (byte-identical to prod's request), plus A, B, C and D, which differ only in the
  count rule.
- **Input** (database's ruling, 2026-12-22): the summary input #2808 builds, the ad-free text,
  because #2808 lands before this change and production's bullets are built from it. Eval's
  post-fix datasets (`real_podcasts_qualifier_postfix_v1`, `real_podcasts_final60_postfix_v1`)
  are that input: C197 Part A's §7 found #2808's built input byte-identical to them on 80 of 80
  (PA2, measured at Public 1f87a931c). #2808 at 75f3ad839 differs from 1f87a931c's patch in a
  YAML comment and a docstring only, on bases with identical `src`, so PA2 carries over. Today's
  input may run as a second arm to show #2808's own effect; the choice among A-D uses the ad-free
  arm.
- **Order** (database's ruling, 2026-12-22): #2808, then this change, then item 64 (#2818, a
  separate prose summary call, ingestion's). If this change's code is not ready when item 64 is,
  item 64 goes first and this change rebases onto it. Both edit `metadata_generation.py`'s
  summary stage; item 64 leaves `bullets_json_v1.j2` to this change.
- **B's bands**, by transcript tokens. They come from strong models' medians, since prod's own
  counts are flat:

  | Transcript tokens | Range | `bullet_max` |
  | --- | --- | --- |
  | under 3k | 6-8 | 8 |
  | 3k-25k | 8-10 | 10 |
  | 25k+ | 10-12 | 12 |

- **Set:** the 20-item qualifier and the disjoint 60-item final, 80 in all. 20 alone cannot speak
  to B2: at the stored rate of 0.10%, 0 of 20 bounds it only below 16%.
- **B5:** a pairwise judge against base, with a coverage rubric and both orders (about $6.4 on the
  20, $23 on the 80), and a judge-free embedding check beside it.
- **Scoreboard:** Eval found no gating number that reads summary bullets: the private stages
  package's corpus scoreboard (its gating metrics list), Public's `quality/` and
  `config/corpus_change_gate.json`. One reader that only informs,
  `scripts/validate/pipeline_check/artifacts.py:71,182`, does not feed the exit code
  (`cli.py:280`). The app repositories were not searched.

**The gap this leaves.** Eval replayed prod's model on items 1500 and 1643, where prod stored 16
bullets, and got 8 on both, from our input and from prod's own stored input. At temperature 0.3 a
single replay does not reproduce the 16-bullet cases. Base B1 and B2 will therefore read 0 or
near it, and this measure cannot show that any option removes over-generation. It can show what
each option does to count (B3), length (B4), coverage (B5) and validity (B6). The prediction in
section 4 is written to that limit.

## 4. Prediction

Dated: 2026-12-22T10:07Z

The operator chose D (2026-12-22). Eval measured every option on prod's model, on #2808's
ad-free input, over the 80 episodes (qualifier 20 and final 60). The first table was scored with
a stale parser; the corrected one is the evaluation repository at 65c92edb
(`results/{qualifier20,final60}_mainparser.txt`), scored with Public main's
`parse_summary_output`:

| Option | Showable of 80 (stale count) | Strict-valid | Mean bullets | Median | Max | Over 8 |
| --- | --- | --- | --- | --- | --- | --- |
| base | 79 (79) | 79 | 8.05 | 8 | 10 | 2 |
| A | 79 (77) | 75 | 6.37 | 5 | 14 | 18 |
| B | 80 (79) | 76 | 9.97 | 10 | 12 | 72 |
| C | 80 (78) | 76 | 8 | 8 | 8 | 0 |
| D | 80 (75) | 74 | 6.11 | 6 | 12 | 2 |

Recomputed by Public from the two files' per-item counts (2026-12-22); every figure equals the
files' and the reviewer's.

Why the stale count: Eval's harness put its own installed copy of `podcast_scraper` (2.7.0.dev0)
ahead of `PYTHONPATH`. That copy lacks parse strategy 2c ("a complete reply with one JSON flaw
parses", batch 3 item 30). D's five unparsed replies were four complete objects followed by
`---` and one with a control character in a string; main's parser reads all five (4, 4, 6, 6 and
6 bullets). Eval now refuses a run that imports the stale copy.

**What the build predicts.** The build renders Eval's D prompt: line 15 becomes "Add one bullet
per meaningful theme or beat. As a guide, aim for about N bullets for an episode of this length;
use more or fewer if the episode's themes call for it;", with N = 4 under 3,000 transcript
tokens, 6 from 3,000 to 24,999, 8 from 25,000. `bullet_max` stays unset. So on these 80 episodes,
with prod's model and #2808's input:

- **The prompt:** byte-identical to Eval's D arm on all 80. Public runs the dry render in section
  6, before any model call: the built prompt against the evaluation repository's rule adapter
  (`adapters/summary_bullet_rule.py`, rule D), item by item, comparing the prompt bytes and N.
  A single item that differs stops the build until section 6 explains it; nothing is measured on
  a prompt that differs.

Measured once, D gave the figures in the table. A replay at temperature 0.3 does not reproduce a
reply (section 3), so each prediction is a band a later run of the same 80 can check:

| Prediction | Measured | Band | Width, and why |
| --- | --- | --- | --- |
| Showable | 80 of 80 | at least 79 | one unparsed reply in 80 is what base and A each had on the same parser; two would be a change |
| Mean bullets | 6.11 | 5.6 to 6.6 | ±0.5: the qualifier and final means differ by 0.12 (6.0 and 6.12 in the middle band); four times that, and still clear of base's 8.05 |
| Median | 6 | 6 | the guide's middle-band N, which holds 65 of the 80 |
| Max | 12 | at most 14 | A's max with no guide at all was 14; above it the guide is not working |
| Over 8 | 2 of 80 | at most 4 | 2 observed; a Poisson count with mean 2 exceeds 4 about 5% of the time |
| 15 or more | 0 | 0 | the over-generation this change targets |
| Under 3k tokens, mean | 4.5 (8 items), max 6 | 3.5 to 5.5 | ±1.0: twice the overall band, as 8 items move a mean twice as far |
| 3k-25k, mean | 6.09 (65), max 12 | 5.6 to 6.6 | as the overall mean |
| 25k and over, mean | 8.14 (7), max 9 | 7.1 to 9.1 | ±1.0, as the thin under-3k band |
| Words per bullet | 26.09 qualifier, 26.59 final (not pooled; that needs per-bullet weights) | 23.5 to 29.5 each, and none over 45 | ±2.5 on either set's mean; the 45 cap is the prompt's own |
| Strict-valid JSON (B6) | 74 of 80 | at least 70 | the arms that changed the prompt read 74 to 76; prod repairs the rest |

- **Showable, on prod:** every D reply parses with prod's parser. Prod's ADR-148 re-roll (one;
  prod configures no summary fallback) is not reached on these items.
- **Against today's prompt:** fewer bullets on most episodes, mean 8.05 down to 6.11. This is
  the operator's choice: count is not a requirement, and the guide follows length.

**The token count.** On prod the summary path builds the prompt first
(`openai_provider.py:1926`), then clips the transcript to the served window
(`clip_transcript_to_budget`, `openai_provider.py:1937`), which counts the whole transcript with
vLLM's `count_tokens`. That count `/tokenize`s the text and caches it per (model, text)
(`vllm_provider.py:136-160`). So the guide's count, made while the prompt is built, is the
transcript's one `/tokenize` call, and the clip's count reads it from the cache: no call beyond
today's.

- **No served window** (`served_context_tokens()` falsy, `openai_provider.py:1927`): the clip does
  not run, and the guide's count is the only one, still one call per transcript.
- **A clip that cuts:** the prompts are rebuilt on the clipped text, so the guide counts what the
  model reads, which costs one more call. On these 80 no item reaches the clip budget: Eval built
  every request at 5df13690a and at prod's 813901e9c and found them identical on 80 of 80, D
  included (2026-12-22).
- **Other providers:** where `count_tokens` returns None, `estimate_tokens` (`token_budget.py:52`)
  counts. That count is pessimistic, so an episode near 3,000 or 25,000 tokens can get the next
  band's N there.

**Where.** One helper, provider-agnostic, returns N for a count. Every provider that renders
`bullets_json_v1` passes it as `bullet_guide`: one template for every provider in the `staged`
pipeline mode (database, 2026-12-22). That is prod's mode: its default profile `prod_dgx_full`
sets `llm_pipeline_mode: staged` with `summary_provider: vllm`. Item 64 later folds the
per-provider prompt fields into one summary and one bullets prompt; the helper does not depend on
them.

**Not every mode** (Ingestion, 2026-12-22; this record had said "every mode", which was false). The
bundled modes do not render `bullets_json_v1`:

- `bundled`: the 16 `*/summarization/bundled_clean_summary_{system,user}_v1.j2` templates, which
  carry their own bullet count ("Aim for 6-8 bullets") and per-provider style examples;
- `mega_bundled`: Common's `stages/prompting/megabundle.py:144`, "bullets: array of 4-6 strings".

`cloud_thin` (`mega_bundled`) is one of prod's allowed profiles, and `cloud_quality` uses the same
mode. Option D as measured covers the `staged` path only. The operator ruled one rule for every
mode (database, 2026-12-22): item 64 renders D into the bundled templates and the megabundle
prompt from one shared bullet-rule part, the way `summary_template_params()` renders its summary
lines, with no separate measure. Nothing here measured D on those prompts.

## 5. Acceptance

- **Reviewer:** an independent reviewer database started (read-only; not Eval, who measured), on
  2026-12-22. It read sections 1-4 at 5fda7e099 against the evaluation repository's
  `*_mainparser.txt` at 65c92edb, recomputed the 80-item table, and found every number equal and
  the stale figures labelled stale. It then read 672fe25cb's per-band means and words per bullet,
  pooled `by_length_band` and `B4_words` by item count, and got the record's figures.
- **Verdict:** ACCEPT WITH CHANGES. The five changes, made in this revision:
  1. each prediction in section 4 is a band with its width justified, not the measured value;
  2. the table's missing figures are filled from the files (B over 8 is 72, B median 10, base
     median 8), with strict-valid for every option (79, 75, 76, 76, 74);
  3. names: the clone, the evaluation repository, the private package and its scoreboard, and the
     app repositories are named generically;
  4. who runs the dry render (Public, in section 6, before any model call), and that one
     differing item stops the build until explained;
  5. the clip call cited (`openai_provider.py:1937`), and what the guide counts when there is no
     served window.
- **Also checked by Public:** the table and the per-band figures recomputed from the two files'
  per-item counts (2026-12-22), equal to the record's.
- **Next:** the build waits for #2808 (database's order).
- **The build moved to item 64** (database, 2026-12-22, on the operator's ruling of one bullet rule
  for every pipeline mode). Rule D has one implementation, Ingestion's, on item 64's branch
  `batch-4/summary-prose`: the staged template line, the N helper (`bullet_guide`), the token
  count, and the same rule in the bundled templates and Common's megabundle prompt. This record
  writes no code. It keeps `touches`, so the staged template stays guarded by an open record
  until the build is verified here.

## 6. Build

Not built here. The record verifies Ingestion's item-64 commits by sha, once they exist, on the
staged path that section 4 predicted:

1. The commits, by sha, that change `bullets_json_v1.j2`, add the N helper and pass the token
   count to it.
2. The staged prompt, built for each of the 80 items with the commits' code, equals byte for byte
   the D arm of the evaluation repository's adapter (the dry render, section 5 change 4).
   Ingestion runs it before any commit that changes the staged prompt. One differing item stops
   the build until it is explained.
3. N per item equals the band rule: 4 under 3,000 transcript tokens, 6 from 3,000 to 24,999, 8
   from 25,000. Tokens are the provider's `count_tokens` of the text the model reads, and
   `estimate_tokens` where that returns None.
4. A prompt test in the item-64 commits renders a short and a long transcript's staged prompt.

Verified 2026-12-22 on Public `8673a245880ec43567dbcfdb1f58ddd3dd814925` (branch
`batch-4/summary-prose`), checked out on its own, with its `src` first on the path:

1. **The commit.** It adds `summarization/bullet_rule.py` (`BULLET_GUIDE_BANDS`
   `((3_000, 4), (25_000, 6), (None, 8))`, `bullet_guide`, `transcript_tokens`,
   `bullet_template_params`) and `shared/summarization/bullet_rule_v1.j2`. It renders
   `{{ bullet_rule }}` in `bullets_json_v1.j2` and the 8 bundled user templates in place of the
   fixed count. The six providers' staged build pass the token count of the text they render.
   `git grep -E '6[-–]8 bullets|Aim for'` over `src/podcast_scraper/prompts` at the commit finds
   nothing. Common's half (bundled calls, megabundle) is `dfc1f202` on its `batch-4/summary-prose`;
   section 6 does not verify it (Not covered).
2. **Dry render, with N from Eval, not from the code under test.** Ingestion's script
   (`item64_staged_dry_render.py`, sha256 `6ed3fb90…`) takes N from `bullet_guide`, the function
   being verified, so a wrong band would appear on both sides. My copy takes N from Eval's own
   `band_for` and the D system's bands (`incumbent_rule_d_c1536_bullets.yaml`:
   `{below: 3000, n: 4}`, `{below: 25000, n: 6}`, `{n: 8}`). The D arm is the parent commit's
   `bullets_json_v1.j2` with the adapter's `PROD_SENTENCE` replaced by `D_SENTENCE`. The build is
   `render_prompt("openai/summarization/bullets_json_v1", …)`, the name prod's `vllm` provider
   renders by default (`vllm_summary_user_prompt`; `prod_dgx_full.yaml` does not override it). It
   uses `bullet_min` 3 and `max_words_per_bullet` 45, the config defaults; the profile sets neither.
   Both are rendered with and without a title. Result: `items 80, renders 160: identical 160,
   differ 0`, `DRY RENDER PASS`, exit 0.
3. **N per item.** Same run: `N by eval band {4: 8, 6: 65, 8: 7}; N mismatches vs bullet_guide 0`.
   These are section 4's 8, 65 and 7. At the edges 2,999, 3,000, 24,999 and 25,000 Eval gives
   4, 6, 6 and 8, and so does `bullet_guide`. Eval's token counts come from the model's Hugging
   Face tokenizer (`summary_cup.count_tokens`, documented there as vLLM's `/tokenize` count). Prod
   counts with `VLLMProvider.count_tokens`, which is `POST /tokenize`, and falls back to
   `estimate_tokens` on failure. Whether the two counts are equal per item was not checked (Not
   covered).
4. **Prompt tests.** `test_bullet_rule.py`, `test_bullet_rule_providers.py` and
   `test_providers_are_equal.py` at the commit: `88 passed`, exit 0. The provider test builds the
   staged prompt through `_build_summarization_prompts` from a 200,000-character text with a
   count of 2,000 (guide 4), and from a 50,000-character text with no count (the estimate's
   guide). The staged-prompt test checks that the rule appears once and the fixed "Aim for 6"
   does not, for 1,000, 10,000 and 40,000 tokens. Ingestion reports red first (29 failed, 11
   passed), 313 passed after, and 8 of 8 mutants killed. I did not re-run the red run or the
   mutants.

## 7. Measure

No fresh measure. The commit's staged prompt is byte-identical to Eval's D arm on all 80 items
(section 6, step 2), so Eval's single measurement of D on prod's model applies to the commit as it
stands. Section 4's bands were set from that measurement, and it lies inside each: showable 80
(at least 79), mean 6.11 (5.6 to 6.6), median 6, max 12 (at most 14), over 8 2 (at most 4),
strict-valid 74 (at least 70), and the three length bands 4.5, 6.09 and 8.14. That shows the
prompt is the measured one. It does not show the rule's effect a second time: section 4 notes
that a replay at temperature 0.3 does not reproduce a single run.

I chose to carry the measurement over instead of re-measuring because it is the cheapest check
that answers whether the commit's prompt is D. A fresh run on the DGX is the alternative, if
database or the operator wants it.

## 8. Verdict

Sections 6 and 7 hold for Public `8673a2458` on the `staged` path. The commit renders option D
byte for byte as measured, with N by Eval's bands on all 80 items. Not covered: whether prod's
`/tokenize` matches Eval's count near the band edges, and the bundled and megabundle prompts.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- Coverage (B5, the pairwise judge) is not measured: whether 6 bullets cover what 8 did is
  unknown.
- Providers other than vllm: their N comes from the character estimate, not measured against
  Eval's count.
- Stored summaries over 8 bullets (104) are not changed by this record.
- The `bundled` and `mega_bundled` pipeline modes: their prompts held their own bullet counts
  (6-8 and 4-6), and D was measured only on the `staged` prompt. They align under item 64, which
  renders D in them too (the operator's ruling of one rule for every mode, with no separate
  measure; database, 2026-12-22, which replaced its earlier "after a measure on them"). So D's
  effect on those prompts and their profiles' models (`cloud_thin`, `cloud_quality`) is not
  measured anywhere.
- Common `dfc1f202` (the bundled calls and the megabundle builder) and Public's 8 bundled
  templates under `8673a2458`: section 6 read their file list and `test_providers_are_equal.py`
  passed, but no dry render or measure compares them with anything. Ingestion's Common tests were
  not re-run here.
- Prod's `/tokenize` count against Eval's Hugging Face tokenizer count, per item: not compared.
  Five of the 80 sit within about 10% of an edge: 254 (2,960 tokens, 40 under 3,000), 3463
  (2,808), 1715 (3,169), 561 (3,261) and 106 (24,825, 175 under 25,000). A difference of 40 tokens
  on item 254 would change its guide from 4 to 6. Where `/tokenize` fails, prod uses
  `estimate_tokens`, which reads high, so an item near an edge can get the next band's guide.
- The dry render covers the `openai/summarization/bullets_json_v1` name that prod's `vllm`
  provider renders. Other providers' staged prompts are covered only by `test_providers_are_equal.py`.
- Whether the parser should cap or drop near-duplicates is left to Eval's measure.
- The summary model change (#2799) is separate; a new model may change B1-B5 again.
- Whether any gating scoreboard number reads summary bullets: neither Eval nor I found one; the app
  repositories were not searched.
- Whether an option removes over-generation: the measure cannot show it (base B1 and B2 read 0 on
  a replay; see Eval's measure plan).
- Episodes with no ad-free file, where the summary reads the raw transcript (#2808 leaves that
  fallback as it is; Eval's "not covered").
- PA2 was not re-run at #2808's current head; it carries over by comparing the patch text.
