---
id: translated_segments_voice_fields
class: full
status: open
issue: batch 3 item 12 (Player's walk of item 10's corpus4, El Hilo's English view)
touches:
  - src/podcast_scraper/translation/artifacts.py
---

# translated_segments_voice_fields — the English render keeps each source turn's voice

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

## 1. Intake

- Player's item 12 walk (2026-12-14, Player's scratchpad `item12b/walk/es-episode.png` against
  `es-original.png`): El Hilo's English view shows its 0:00 ad as "Unidentified speaker 1"
  (the original: "Advertisement"), and the original's "Unidentified speaker 1" at 2:18 is
  "speaker 2" in English.
- The same two observations in item 10's findings (ingestion scratchpad `item10/findings.md`,
  2026-12-10): source segment 0 is a Dutch ad; the voice is "Advertisement" in the source view and
  "Unidentified speaker 1" in the English view. Not traced then.
- RFC-124 §5.1 and D-24 / S2.6: the English render is one pseudo-segment per source sentence,
  rendered through the source's screenplay formatter, with the speaker label carried verbatim
  from the source turn (`translation/artifacts.py` `render_target_text`).
- The formatter already passes `speaker`, `speaker_role` and `voice_type` through to its offset
  segments when present (Common `stages/providers/ml/diarization/formatting.py:86`, "dropping
  these here would resurrect the guest-as-host bug"); `render_target_text` never sets them.
- Readers of the three fields on a segment: the rows import (`document_cut.py:109`, `voice_type`
  and `speaker_role` per entry, `speaker` as the voice id), the served segments
  (`db/transcript_segments.py:104`), the display labels ("Advertisement", "Unidentified speaker
  N", `server/schemas.py:23`), the opening cross-promo detector (Common
  `cleaning/commercial/crosspromo.py:88`, which groups by `speaker` before `speaker_label`).
- GI's quote attribution (Common `gi/pipeline.py:897-923`, `:993-1001`): a quote whose span lies
  in a segment with a `voice_type` gets no Person and that voice's friendly label; a raw label
  with no type gets `unknown`; a named label a Person. On a translated episode it reads the
  English ad-free base (the quotes' `variant` is `adfree`, their ranges in the English text), so
  the fix moves quotes' `podcast_episode.speaker_voice_type` (measured in §3).
- Not traced: the metadata reader the formatter's comment names ("prefers the ad-free segments"),
  which writes `content.speakers`, and the Player's "Unidentified speaker N" numbering.
- The ad cut does not read `voice_type` as the code stands: the commercial-voice read (Common
  record `adcut_rows_and_commercial_voice`, B) was withdrawn on 2026-12-14 after two read misses.
- Prod holds no translated episodes (database session, item 12's check: 0 translation sidecars).
  This changes new translated episodes only; nothing stored is reprocessed.
- Gate gap: `translation/artifacts.py` writes `*.segments.json` (a content file) but was not in
  `config/corpus_change_gate.json`'s `content_code`; added with this record.

## 2. Outcome and baseline

The change's own outcome: on each translated episode's English segments (`<base>.segments.json`
and `<base>.adfree.segments.json`), the share carrying their source turn's `voice_type`, `speaker`
and `speaker_role`. Corpus: item 10's `corpus4` (ingestion scratchpad `item10/corpus4`, 5
translated episodes: es El Hilo, pt Voz do Brasil, de SWR Das Wissen, fr RFI, it Italiano ON-Air;
the files its rows import read). Script: ingestion scratchpad `item10/tr_voice_baseline.py`.

| field | English segments whose source turn has it | English segments carrying it |
| --- | --- | --- |
| `voice_type` | 967 of 1,388 | **0** |
| `speaker` | 1,388 of 1,388 | **0** |
| `speaker_role` | 476 of 1,388 | **0** |

The ad-free English segments are the same 1,388 with the same counts (no English cut on any of the
5). Source voice types present: `commercial` (El Hilo, RFI), `cameo`, `unidentified`, `unknown`.

## 3. Diagnosis by loss

One cause, no ranking needed: `render_target_text` builds each English pseudo-segment from
`turn_label` (the turn's `speaker_label`) and nothing else of the turn
(`translation/artifacts.py:428`, `:456`, `:473`). There is no English diarization; the speaker ids
are the source's. Both of item 12's symptoms follow: El Hilo's turn `t0000` (`speaker`
`SPEAKER_00`, `voice_type` `commercial`) renders with no `voice_type`, so the reader labels it as
an unidentified voice, and that voice, counted first, shifts `SPEAKER_08` (`voice_type`
`unidentified`, turn `t0002`) to the second unidentified number. The 0:25 split is not this cause:
the English cues are one per source sentence by design (RFC-124 §5.1).

Measured with the fix simulated (each stored English segment given its source turn's three fields,
then the screenplay and the ad-free base rebuilt; ingestion scratchpad `item10/tr_voice_adfree.py`):

- The rebuild is faithful: the rebuilt English text equals the stored `<base>.txt` and the rebuilt
  ad-free text the stored `<base>.adfree.txt` on 5 of 5.
- With the fields: English text equal on 5 of 5 (the formatter writes only `speaker_label` into the
  text); ad-free text equal on 5 of 5; excised ranges `[]` both ways on 5 of 5; opening cross-promo
  end 0 both ways on 5 of 5; ad-free segment counts equal.
- Segments the ad-free base now shows as `commercial`: **11** (El Hilo 9, RFI 2); 0 before.
- GI's quote attribution, computed by GI's own rule over the English ad-free base (ingestion
  scratchpad `item10/tr_voice_gi.py`; every quote's range reproduces its text, 374 of 374): the
  computation with today's segments equals the stored `podcast_episode.speaker_voice_type` and
  `speaker_id` on **374 of 374** quotes (faithful). With the fields: **224** quotes move, 221 from
  `unknown` to `unidentified` (El Hilo 3, RFI 53, SWR 72, Voz do Brasil 93) and 3 from `unknown`
  to `cameo` (RFI 2, SWR 1); 17 stay `unknown` (Voz do Brasil voices the source types `unknown`);
  the 133 quotes with a Person (`speaker_id`) do not move.
- The rows import (`document_cut._anchor_fields`, `:109-117`) keeps a `voice_type` in
  `{person, cameo, commercial, unknown, unidentified}` and takes `voice_id` from `speaker`. Every
  source voice type here is in that set, so an English document's rows would gain `voice_type` on
  967, `speaker_role` on 476 and `voice_id` on 1,388 entries (0 today).
- A translation unit holds one `turn_id` (`translation/units.py`), so no English segment sits
  under two turns. `speaker_label` and `speaker` map one to one in all 5 episodes, so the
  cross-promo detector's grouping cannot differ here; 0 of the 393 units take the whole-unit
  fallback (`alignment == "unit"`), so the fallback is covered by unit tests only.

## 4. Prediction

Dated: 2026-12-14

On `corpus4`'s 5 translated episodes, the English artifacts re-rendered by the changed
`render_target_text` from the stored turns and `translation.json` (no translator call), against the
same render by the current code:

- English segments carrying `voice_type` equal to their source turn's: **0 -> 967** of 967;
  `speaker`: **0 -> 1,388** of 1,388; `speaker_role`: **0 -> 476** of 476. No segment carries a
  field its source turn does not have (0 before, 0 after).
- Must not move: the English text (`<base>.txt`) byte-equal on 5 of 5; every segment's `start`,
  `end`, `speaker_label`, `text`, `char_start`, `char_end`, `unit_id`, `sent_id` equal on 1,388 of
  1,388; the ad-free text byte-equal on 5 of 5; excised ranges equal on 5 of 5 (all `[]`); opening
  cross-promo end equal on 5 of 5 (all 0); the source-language files untouched.
- The ad-free English segments: the same three counts as the English segments (967, 1,388, 476);
  segments with `voice_type` `commercial`: **0 -> 11** (El Hilo 9, RFI 2).
- El Hilo's English segment at 0.0 s carries `voice_type` `commercial` and `speaker`
  `SPEAKER_00`; its segment at 138.2 s carries `voice_type` `unidentified` and `speaker`
  `SPEAKER_08`.
- Population reached: new translated episodes (any language the translation stage renders).
  Not reached: prod (no translated episodes); the display numbering itself (not read in this
  record; the labels follow from the fields, checked by the served segments carrying them).
- Tests, written first and red on the current code: a commercial turn renders an English segment
  with `voice_type` `commercial`; a host turn's `speaker_role` and every turn's `speaker` carry
  through, on both the per-sentence path and the whole-unit fallback (`alignment == "unit"`); a
  turn without the fields gives segments without them; the English text is unchanged by them; an
  El Hilo-shaped English ad-free base (a commercial turn first) keeps the commercial span on its
  ad-free segments, where the ad-free stage's consumers read it.
- Mutants, each killed by a named test: `voice_type` not copied; `speaker_role` not copied;
  `speaker` not copied; the fields copied on the per-sentence path only (not the fallback); a
  field written as `None` where the turn has none.

Added at acceptance (§5):

- GI's quote attribution over the re-rendered English ad-free base, by GI's rule: **224** of 374
  quotes move (221 `unknown` -> `unidentified`, 3 `unknown` -> `cameo`, by episode as §3); 17 stay
  `unknown`; the 133 with a Person do not move. A reader sees "Unidentified speaker" or the cameo
  label where it saw the unknown voice's.
- The rows import's entries for the English document (`document_cut` over the re-rendered
  segments, no database): `voice_type` equal to the source turn's on **967**, `speaker_role` on
  **476**, `voice_id` equal to the turn's `speaker` on **1,388**; 0 of each today.
- More tests and mutants: a two-turn fixture with different values (mutant: the first turn's
  fields copied to every segment); `speaker` in place of `speaker_label` in the text (killed by
  the text-equal test); an empty-string turn field is not copied (mutant: `""` written); an
  El Hilo-shaped ad-free base with the commercial voice not first; the cross-promo detector on a
  fixture where two raw ids share one label, its run before and after the fields.
- Step-8 spot checks: the served English segments for El Hilo's 0.0 s and 138.2 s entries
  (`voice_type` `commercial` / `unidentified`, `speaker` `SPEAKER_00` / `SPEAKER_08`); the
  Player's English labels for them, if Player renders them (not in this record's reach otherwise).

## 5. Acceptance

Fresh agent (Sonnet reviewer), 2026-12-14, before any code: **not complete**. It did not read the
method's §4a (its search hung and was stopped); it reviewed the record against the code and data.
Checked: `render_target_text` drops exactly `speaker`, `speaker_role` and `voice_type`
(`artifacts.py:452-477`); `backchannel` is read only by unit building (`units.py:258`, `:277`); the
counts recount from the two scripts (1,388 / 967 / 476; 11 commercial). Rows it asked for, added
above: the rows import's `voice_id` / `voice_type` / `speaker_role`; the cross-promo fixture; the
whole-unit fallback (0 in the corpus, unit tests only); GI's quote attribution before and after
(measured in §3: 224 quotes move); the Player's labels as a spot check. Two further tests and three
mutants it asked for are in the added rows.

## 6. Build

- Tests first: `tests/unit/podcast_scraper/translation/test_the_english_render_keeps_the_voice.py`,
  5 tests over the pseudo-segments `render_target_text` hands to the screenplay hook (a capturing
  hook stands in: Common's formatter is not installed in Public's environment). Red on the current
  code: 3 failed (`KeyError: 'voice_type'`, the three that carry a voice), 2 passed (the label and
  the no-fields tests, which guard what must not change). After the code: 5 passed.
- `translation/artifacts.py`: `_VOICE_FIELDS = ("speaker", "speaker_role", "voice_type")`;
  `render_target_text` builds each turn's non-empty string values of those fields and adds them to
  every pseudo-segment the turn renders, on the per-sentence path and the whole-unit fallback.
  The label is still the turn's `speaker_label`.
- `config/corpus_change_gate.json`: `src/podcast_scraper/translation/artifacts.py` in
  `content_code`. Every edit to it after that went through the editor, judged by the hook; the
  mutants below were applied and reverted the same way, not by a script.
- Common `tests/integration/translation/test_the_english_voice_reaches_the_adfree_base.py`, 3
  tests through Common's formatter and ad-free stage, run with `run_tests.py --named-only` against
  this commit (9cc04e32e): 3 passed; against 70da82a1d (no change): 3 failed. An El Hilo-shaped
  English ad-free base, the ad voice first and between the host's turns: its segments typed
  `commercial` are exactly the ad's English, their ranges in the ad-free text, `speaker`
  `SPEAKER_00`; the host's carry `speaker_role` `host` and no type. The cross-promo detector, one
  label over two raw ids (the promo's reader never speaks again, the host talks to the end):
  with the fields it finds the promo, ending at the host's first English sentence; without them
  the shared label recurs and it finds nothing. The detector's own docstring names raw
  diarization segments (`speaker`) as its input, which is the source path; the English path now
  groups the same way. This is a change in what the English ad-free cut can remove on such an
  episode, and the intended one.

## 7. Measure

Replay (ingestion scratchpad `item10/tr_render_measure.py`, then `item10/tr_render_compare.py`):
every translated episode of `corpus4` re-rendered from its stored turns and `translation.json`
through Common's formatter (the hook Common registers, `stage_owners._screenplay`), with the old
code from git (a worktree of batch-3/public at 70da82a1d) and with the change; no translator call.

- Faithful: both renders reproduce the stored `<base>.txt` and `<base>.adfree.txt` on 5 of 5.
- English text byte-equal 5 of 5; `start`, `end`, `speaker_label`, `text`, `char_start`,
  `char_end`, `unit_id`, `sent_id` equal on 1,388 of 1,388 segments; ad-free text equal 5 of 5;
  excised ranges equal 5 of 5.
- English and ad-free segments carrying the turn's field, before -> after: `speaker` 0 -> 1,388,
  `speaker_role` 0 -> 476, `voice_type` 0 -> 967; a field the turn lacks: 0 after, for each.
- Ad-free segments typed `commercial`: 0 -> 11.
- GI's quote attribution over the ad-free base: 374 quotes; `unknown` -> `unidentified` 221,
  `unknown` -> `cameo` 3, `unknown` stays 17, a Person stays 133.
- The rows import's anchor fields for the English segments: `voice_type` equal to the turn's on
  967, `speaker_role` on 476, `voice_id` equal to the turn's `speaker` on 1,388; before: 0 entries
  with any of them.
- El Hilo's 0.0 s segment: (`commercial`, `SPEAKER_00`); 138.2 s: (`unidentified`, `SPEAKER_08`).
- Verdict line: `PASS`, every row as predicted.
- Mutants against the unit tests (each applied and reverted through the editor): `voice_type`
  dropped (3 failed), `speaker_role` dropped (2), `speaker` dropped (3), the fallback without the
  fields (1), every value written including `None` and `""` (2), `""` written (1), the first
  turn's voice on every segment (2), `speaker` in place of the label (1): 8 of 8 killed. Against
  the replay: `voice_type` dropped (9 rows miss) and the first turn's voice everywhere (19 rows
  miss): both killed.
- Builder's call: **GO** on the Public change; the deciding numbers are the replay's 35 rows, all
  as predicted, with the old code faithful; the Common tests (§6) red on the old code and green
  on the new.

## 8. Verdict

Review budget: minutes 5, tokens 40000 (used 47,858 tokens, 6 tool uses, 45.3 s wall, from database's harness; over the token budget)

The reader's text, verbatim, under a header that carries its measured time:

```text
REVIEW translated_segments_voice_fields  2026-12-14  commit cf66bb478  reviewer sonnet fresh (database)  minutes 1 (45.3 s, from database's launch record), tokens 47858 (budget 40000, over by 7858)
Step-8 review, 2026-12-14, fresh reader (sonnet), launched by database. Budget: minutes 5, tokens 40000.
Verdict: GO WITH CONDITIONS. The measured outcome meets the dated prediction; tests and mutants are meaningful. Two conditions; neither blocks. Ran nothing; read the record, the Public diff cf66bb478 and both test files, including the Common file.
Outcome vs prediction (§7 against §4): every number matches: speaker 0 -> 1,388, speaker_role 0 -> 476, voice_type 0 -> 967, 11 commercial on the ad-free base. Must-not-move rows 5 of 5 on text, excised ranges and cross-promo end; 1,388 of 1,388 on segment keys. GI quote count 224 matches the figure added at acceptance (§4 138-141 vs §7 207-208); 221 + 3 + 17 + 133 = 374. Limits: the 35 rows are the builder's count (line 239), not re-derived; both renders reproduce the stored text.
Code (artifacts.py): minimal; _VOICE_FIELDS spread as **voice on the fallback and per-sentence paths, only non-empty strings copied; label still from speaker_label. No bug found.
Tests, Common test_the_english_voice_reaches_the_adfree_base.py: lines 93-113 run ad-first and ad-between-host-turns through the real formatter and build_adfree_artifacts, checking commercial text is exactly the ad's English, ranges slice art.text correctly, host has speaker_role and no voice_type: a real check. Lines 116-129 cover cross-promo (one label over two raw ids); `== first_host["char_start"] > 0` fails if the detector declines. Unit text hardcoded as "x" (line 57), harmless.
Tests, Public unit file (5): distinct three-turn voices (124-131); label test (134-141); fallback (144-150); bare turn (154-158). The 8 unit and 2 replay mutants are meaningful; kill counts are the record's claim.
Findings:
- Low, test_the_english_render_keeps_the_voice.py:157: the empty-string case covers speaker only; a mutant copying "" for voice_type or speaker_role alone survives. Add a bare turn with voice_type="".
- Low, record line 232: tests ran against 9cc04e32e, shipped as cf66bb478; line 244 says byte-identical; accepted, not diffed.
Open calls: 0068 digest moved: accept on condition; 0068 must be re-measured at the lock (line 276), an unfinished obligation. Cross-promo by raw speaker id: accept; matches the source path; pinned by the Common test; no corpus4 episode exercises it (line 266). Whole-unit fallback untested on corpus: accept; unit test covers it; 0 of 393 units on that path.
Conditions: (1) re-measure 0068 at the lock, and list which other open migrations' closures contain translation/artifacts.py (line 280 admits not done). (2) Before the step-9 operator review, trace the content.speakers metadata reader, which now sees roles and types on translated episodes; prod has none today, so this can follow the deploy.
Not covered: no tests or mutants run; 35 rows and GI counts not recomputed; Player's English labels not checked; Common formatter pass-through (formatting.py:86) taken from the record; make ci-fast not run; no secrets scan.
VERDICT: GO WITH CONDITIONS  (the reader's own verdict line above, repeated here in the block's VERDICT form)
```

The first step-8 review of this record ran without a token budget; it is under "Review history" at
the end of this record, marked non-compliant (database's ruling (ii), 2026-12-14).

Commit ids: the code was built and reviewed as 9cc04e32e; before the push it was rebased onto
batch-3/public (one upstream commit, `web/workbench` graph files only) and ships as cf66bb478,
with the translation code, its tests and the gate config byte-identical (`git diff 9cc04e32e
cf66bb478` over those paths: empty). Where this record and the next commit's message say
9cc04e32e, read cf66bb478.

### The step-8 conditions, 2026-12-14T18:24Z

**The bare turn, field by field** (the Low finding at the test file's :157).

- `test_an_empty_voice_field_alone_is_not_written` gives a turn with exactly one of `speaker`,
  `speaker_role` and `voice_type` set to `""`, and asserts the segment has no such key.
- The reader's mutant, through `mutate.py` on `artifacts.py`: `and t.get(k)` becomes
  `and (t.get(k) or k == "<field>")`, so `""` is copied for that one field. Output in
  `translated_segments_voice_fields/mutants.out`.
  - `voice_type` and `speaker_role`, against the file without the new test
    (`--deselect` of it): **survived** both, `5 passed, 3 deselected`. This confirms the finding.
  - With the new test: **killed** both, `1 failed, 7 passed`. For `voice_type` the failure is
    `test_an_empty_voice_field_alone_is_not_written[voice_type]`.
  - `artifacts.py` has the same sha256 before and after (c759b137…).
  - My first old-side runs passed `-k not …` unquoted. pytest exited 4, a usage error, which
    mutate.py counts as a kill. Those lines are kept in the .out and prove nothing.
- After: the file gives `8 passed`.

**Which migrations' closures hold `translation/artifacts.py`**
(`translated_segments_voice_fields/closures_with_artifacts.py`, read-only, `module_closure` as
the digest uses it; output `closures_with_artifacts.out`; run as `closures_with_artifacts.py
<public> <common>/src/<package>/stages/upgrade/migrations`, so Public's tree names no Common
package).

- **77 of 77** migration modules in Public's and Common's packages reach
  `podcast_scraper.translation.artifacts`. The 77 include `m0080_cleaned_check`, a helper module
  with no record.
- The chain from one of them (0078): `m0078 -> podcast_scraper.db.corpus_rows ->
  podcast_scraper.translation.english -> podcast_scraper.translation.artifacts`. `corpus_rows` is
  imported almost everywhere.
- The open ones are:
  - Public: 0068 (registered), 0070, 0071, 0072, 0073, 0075, 0077, 0078, 0079, 0080;
  - Common: 0074 and 0076.
- Of these, only 0068 has a shipped outcome. Every other open migration is measured at the lock,
  on code that already holds this change.
- So an edit to `artifacts.py` moves every migration's digest. The landed ones are no longer
  compared by `check_landing`.
- The "registered" column reads Public's registry alone. Common's migrations register through the
  extension, which this run did not load (`extension_migrations()` returned 0), so their rows say
  `other`.

**The `content.speakers` reader.** Traced in the code; nothing run.

- **The writer:** `metadata_generation._prepare_base_metadata_objects` → `stage_hooks.speaker_record`
  (metadata_generation.py:3730) → Common `stage_owners._speaker_record` →
  `speaker_stage/record._build_speaker_record` → `_build_speakers_from_diarized_segments`
  (record.py:283).
- **What it reads:** the segments `resolve_segments_path(..., ANALYSIS)` gives, the ad-free
  sidecar first. From each segment it takes `speaker` (or `speaker_id`), `speaker_label` and
  `speaker_role` (record.py:330-355). It never reads `voice_type`.
- **When it reads English:** `_prepare_base_metadata_objects` runs at metadata_generation.py:4638,
  before `run_translation_stage` at :4711.
  - In the pass that translates an episode, `content.speakers` comes from the source-language
    segments, which this change does not touch.
  - Only a later metadata pass over an episode already translated reads English. Translation
    swaps the English render into the canonical `<base>.segments.json` (`_swap_in_translation`,
    artifacts.py:549-650). The English ad-free base copies `speaker`, `speaker_role` and
    `voice_type` from it (Common `stages/workflow/adfree_transcript.py:98`).
- **What changes on such a pass, read from the code:**

  | Field | Before this change (English segments had no `speaker` or role) | After |
  | --- | --- | --- |
  | `diarization_num_speakers` | the count of named labels | the raw-id count, as the source pass gives |
  | each entry's `voices` | `[]` | the raw ids |
  | each entry's `role` | the `detected_guests` hint, else `host` | the roster's role, as the source pass gives |

  - So after this change a later pass agrees with the first, where before it disagreed. The one
    remaining difference: a turn that holds two raw ids under one label gives all its English
    segments the first segment's `speaker`, so that label's `voices` can lose an id.
  - Not checked: which later passes exist (a reprocess, a metadata-only re-run); whether
    `run_show_translation` re-runs the speaker record. Nothing was run, and prod holds no
    translated episodes.

## 9. Operator review

_TODO_

## 10. Before apply / deploy

_TODO_

## 11. After apply / deploy

_TODO_

## 12. Retrospective

_TODO_

## Not covered

- `corpus4` is 5 episodes. None has an opening cross-promo or an English ad cut, so the cross-promo
  detector's grouping by `speaker` instead of `speaker_label` is not exercised by the measure; on
  an episode where one named voice spans several raw ids, or one raw id carries two labels, the
  detector's runs could differ. Not measured.
- The display numbering ("Unidentified speaker N") is not read here; the record checks the fields
  the reader is given, not the reader.
- The metadata reader that writes `content.speakers` from the ad-free segments is not traced: on a
  translated episode it may now see roles and voice types it did not, and what it writes is not
  measured. (Traced in code since, §8's step-8 conditions, 2026-12-14. What that trace did not
  check, and nothing ran: which later metadata passes over an already-translated episode exist (a
  reprocess, a metadata-only re-run), and whether `run_show_translation` re-runs the speaker
  record. Only such a pass reads the English segments. Database holds the trace among its
  after-deploy checks.)
- The whole-unit fallback: 0 of the corpus's 393 units take it; unit tests only.
- Migration digests: `translation/artifacts.py` is inside 0068's code closure. `check_landing`
  refuses 0068 as stale before this change (tree digest 79ac1ac46e9f at 70da82a1d) and after it
  (04dcedaa0eb8), the same single refusal (`make gates-changed STAGED=1`: the one failure,
  `test_every_registered_migration_under_the_regime_is_allowed_to_land`); 0068's re-measure at the
  lock is on the code with this change. Which other open migrations' closures hold the file is not
  listed here.
- Translated episodes ingested before this change keep their English segments without the fields;
  none exist on prod.

## Review history

**Non-compliant: launched without a token budget (2026-12-14).** My first step-8 reader (launched
2026-12-14T09:57:40Z) was given "Budget: 5 minutes" and no token budget, against method §4a. It
used 39,844 tokens. Database ruled to move it out of §8 rather than delete it; the gate judges the
compliant review above. Its budget line and block, verbatim as they stood in §8:

Review budget: minutes 5, tokens not set at launch (the review used 39,844)

```text
REVIEW translated_segments_voice_fields  2026-12-14  commit 9cc04e32e  reviewer sonnet fresh  minutes 5
INPUTS READ: CORPUS_CHANGE_METHOD.md §4a; this record §1-§7 and Not covered (at 0a5be24ce); ingestion scratchpad item10/tr_render_compare.py and item10/tr_excerpts.md; git show 9cc04e32e -- src and its message; 0a5be24ce's message. Not opened: the Common test file (its result taken from the record).
PREDICTION vs GATE: 35 rows, 35 equal; differs: none (counted from the script's rows; §7 states PASS with every row as predicted).
REQUIRED ITEMS: segment per verdict n/a (no migration); refusals n/a (no apply); code clean 9cc04e32e; undo n/a (no apply); second apply n/a (no apply); census vs gate suffixes n/a (no apply); not-covered present (6 entries); ci-fast log missing, acceptable under the batch-3 rule (changed-file gates until the lock; make gates-changed STAGED=1 quoted).
AFTER-STATE READ: 5 changed voices read, 5 right, 0 wrong; spot checks 2 of 3 pass (El Hilo 0.0 s and 138.2 s; the Player's English labels not checked, allowed by the record).
OPEN CALLS: 0068's one stale refusal, the same at 70da82a1d, its digest moved by this file: accept, re-measure 0068 at the lock. The cross-promo detector groups English by speaker and can cut more on such episodes; fixture-only: accept as intended. The whole-unit fallback (0 units in the corpus) is unit-tested only: accept.
DOUBTED NUMBER: none
VERDICT: GO  all 35 replay rows equal the dated prediction, the diff is the minimal voice carry on both render paths, label and text unchanged.
```

Builder's note on it, as it stood: the review counted §7's rows rather than seeing the script's raw
output; the full output is in this session's transcript (`tr_render_compare.py`, `PASS`, EXIT=0).
