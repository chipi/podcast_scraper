---
id: vllm_declared_window
class: full
status: open
issue: batch 4 backlog item 28
touches:
  - src/podcast_scraper/providers/vllm/vllm_provider.py
---

# vllm_declared_window: a declared vLLM window smaller than the served one is kept

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Every section is filled
before the step after it starts. A skipped step is written `MISSED: <what and why>`, and it counts
only once this record has a line `Operator accepted: YYYY-MM-DD <what>`.

This is a pipeline change for new runs. It writes no stored rows or files, and it has no migration.

## 1. Intake

`VLLMProvider._verify_served_model` (`providers/vllm/vllm_provider.py:281`) sets
`max_context_tokens` to the server's advertised `max_model_len` unconditionally. A profile's
smaller `vllm_max_context_tokens` is overwritten, and every transcript budget grows to the served
window.

- The field's own description says a declared window is the deployment's: "0 = undeclared; the
  provider then discovers it from GET /v1/models".
- `openai_max_context_tokens` exists so that "a deployment that serves less than the model
  supports can say so".
- `served_context_tokens` lets the smaller of two windows win (learned against declared).

`prod_dgx_full.yaml` declares `vllm_max_context_tokens: 65536` and `llm_served_context_tokens:
65536`. `llm_served_context_tokens` has one reader, the scrape-time episode gate
(`workflow/stages/scraping.py:329`). The counted path (`clip_transcript_to_budget`, the KG window)
reads `served_context_tokens()`, which is `max_context_tokens`. So nothing caps the counted path at
the declared 65536 today.

## 2. Outcome and baseline

The outcome is the window the provider budgets against: `max_context_tokens` after the check.

| Declared | Advertised | Today | After |
| --- | --- | --- | --- |
| 65536 | 131072 | 131072 | 65536 |
| 131072 | 32768 | 32768 | 32768 |
| 0 | 32768 | 32768 | 32768 |
| 65536 | none | 65536 | 65536 |

The prod server's actual advertised window is not known here. It is the prod session's read after
the deploy. Below, 131072 is ASSUMED.

## 3. Diagnosis by loss

One cause: the assignment at `:281` does not compare with the configured window. Nothing is lost
from stored data. The loss is in new runs: a budget larger than the window the profile says the
deployment serves.

## 4. Prediction

Dated: 2026-12-22T08:32Z

Registered with the eval session before the measure ran: on `rhx_clone_rebuild4`, the number of
items whose summary or KG input would be newly clipped (over the declared 65536 budget, within the
assumed 131072 one). The prediction was **0 at 3.48 chars per token, at most 2 at 3.15**.

**It MISSED at the screen.** The screen found 80 items at 3.48 and 119 at 3.15. Its definition:
every bias toward more, a 25-char label bound per segment, reserves R + I = 18,432 tokens (above
any real one), and each item's longest current document. The cause of the miss: I took the
record-cited "longest corpus item" (3271, 25,788 words) as the corpus maximum without checking it.
120 items screen longer.

**The exact pass over the 120 screened items** rebuilt each served body with Public's own
`joined_body` and `served_document`, at 3.48 chars per token, still with R + I = 18,432:

| Body | In the band | Max overflow (tokens) | Items |
| --- | --- | --- | --- |
| transcript, ad-free | 11 | 7,862 | 114, 138, 805, 1861, 1863, 1869, 3277, 3285, 3290, 3729, 7285 |
| transcript, raw | 11 | 7,862 | the same 11 |
| transcript, cleaned | 2 | 1,810 | 114, 138 |
| article | 0 | 0 | (item 5800 is over both windows, so this change does not move it) |

**Against the real reserves.** The clip sites reserve 2,048 (quotes), 3,741 (KG at 10 topics and
15 entities) and the summary's `max_length` (default 800), each plus its prompt overhead. Per item,
the declared 65536 clips the ad-free input only above this reserve (`vllm_declared_window.thresholds.py`):

- **Counted path** (`/tokenize`, 3.48): the lowest threshold is 10,570 tokens (item 138). At any
  reserve up to 10,000: 0 items.
- **Estimate path** (only while `/tokenize` is down, the code's 3.15): the lowest threshold is
  4,811 (item 138). At a reserve of 6,000: 1 item (138); at 8,000: 2 (138, 1863); at 10,000: 4
  (138, 1863, 1869, 3285).

**The registered prediction for the deploy**, as the eval session set it: 0 items newly clipped on
the counted path, and at most 4 (138, 1863, 1869, 3285) during a `/tokenize` outage.

Scripts, which print ids and counts only (the URL file is an argument and is never printed):

- `vllm_declared_window.screen.py <url file>`;
- `vllm_declared_window.exact.py <url file> <out.json>`;
- `vllm_declared_window.thresholds.py <out.json>`.

Rerun from the committed copies: the rows are identical to the first run.

Not covered:

- the real tokenizer (not reachable offline; 3.48 is the code's measured corpus rate);
- the prompt overhead per stage;
- prod's actual advertised window. If prod advertises 65536 or less, nothing changes at all.

## 5. Acceptance

The eval session read the design and the measure (2026-12-22) and accepted both. Its reasoning on
the outage case: those items would otherwise run past the window prod says it serves.

## 6. Build

- **Tests first:** `tests/unit/podcast_scraper/providers/test_vllm_declared_window.py`, 8 tests.
  At the old source: "3 failed, 5 passed". The 3 failures are the declared 65536 overwritten
  (`assert 131072 == 65536`), the budget derived from it, and the INFO line. The 5 that pass
  already are the other rows of §2's table and the configured-not-attribute guard. They hold
  today and pin the mutants below.
- **Source:** `_verify_served_model` reads `declared = cfg.vllm_max_context_tokens`. When
  `0 < declared < advertised`, it keeps `declared` and logs "the declared %s is smaller and is
  kept". Otherwise it behaves as before.
- **Results:** the new file plus `test_vllm_provider.py`: "32 passed".
- **Mutants:** 4 of 4 killed (`mutate.py`, each file restored and its sha256 checked).

| Mutant | Killed by |
| --- | --- |
| M1 max for min | `[declared_smaller_is_kept]` |
| M2 the declared window ignored (today's code) | `[declared_smaller_is_kept]` |
| M3 the advertised window ignored when one is declared | `[served_smaller_wins]` |
| M4 the min against the attribute, not the config | `test_the_min_is_against_the_configured_window_not_a_default` |

## 7. Measure

_TODO_: after the deploy, the prod session reads the served window; then the counted-path clips of
the 11 items.

## 8. Verdict

_TODO_
