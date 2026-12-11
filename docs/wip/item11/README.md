# Batch 3 item 11: enrichment on rows, one core

Measured on the rehearsal copy (`m0068_measure`, the prod dump of 2026-12-11, 3,842 served
items) through `corpus_ro_engine()` with its 5 s statement timeout and pool 2 + 2, on an idle
local Postgres. Each script is read only; its output is beside it.

## (a) The enrichers' reads

| What | Before | After | Evidence |
| --- | --- | --- | --- |
| One pass of `load_gi` + `load_kg` over every bundle | 46.6 s | 31.9 s | `measure_loaders.out`, `reads_equivalence.out` |
| The run's fingerprint scan (full documents) | 49.9 s | 33.8 s | `reads_equivalence.out` |
| What each enricher reads (`READS`), old documents against new | | 53,788 projections, 0 differ | `reads_equivalence.out` |
| Fingerprints, batched against one item at a time | | 0 of 3,842 differ | `reads_equivalence.out` |
| Narrow GI against full GI minus quote `text`, `char_start`, `char_end` | | 0 of 3,842 differ | `narrow_equivalence.out` |

- Batching is the gain: a 50-item window is 25.2 s, its slowest GI batch 508 ms
  (`measure_loaders.out`). Item at a time, the statement is rebuilt per call
  (`profile_gi.py`).
- The narrow GI adds little: 21.5 s against 23.5 s, 342 MB of JSON against 412 MB
  (`narrow_equivalence.out`).
- An enricher walking several passes pays this per pass: person_web reads GI twice a bundle,
  temporal_velocity KG twice.

## (b) Cancel on timeout

Each attempt has its own `ctx.cancel_event`, set when its cap fires, when it is cancelled and
when the run's event is set; setting it does not cancel the run. Common's in-process enrichers
poll it in their fetch and score loops (`org_web`, `person_web`, `topic_consensus`,
`topic_similarity`); their bundle walks do not poll it.

## Not covered

- Prod timings: the numbers are an idle local server. Prod runs per-enricher pools of 1 + 1 for
  pipeline-llm and is loaded by the jobs beside it.
- The GI half of the reads comparison runs on the rehearsal copy only: public's fixture holds no
  insight rows (`tests/integration/enrichment/test_loaders_over_rows.py`).
- Prod raised three caps (from the database session, not read here): guest_coappearance 1200 s,
  grounding_rate 1200 s, news_connection 300 s. Their prod durations are not read here; whether
  they go back to their defaults is for the run after the deploy, on the operator's go.
- The bundle walks of the four in-process enrichers still run to their end after a cap; stopping
  them needs a poll inside the walks, in Common.
