# 0085: the committed apply on g85, bars 2-8

The bars of `0085_asr_loops_cut.md` ("Bars, measured on rhx_clone_rebuild4 before any prod step",
as restated and amended there), measured on 2026-12-24 by applying 0085 for real on `g85`.
`g85` is Infra's pg_dump/pg_restore copy of `rhx_clone_rebuild4`, made for this run and dropped
after it. Ids and counts only. No transcript text is in this file or in the files beside it.

## How it ran

- **Code:** Public at 575429d0b's module and list, plus the held registration (a local commit,
  not pushed). Common is loaded through 0081's shim from the checkout the gate used.
- **Runner:** run as the migrator, through `upgrade.rows.run_migration` and `undo_migration`
  with no regime. The registration is held, so there is no shipped outcome and no outcome hook.
  The measuring scripts follow 0087's committed-apply scripts. They load the private package by
  path and stay out of this repository.
- **Order:** before measure, apply (run 78), after measure, undo (run 79), measure, apply
  (run 80), the enrichment re-run, undo (run 83) and a control re-run, apply (run 82) and a
  treated re-run. Every apply wrote 16,625 receipts on 134 items, the gate's `rows_changed`.
  Every undo restored 16,625 with no refusal. The apply took 111-145 s and the undo 53-57 s.
- **Gate report:** the rolled-back gate on `rhx_clone_rebuild4` is
  `../0085_asr_loops_cut.gate.json`. Its `clone` field holds the URL with the password masked,
  as in the earlier gate reports.

## Bar 2: the dry run reproduces §4

`bar2_gaps.py` (output in `bar2_gaps.out`) wraps the gate's rolled-back apply on
`rhx_clone_rebuild4` and records the cut rounds per item and every chunk of the 134.

- **Later rounds:** 10 on 7 items: 273 r2; 687 r2-r4; 2565 r2-r3; 3185 r2; 3407 r2; 3484 r2;
  3576 r2.
- **Chunks of the cut items:** 4,441 in all.

  | Where, against the cut | Total | What the migration did |
  | --- | --- | --- |
  | Over it | 156 | rebounded 116, deleted 1, moved and changed 12, moved and unchanged 27 |
  | After it | 360 | moved and changed 89, moved and unchanged 271 |
  | Before it | 3,925 | none moved |

- **Field meanings in the gate's `apply_counts`:**
  - `chunks_moved` (101) counts only the chunk rows the migration changed: 89 after the cut plus
    12 over it.
  - `chunks_after_cut` (360) counts every chunk after the cut, changed or not.
  - `chunks_over_cut` (156) counts every chunk over the cut.
  - `chunks_rebounded` (116) plus `chunks_deleted` (1) is 117. The other 39 of the 156 over the
    cut moved (12 changed, 27 unchanged).

## Bar 3: the reference detector

Eval's reference is eval-data `projects/asr_loops` at 28d40492: `scan.py`, `looprate15.py`,
`final.py` and `gi_overlap.py`, through `run_eval28.py`. Before the run, each of its 11 scripts
was byte-compared with the blob at 28d40492: all equal. The engine reported `g85` as its
database.

| Stage | Before (after the undo) | After the apply | Flagged after, not before |
| --- | --- | --- | --- |
| `final_ids.json` | 134, all of the 134 | 0 | none |
| `loops15.jsonl` candidates | 303, 134 of the 134 | 182, 13 of the 134 | none |

The restated bar is 0 of the 134 after the apply, and no item newly flagged. It passes.

## Bar 4: what must not move

Digests per table, after the apply against after the undo. The undo equals before (bar 8).

- **Outside the 134:** all 23 per-item tables are equal.
- **Inside the 134, the counts:** insights -2, evidence -7, insight_support -7,
  insight_attribution -1, insight_mentions -20, search_chunks -1, as §4 predicts.
- **Flags:** `served` and `unusable` are identical for all 8,186 items across the second apply
  (0 differ).

## Bars 5 and 6: the SQL verifies and turns

Both run inside the apply's verify, which passed on every apply: "134 item(s): their documents
hold their segments' text, evidence, chunks and timings inside, and the rule flags the expected
items only; 136 segment(s) on 24 item(s) whose timing words did not spell their text before the
cut either".

## Bar 7: enrichment

**The stale sets** (insight_density and insight_sentiment alike), of the 134:

- before the apply: 27;
- after the apply: 43, all in the 134;
- newly stale: 16 (7, 676, 687, 787, 1013, 1329, 1786, 1845, 2325, 2800, 2851, 3181, 3185,
  3407, 3484, 6667);
- no longer stale: 0.

**The control.** A re-run on its own cannot separate 0085's effect from a re-run's. So the same
enrichment ran on the before state (control) and on the applied state (treated): the same code,
the same day, profile `prod_dgx_full` (prod's nightly profile, from `enrichment_runs`), and all
3,958 episode bundles. Both had 0 failed enrichers. Treated against control:

- **Episode-scope, other items:** insight_density and insight_sentiment are equal on all 3,825.
- **Episode-scope, item 1013:** one insight fewer, the deleted insight 147669.
  - insight_density: `total_insights` 65 to 64, `counts.mid` 28 to 27.
  - insight_sentiment: `total_insights` 65 to 64, `counts.positive` 30 to 29.
- **Episode-scope, item 3407:** equal in both enrichers. Its deleted insight 113090 has
  `surfaceable` false, and both enrichers drop an insight that is not surfaceable
  (`is_surfaceable_insight`), so it was never in their input. The record's "on 1013 and 3407"
  was a prediction error.
- **grounding_rate:** keyed by `episode_id`, 3,956 episodes in both states, the same set. Only
  1013 (grounded 69 to 68, total 71 to 70) and 3407 (grounded 36 to 35, total 36 to 35) change.
  The corpus totals drop by 2, the 2 deleted grounded insights. The list's order differs between
  the runs; its content does not.
- **news_connection, and temporal_velocity's corpus document:** only the run's timestamp differs
  (`measured_at`, `now`). temporal_velocity's 5,339 entity rows are equal.
- **topic_theme_clusters, topic_cooccurrence_corpus, guest_coappearance:** equal.
- **Fingerprints:** 133 of the 134 carry their current one. Other items' stored fingerprints are
  unchanged (3,825 of 3,825).

## Bar 8: the undo

`measure2` over all 165 base tables, before against after the undo:

- Every data table is equal.
- The ledger tables differ, as any apply and undo makes them differ: `corpus_migrations`,
  `migration_runs`, `migration_receipts`, `corpus_revision`.
- **The projection tables:** the generic undo drops the projection builds and builds one
  (2 builds before, 1 after). The new build's content equals `rhx_clone_rebuild4`'s published
  build in all 7 projection tables: cluster_reach, entity_item_counts, entity_type_counts,
  entity_weeks, person_rankings, topic_relations, topic_speakers.

## Not covered

- **Item 2565** (`served` 0, `unusable`) has no episode bundle, so the enrichment CLI cannot
  re-run it, and its fingerprint stays stale. This misses the letter of "all 134 current" in
  bar 7. Eval puts it to the operator.
- **person_web and org_web** were not run: they call outside services, and 0085 does not change
  the entities they read (Eval's ruling).
- **Bar 4, row by row inside the 134:** unedited segments' text and times, `cleaned` variants and
  the other insights' rows are not compared one by one. Only the per-table counts inside are.
- **Staleness outside the 134:** current fingerprints were computed for the 134 only. Outside
  them, bar 4 shows the rows unchanged, and a fingerprint is computed from rows.
- **`scan38.py` against the reference:** scan38 is Public's reading of the written rule, not the
  reference. After the apply it flags 4 of the 134: 676, 1045, 2565 and 3188, all mid-episode
  stretches of 15-28 words. The reference's final rule flags none of them, so the two disagree
  on those 4. The reason is not established.
- **The runs' extra choices:**
  - the enrichment re-run read as g85's `corpus_ro` and ran one enricher at a time, because the
    migrator role on rhx allows 2 connections;
  - a first re-run limited to the 134's bundles also limited the corpus-scope enrichers. It was
    discarded, and its results are not used above.
