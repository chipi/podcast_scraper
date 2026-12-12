# Batch 3 lock: the data run-sheet for prod (draft)

Drafted 2026-12-12 by ingestion, on database's request. This is what prod runs after the batch 3
deploy, in registry order: 0068, the projection build then 0070, 0071 (then publishers.yaml, 9b),
0072, 0073, 0074, 0075, 0076, 0077, then 0069 through the first nightly.

- **Sources.** Every fact comes from one of these, cited at the point of use:
  - a change record (`docs/wip/changes/<id>.md`; Public's, except 0074 and 0076, which are in
    Common);
  - database's `docs/wip/batch3-list.md` section C ("DB-plan");
  - the code, at Public batch-3/public ed8a3aac9 and Common batch-3/common 8f161615.
- **Gaps.** Where a source is silent, the sheet says **NOT STATED**. It does not fill the gap.
- **Integers.** Each expected integer names the clone it was measured on. Every clone is a copy
  of prod's 2026-12-11 dump. Prod's own numbers come from the lock's measurement on a fresh dump;
  none is predicted here.
- **Status.** A draft. Nothing here is a go. Every step runs on the operator's go in prod's chat
  (DB-plan C, "each on its own go").

## 1. Mechanics every rows migration shares

- **Command.** `python -m podcast_scraper.cli upgrade run --database [--dry-run] [--yes]
  [--reply-snapshot DIR] [--accept-plan-diff FILE]` (`upgrade/cli_handlers.py:70-120`).
- **Role.** The migrator: `PODCAST_DATABASE_MIGRATOR_URL` (`db/settings.py:23`;
  `migrator_engine`, `db/engines.py:115-141`).
- **Where it runs on prod: NOT STATED** for batch 3. The cut-over ran its steps in the
  profile-only one-shot `corpus-cutover` service, the only service with the migrator URL
  (database's `cut-over-prod-steps-20261201.md` lines 99-104). No batch 3 document names the
  container.
- **One migration per run.** `run --database` applies only the first pending registered rows
  migration (`cli_handlers.py:600-604`). Without a TTY it refuses unless given `--yes`
  (`_confirm_rows`, `cli_handlers.py:537-543`). `--reply-snapshot` goes to whichever migration
  is first pending (`cli_handlers.py:613-619`).
- **The outcome hook refuses (exit 3) before anything is written, a dry run included**
  (`rows.py:909-934`, `outcome_hook.py:128-149`), when:
  - there is no shipped outcome `<id>.json` with a GO verdict on clean code;
  - the migration is not first pending;
  - prod's applied set is not the clone's `applied_before`;
  - the installed code's digest is not the outcome's `code_digest`.

  Consequences:
  - each outcome is built at the lock, on the release's final code, on a clone that has every
    earlier migration of this sheet applied, in this order;
  - any code change inside a migration's import closure after its outcome is built stales that
    outcome.
- **Shipped outcomes today:** Public `0051`, `0055`, `0063`, `0068`; Common up to `0066`. There
  are none for 0070-0077. Each is a lock step (method §7-§8, `build_outcome.py`).
- **Other exit codes** (`cli_handlers.py:14-19`):

  | Exit | Meaning |
  | --- | --- |
  | 1 | refused, or `verify_rows` failed (rolled back) |
  | 4 | the plan differs from the clone's, not accepted |
  | 5 | the row scoreboard differs (applied; the undo is named) |
  | 6 | committed, an after-commit surface failed |

- **Undo.** `python -m podcast_scraper.cli upgrade undo --migration <id> [--dry-run] [--yes]`
  (`cli_handlers.py:140-145`, `653-669`).
  - It restores the receipts of the migration's last run, all or nothing. It refuses if any row
    has changed since (RFC-135 §4).
  - It touches nothing outside the receipts: no search rows, projections, enrichment outputs or
    files.
  - Undo runs in reverse order. That an undo of an earlier migration is refused after a later
    one rewrote the same rows is inferred from the all-or-nothing rule, not tested on these
    chains.
- **Derived surfaces are manual.** `AFTER_COMMIT_SURFACES` and `IN_TRANSACTION_SURFACES` are
  empty (`rows.py:67,70`), so no migration here refreshes anything itself.
- **Each apply bumps `corpus_revision`.** The published projection build is then behind the
  corpus (`projections.inputs_now`, `db/projections.py:634`).

## 2. Order and registration: read before the lock

1. **Registry order** (DB-plan 9a, 9c; RFC-139 line 440): 0068, 0070, 0071, 0072, 0073, 0074,
   0075, 0076, 0077. `to_version` runs 2.8.18, 2.8.20-2.8.27; 2.8.19 is unused.
2. **Today only 0068 is registered** (Public `upgrade/registry.py:126`).
   - 0070, 0071, 0072, 0073, 0075 and 0077 (Public) and 0074 and 0076 (Common) have modules and
     tests but are not registered. Each record says it registers at the lock, after 0068 lands:
     the change gate refuses an edit to `registry.py` while 0068's record is open.
   - 0076 was registered in Common's `stages/extension.py` from 4382d2b2 until b7ce3650
     (2026-12-12, database). With Common installed, it would have been first pending right after
     0068, ahead of 0070-0075.
   - **Rule (database, 2026-12-12): all of batch 3's data changes register at the lock, in this
     order.** A Common migration registers in `extension.py`, a Public one in `registry.py`;
     both join one sorted list (`registry.get_migrations`).
3. **Registering in order is not enough.** The first-pending rule sees only registered ids.
   - If the release registers all nine at once, the hook enforces the order: each refuses until
     the one before it is applied.
   - If they are registered one release at a time, nothing orders them across releases. Whether
     batch 3 ships all nine registrations in one image is **NOT STATED**. Owner: database.
4. **Outcomes chain.** Each outcome's `applied_before` names every earlier migration, so the
   lock's measurement runs this whole sheet on one clone, in order, and builds each outcome
   there. 0069's record wants its measurement on that same chain (§4 item 4).

## 3. The steps

### 3.1 `0068_summaries_from_stored_replies` (Public, 2.8.18)

- **Record:** §10 (runbook), §7, §8 (GO WITH CONDITIONS). DB-plan A.1 and C.8.
- **First:**
  - prod at schema head with `db upgrade`, at the deploy (record §7, lines 385-387);
  - 0068's outcome rebuilt on the final code. The shipped `code_digest` 50e5f019 is stale: 0077
    record §7 quotes the landing test, "the tree's is ef5d7ecc5b40". DB-plan A.1 says
    55e604d54 moved it and asks for step 7 in full;
  - prod's applied set is exactly 0055, 0063, 0066 (the outcome's `applied_before`);
  - the reply snapshot is re-made just before the apply (condition 1).
- **Commands** (record §10):
  1. As corpus_ro: `PODCAST_DATABASE_CORPUS_RO_URL=<corpus_ro> python -m podcast_scraper.cli
     upgrade reply-snapshot --replies <pull.jsonl> --out <dir>`. `<pull.jsonl>` comes from
     `docs/wip/0068-measure/lf_census_pull_since.py`, start 2026-10-01, run on the mini. The
     dir is mode 700 and its files 600.
  2. `python -m podcast_scraper.cli upgrade run --database --dry-run --reply-snapshot <dir>`.
     Expect exit 4, with the plan's differences from the clone. Allowed kinds: `prod_only`,
     `differs` (inputs_sha256 only), `clone_only` with its cause. A `RowsRefused` is a stop.
  3. The accept JSON: `migration`, `outcome_sha256`, `operator_go`, and entries of
     `meta, kind, fields, cause`.
  4. `python -m podcast_scraper.cli upgrade run --database --yes --reply-snapshot <dir>
     --accept-plan-diff <accept.json>`. `--yes` is needed only without a TTY; the record's line
     has no `--yes`.
  5. The five landing lines in the record: Applied on prod, Operator go, Outcome sha256, Accept
     sha256, Module sha256.
- **Verify:** "54 row(s) hold the whole summary, other keys unchanged". The run refuses
  whole on a row equal to neither the old path nor the new.
- **Undo:** `upgrade undo --migration 0068_summaries_from_stored_replies`. Measured on
  m0068_measure: 54 of 54 rows byte-equal after the undo.
- **Expected, on m0068_measure** (prod dump 2026-12-11, sha256 603528847e…; gate
  2026-12-11T09:20Z at da450b07c):
  - written: 54 items (26 podcast, 28 news), 54 receipts; `summary_bullets` 26,
    `summary_short` 6, `summary_text` 6; news `summary` 28; `already_new` 0; refusals 0;
  - snapshot omitted: 3,714 paths equal, 16 no row, 1 already new, 9 neither;
  - `plan_sha256` 1b28d432…;
  - left alone: `search_chunks` 132,010 and `embeddings` 769,937.
- **Derived:** search docs are stale until the first nightly (database's call (b); 36 docs on
  26 podcast items re-embed). The check after the first nightly is DB-plan D.10:
  `psql "$CORPUS_RO_URL" -v run=<apply run id> -f docs/wip/0068-measure/search_after_nightly.sql`,
  which must show 36 of 36.
- **Owner:** prod runs it; Public built it; database drives.

### 3.2 The projection build, then `0070_entity_type_counts` (Public, 2.8.20)

- **Record:** §1, §4, §6 and §10's two bullets; §7, §8 and the rest of §10 are not started.
  DB-plan 9a.
- **First:**
  - schema `corpus_0035_entity_type_counts` (it creates the table). Who runs `db upgrade` for it,
    and when: **NOT STATED** in the 0070 record. The 0068 record says prod runs `db upgrade` at
    the deploy;
  - 0070 registered and first pending; its outcome built at the lock (none exists).
- **Commands:**
  1. As pipeline_rw (`PODCAST_DATABASE_PIPELINE_RW_URL`): `python -m podcast_scraper.cli db
     build-projections`. It takes its own leases (`db/cli_handlers.py:50-52`).
  2. Immediately after, as the migrator: `python -m podcast_scraper.cli upgrade run --database
     [--dry-run]`.
  - The record states only the order ("the projection build (`build-projections`), then 0070",
    §10). The command lines are read from the code, not from the record.
- **Refuses** with `RowsRefused` "build the projections first" when the published build's inputs
  are not `inputs_now` (`m0070_entity_type_counts.py:51-58`). Any write between the two steps
  (a nightly, another migration) makes 0070 refuse.
- **Verify:** for the published build, each entity's type rows sum to its `entity_item_counts`
  items and insights, and no type row names an entity without a counts row (`m0070…py:93-158`).
- **Undo:** `upgrade undo --migration 0070_entity_type_counts` deletes the inserted rows. The
  projection build is not undone.
- **Expected, on c0070_dry** (a copy of c0069_base with corpus_0035 applied; build 10, made with
  the new code, its type rows then removed): inserted 101,652; unchanged 0; entities 97,592;
  `rows_podcast_episode` 60,325; `rows_news_article` 41,327.
  - **Not prod's expectation.** A build on the batch 3 code writes `entity_type_counts` itself
    (`db/projections.py:328`, `:700`), and m0070 counts a present row as unchanged
    (`m0070…py:70-72`; test `test_a_build_the_new_code_made_has_every_row_and_nothing_is_written`).
  - So after step 1 on the deployed code, the expected result is inserted 0 and unchanged equal
    to the build's rows. This is inferred from code and test; no record states it.
- **Derived:** none beyond the build. "No reader reads the new table yet" (record §1).
- **Owner:** the run order and the registration are database's (record §10). Who runs the
  projection build: **NOT STATED**.

### 3.3 `0071_source_publishers` (Public, 2.8.21), then 9b (publishers.yaml)

- **Record:** §1-§6; §7-§12 are `_TODO_`, so **§10, the runbook, is empty**. DB-plan 9a and 9b
  refer to "its runbook" and "record steps 1-6 (a35a84b35)". I did not find a35a84b35 in the
  tree.
- **First:**
  - registered after 0068 lands and measured at step 7 on m0068_measure with prod's registry
    (DB-plan A.3a). Step 7 has not been done;
  - prod's registry sha256 is `4173d9aa…` (3,935 bytes; record §4).
- **Command:** `python -m podcast_scraper.cli upgrade run --database [--dry-run]`, with
  `PODCAST_PUBLISHERS_FILE` set to the registry (`publishers.py:129-132`).
  - The host file is `/srv/podcast-scraper/corpus/publishers.yaml` (record §4).
  - **The container path is NOT STATED** (the record points to the empty runbook). The run
    message records the path and its sha256 (record §1).
- **Verify:** every source holds the publisher the registry names, and every other source
  holds NULL.
- **Undo:** `upgrade undo --migration 0071_source_publishers`, which restores
  `sources.publisher_id`.
- **Expected, on m0068_measure** with the registry copy `publishers.prod-20261211.yaml`:
  - sources 100; named 20; set 20; cleared 0; unchanged 80; no_entity_row 0;
  - receipts 20; `count(publisher_id)` 0 → 20 (all news);
  - `source:6e5787f5…` is listed in the registry but not stored, so no row is created.
- **Derived:** none. Only the rows graph's `PUBLISHED_BY` reads it (record §1).
- **9b, after 0071** (DB-plan 9b): replace prod's `publishers.yaml`, the host file and the
  `/app/output` copy, with Common `config/news/publishers.yaml` at b304ec21 (sha256
  `9719f820…`; only the header line differs). Then record the new sha.
  - How each copy is replaced, and an undo: **NOT STATED**.
  - Owner: prod, on the go.

### 3.4 `0072_published_names_completed` (Public, 2.8.22)

- **Record:** §1-§6, "Cross-change" and "Not covered". There are no §7-§12 headings, so there is
  no runbook, verdict or outcome.
- **First:** 0071 applied; the shipped list sha256 `3640a0b1…` (610 entries); verdicts from
  Common 165a4342.
- **Command:** `python -m podcast_scraper.cli upgrade run --database [--dry-run]`, with no
  option. This is generic; the record has no runbook.
- **Refuses whole on:** an entry with no verdict; an applying `undecidable`; a chained rename; a
  target with no entity; a voice in an unexpected state; a segment with two turn prefixes; a
  quote that does not slice after the write (record §1).
- **Verify:** every written voice holds the list's state in raw and adfree; no unnamed voice's
  old name is a turn prefix; every evidence row of the items slices; every corrected document's
  body hash is its segments'.
- **Undo:** `upgrade undo --migration 0072_published_names_completed`. Integration tests show
  every touched table restored. Search vectors and `speaker_count` are not restored.
- **Expected, on m0068_measure** (predicted 2026-12-11T21:36; dry run on m0072_dry): voices
  written 52; episodes 46; receipts 24,803; segments changed 9,740 raw / 9,740 adfree; documents
  corrected 39 / 39 / 10.
- **Derived** (record §3, "Not covered"):
  - the projections build after the commit;
  - the next incremental index re-embeds 1,457 chunks and 2 quotes. Database's condition (show
    on the clone that it re-embeds exactly those) is not done;
  - `canonical_insights.speaker_count` stays stale until the next nightly groupings build.
- **Owner:** prod. Who runs the index and projection steps: **NOT STATED**.

### 3.5 `0073_voice_records_agree` (Public, 2.8.23)

- **Record:** §1-§6; §7 and §8 are `_TODO_`.
- **First:** 0072 applied (record §1).
- **Command:** `python -m podcast_scraper.cli upgrade run --database [--dry-run]`, with no
  option. This is generic.
- **Verify:** no served raw or adfree segment keeps a null label on a voice; every diagnostics
  voice agrees; the 7 listed voices hold their new state; evidence slices.
- **Undo:** `upgrade undo --migration 0073_voice_records_agree`, which restores every touched
  table (integration test).
- **Expected, on c0073_dry** (a copy of m0068_measure with 0072 applied; dry run 2026-12-12):
  7 voices written; 1 entity minted ("Chris Odinet"); 187,974 receipts; 1,000 items; segments
  labelled with the voice id 175,381.
- **Derived:** **NOT STATED.** The record has no derived-surface section.
  - It hides 23 insights (organisation voices), which changes what projections count.
  - 0073 also leaves a body out of step with its segments in 43 episodes. It relabels one of
    two voices that shared a name without adding the turn break (found by 0076's chain run; see
    3.8). Database asked Public on 2026-12-12 whether that shows in the transcript view,
    snippets or evidence offsets. Open.
- **Owner:** prod; Public built it.

### 3.6 `0074_quotes_inside_one_turn` (Common, 2.8.24)

- **Record** (Common): §1-§7 and §10; §8, §9, §11 and §12 are not started.
- **First:** 0072 and 0073 applied; registered at the lock after 0073 and before 0075.
- **Command:** `python -m podcast_scraper.cli upgrade run --database [--dry-run]`, with no
  option, under the migrator (record §10 step 1).
  - Measured on the clones with `run_migration` plus `max_parallel_workers_per_gather = 0`,
    because of the clone container's 64 MB `/dev/shm`.
  - Prod's Postgres was not checked for that limit (record §7).
- **Verify:** the removed quotes and their support are gone; no served podcast quote spans two
  voices or starts with its label; trimmed quotes slice; `insight_grounded_is_quoted`,
  `attribution_is_first_speaker` and `evidence_ms` hold on the touched items; ranks as given.
- **Undo:** `upgrade undo --migration 0074_quotes_inside_one_turn`. Measured on c0074_dry:
  2,554 of 2,554 restored, sha256 of 5 tables equal.
- **Expected:**
  - on the chain, `c0073_dry` with 0072 and 0073 applied (code 10f18fc9): 2,904 receipts; 363
    quotes removed; 331 trimmed; 105 insights left ungrounded; ranks changed 1,450; attribution
    deleted 85, inserted 6;
  - on c0069_base (before 0072 and 0073): 2,554 receipts; ranks 1,093; attribution 94 / 4.
- **Derived** (record §10, in the record's order):
  - an incremental `index` (no `--rebuild`, never `index-two-tier`). Until it runs,
    `check-corpus natural_id_refs` fails: 363 orphan quote embeddings on the simulation;
  - `db build-projections`;
  - `podcast enrich --output-dir <corpus> --only <ids>` for the 201 items, with
    `grounding_rate,guest_coappearance,insight_density,insight_sentiment`. `person_web` and
    `topic_consensus` are the operator's call.
- **Owner:** ingestion built it; prod runs it. Who runs the derived steps: **NOT STATED**.

### 3.7 `0075_insight_voice_flags` (Public, 2.8.25)

- **Record:** §1-§8 (built 2026-12-12, ed8a3aac9). §8: "**Not ready to apply** until the
  operator's §5 C1 and C2 are recorded":
  - C1: the 96 no-quote insights shown again;
  - C2: the 649 hidden, and 4 episodes that headline the fallback.
- **First:** 0074 applied; registered at the lock after 0074 (§8).
- **Command:** `python -m podcast_scraper.cli upgrade run --database [--dry-run]`, with no
  option. Generic; the record has no §10.
- **Verify:** every served insight's flags follow its first quote.
- **Undo:** `upgrade undo --migration 0075_insight_voice_flags`. On c0075_meas: 825 restored,
  and the census returned to `census_chain0074.out`.
- **Expected, on c0075_meas** (a copy of c0073_dry with 0072-0074 applied): 825 receipts; 150
  items; `insights_changed` 825; `type_changed` 824; `surfaceable_changed` 798 (649 hidden, 149
  shown again).
- **Derived:** **NOT STATED.**
  - The enrichers read insights whose `surfaceable` is not false (record §5,
    `_loaders.py:195`), so the 96 enter enrichment at its next run.
  - Projections follow the corpus revision (§1 mechanics).
- **Owner:** Public built it; prod runs it.

### 3.8 `0076_turns_from_rows` (Common, 2.8.26)

- **Record** (Common): §1-§8 with Revision 1 (b7ce3650, 8f161615). A fresh reader gave ACCEPT
  WITH CONDITIONS, all met in 8f161615 (§8); §9-§12 are not started.
- **First:** 0072-0075 applied; registered at the lock after 0075.
  - It reads only `content_items`, `documents`, `segments`, `audio_fingerprints` and
    `item_sidecars` (`m0076…py`, `_ITEMS` and `_SEGMENTS`).
- **Command:** `python -m podcast_scraper.cli upgrade run --database [--dry-run]`, with no
  option. Generic; §10 is not started.
- **Verify:** every written item holds the turns it was given (sha256 of the turns array).
- **Undo:** `upgrade undo --migration 0076_turns_from_rows`, which restores updated bodies and
  deletes inserts. This is shown by the integration tests, not on a clone.
- **Expected, on c0073_dry** (0072-0074 applied; Common 8f161615): 2,282 receipts; inserted
  2,176; updated 106; unchanged 1,553; `from_body_spans` 43; `not_a_diarized_screenplay` 7;
  `invariant_failure` 0. The receipts hold about 40 MB on c0069_base; not measured on the chain.
- **Derived:** none stated. "Nothing reads turns" (record §1).
- **Owner:** ingestion built it; prod runs it.

### 3.9 `0077_summaries_from_unparsed_replies` (Public, 2.8.27)

- **Record:** §1-§7 (dry run only) and §10; §8, §9, §11 and §12 are not started. There is no
  gate and no outcome.
- **First:**
  - registered after 0076;
  - the parser fix, Public 14bb34223;
  - the evidence file `~/.local/share/closelistening/item30/generations.jsonl` (4,114
    generations).
  - 0077 imports 0068's helpers, so any change to m0068 stales 0077's digest too.
- **Commands** (record §1, §10):
  1. The snapshot, through `make_reply_snapshot(corpus_ro_engine(), <generations.jsonl>, DIR)`
     called from a script. `upgrade reply-snapshot` is hard-wired to 0068's maker
     (`cli_handlers.py:707`).
     - **Who writes that script for prod, and where it runs: NOT STATED.**
     - It must keep exactly the 6 ids: 6 files plus `manifest.json`, dir 0700, files 0600.
  2. `python -m podcast_scraper.cli upgrade run --database --dry-run --reply-snapshot DIR`, then
     the same without `--dry-run`.
- **Verify:** "6 row(s) hold the written summary, other keys unchanged".
- **Undo:** `upgrade undo --migration 0077_summaries_from_unparsed_replies`. Item 481 goes back
  to 12 keys, each news article to 5 or 6. Shown by fixtures, not on a clone.
- **Expected:**
  - on c0069_base: items 6; written 6 (podcast 1, news 5); `already_new` 0; receipts 6;
    snapshot omitted 3,788 (row holds a summary 3,771, no row 16, parse not valid 1);
  - on c0073_dry (0072-0074 applied, 0068 undone; 2026-12-12): the same integers.
  - 0068 never writing these 6 is inferred from `m0068…py:17-22` (it writes only the summary
    keys a row holds, and the 6 hold none). Not measured with 0068 applied.
- **Derived** (record §10):
  - the incremental index, `python -m podcast_scraper.cli index --output-dir DIR` (no
    `--rebuild`, never `index-two-tier`). It walks every served podcast item and skips the rest
    by fingerprint;
  - item 481's `embeddings` 29 → 38;
  - news is indexed in LanceDB `news`, which reads no summary.
- **Owner:** DB-plan 9c says ingestion; the record sits under Public's change gate.

### 3.10 0069 through the first nightly (not a migration)

- **Record:** Public `0069_identity_every_type.md`, §1-§4 and "Not covered". It has no §5-§12.
  RFC-139 lines 436-441.
- **What applies it:** the first nightly's identity build on the batch 3 code. There is no flag
  (Common cac331f0 removed `SOURCES_MODE` and `FORMATION_MODE`). An identity publish is followed
  by a projections build (Common 314b7897).
- **First** (record §4):
  - the O2 table repeated at the lock with a current index;
  - the undo proof repeated on the fresh dump;
  - the measurement on a fresh prod dump with 0068, 0070, 0071 and 0072-0076 applied in order.
    0077 is not in the record's list;
  - an independent reviewer's verdict: not done.
- **Expected, on c0069_r1 / c0069_base** (Common a0b43311 vs a69acab7): 58 members moved (15
  orgs, 43 people), 58 served canonicals lost; themes 3,420 → 4,397; storylines 118 → 118.
  **Not prod's:** none of the batch 3 data changes was applied there.
- **Undo:** redeploy the previous release. The identity build then moves the 58 back (record
  §2b, measured on c0069_undo, `undo_compare` "differ: 0").
- **Derived** (record §4 item 3, in order after the identity publish):
  - the projections build recording the published identity build;
  - the search-index rows of moved members ("targeted rows, never a rebuild");
  - `person_web` and `org_web`;
  - themes and storylines.
  - **Owner: NOT STATED.**
- **Go:** the deploy go, given with the outcome table and the reviewer's verdict (record §1).

## 4. Derived steps: per migration, or once at the end

No record says any derived step may wait for the end of the chain. I searched the nine records
for "once at the end", "after all" and "one index build": nothing. The rest of this section is
my proposal, for database to rule on.

- **Search index.** 0068 (until the first nightly, by database's call), 0072 (1,457 chunks),
  0074 (363 orphans, 331 re-embeds) and 0077 (9 rows on item 481) all name the incremental
  `index`, one full walk that skips unchanged items by fingerprint.
  - One run after 0077 covers all four (inferred from the records' description of the walk).
  - Between 0074 and that run, `check-corpus natural_id_refs` fails (0074 record §10).
  - The first nightly also runs it. Whether the batch may wait for the nightly: **database's
    call.**
- **Projections build.** 0070 needs one immediately before it. 0072, 0073, 0074 and 0075 each
  move `corpus_revision`, and 0069's first nightly publishes an identity build followed by a
  projections build.
  - One build after 0077 serves readers on the final rows. Until then the published build is
    behind the corpus. Whether any reader refuses a stale build: not checked.
- **Enrichment for 0074's 201 items** (four deterministic enrichers): no other record asks for
  enrichment, so it has no reason to wait. 0075's 96 newly shown insights are read at the next
  enrichment run. Whether 0074's `--only` run should follow 0075 so it reads the final flags:
  **NOT STATED**; I recommend after 0075.
- **9b (publishers.yaml):** a file step, tied to 0071 (DB-plan 9b).

## 5. Disagreements and gaps

1. **Order versus registration** (§2): all nine register at the lock. Whether they ship in one
   image is NOT STATED.
2. **0068's outcome is stale:** 50e5f019 against the tree's ef5d7ecc5b40 (0077 record §7). DB-plan
   A.1 asks for step 7 in full on the final code. The 0068 record does not mention 55e604d54.
3. **0070's prod expectation:** the record's 101,652 inserts assume absent type rows. Run as
   DB-plan 9a orders it, after a build on the deployed code, it inserts 0 (§3.2). No record
   says so.
4. **0071:** the runbook (§10) is empty. DB-plan 9a and 9b cite it, and A.3a cites "a35a84b35,
   record steps 1-6". The container path of `PODCAST_PUBLISHERS_FILE` is NOT STATED.
   - 0071's lines 19-23 ("2.8.19 and 2.8.20 are reserved for 0069 and 0070, neither written
     yet … 0071 applies before them") predate 0070's code and contradict DB-plan 9a.
5. **0072:**
   - "Not covered" says "§6 checks both" (the index re-embed and `speaker_count`); §6 has no
     such check, and there is no §7;
   - three counts differ from 0064's file prediction, "not known now".
6. **0073:** no derived-surface section. Its relabel leaves 43 bodies out of step with their
   segments (§3.5; open with Public).
7. **0076's record** says "last in batch 3's registry"; 0077 comes after it.
8. **0077:** DB-plan 9a's order omits it, 9c includes it, and 0069's record §4 omits it from the
   chain.
   - The snapshot script for prod has no owner.
   - DB-plan 9c names ingestion as its owner; the record is in Public.
9. **DB-plan 9c census:** "1,277 voices" and "708 insights" are in no record. 0075's census
   sums to 754 before 0074 and to 824 after it (0075 §4).
10. **Clones under two names:** the records do not say that m0068_measure and c0069_base are the
    same dump. 0068 gives sha256 603528847e…; the others say "prod's 2026-12-11 dump".
11. **No step has a shipped outcome, gate report or §8 GO beyond 0068.**
    - 0075's §8 is "not ready to apply" pending C1 and C2.
    - 0069 has no reviewer verdict.
12. **Roles:** the projection build runs as pipeline_rw, every migration as the migrator, and the
    0068 snapshot as corpus_ro. Where the migrator runs on prod (container or service) is NOT
    STATED.

**Steps with no owner:** the projection build before 0070; `db upgrade` for corpus_0035; the
derived steps of 0072, 0073, 0074, 0075 and 0069; 0077's snapshot script; how 9b replaces the
two file copies.

## Not covered

- I quoted the records' integers and did not reproduce them. The exceptions are 0076 and 0077
  on c0073_dry, which I measured on 2026-12-12.
- No command in this sheet was run against prod, or in prod's container, in this form.
- I did not read the infra repo's runbooks beyond one grep for `corpus-cutover`, or prod's
  compose files. Which container runs `upgrade run --database` after the cut-over is not
  known.
- Player and Studio were not searched for readers of any changed table.
- The undo-ordering claim (an earlier undo refused after a later rewrite) is inferred, not
  tested.
- The chain clones lack 0068 and 0071 (0068 undone on c0073_dry). No clone has had the whole
  sheet applied in order. That is the lock's measurement.
- The 0068 runbook's accept-file schema is quoted from the record, not checked against
  `outcome_hook.check_accept`.
