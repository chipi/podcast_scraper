---
id: 0071_source_publishers
class: full
status: landed
issue: none (the operator opens issues; batch 3, database's queue, 2026-12-11)
touches:
  - src/podcast_scraper/upgrade/migrations/m0071_source_publishers.py
  - src/podcast_scraper/upgrade/registry.py
---

# 0071: each stored source's publisher, from the publisher registry

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4, full class.

Why full: the rows gate counts any migration that writes a row as full (0063's record, "Why
full"). This one writes `sources.publisher_id` only, which is not a content table, and is expected
to move no gating number.

Number and version: id `0071_source_publishers`, `to_version` 2.8.21, set by database on
2026-12-11. 0070 (`0070_entity_type_counts`) is 2.8.20; 2.8.19 is unused, since 0069 is not a
migration (it runs through the first nightly; the lock run-sheet §3.10). The regime gates on
registry order, not on versions (`upgrade/rows.py` `prepare_regime`): at the lock 0071 is
registered after 0070 and runs after it (corrected 2026-12-12; the first text predated 0070's
code).

## 1. Intake

- **The finding.** Nothing wrote `sources.publisher_id`. `db/corpus_rows.py` named it "left to
  others", and no code in `src` set it.
  - On m0068_measure (prod's 2026-12-11 dump) it is NULL on all 100 sources (20 news, 80
    podcast). Rehearsal shows the same.
  - Its one reader is the rows graph's `PUBLISHED_BY`: `db/graph.py` `_published_by_out` and
    `_published_by_in`, and the scoped edges in `slice_items`. So no source in a rows graph slice
    reaches its publisher.
- **What does not read it.** No other surface reads the column:
  - the publisher page and its counts read the item's `type_attrs.publisher_id` and the registry
    (`server/routes/corpus_news.py`, `server/news_access.py`);
  - "via" uses `registry.for_source` (`news_items._via`);
  - the KG index uses the item's publisher (`server/kg_index.py`);
  - the rows-built KG file's `PUBLISHED_BY` comes from the item's `type_attrs.publisher_id`
    (`db/artifacts_from_rows.py`);
  - no view, enrichment or search surface derives from it (grep over `db/views*`, `search/` and
    `enrichment`).
  - Player has no hits for `publisher_id` in a 2026-11-26 checkout. That checkout is two weeks
    old, so this is not evidence about today's Player.
- **The rule.** The column is an FK to `entities.entity_id`, ON DELETE SET NULL (corpus_0024).
  - A registry publisher's id is its org entity's `natural_id` (rehearsal: org:hacker-news,
    org:bbc, org:nvidia).
  - The value is that row, not its canonical: the graph joins on `entity_id` and emits
    `canonical_id`, so a merge is followed at read time. No code deletes entities.
- **The writer, landed first** (d2dce78a3 on batch-3/public, not yet deployed). `corpus_writer.publisher_entity_id`
  is the one rule. `merge_source(conn, source_id, registry)` sets the column on every item sync,
  after the KG import that writes the org entity. The withdraw path and `import_corpus` set it
  too. This migration applies the same function to the sources already stored.
- **Database's decisions, 2026-12-11.**
  - The registry is read from `$PODCAST_PUBLISHERS_FILE` (prod's path is in the runbook), and
    its sha256 is recorded in the run's message.
  - The run is refused when the registry names none of the stored sources, so the shipped
    sample registry cannot pass on prod vacuously.
  - The `merge_source` call moves after the KG write.
  - `import_corpus` is folded into the writer.

## 2. Outcome and baseline

- **Outcome.** Every source the registry names, whose org has an entity row, holds that row's
  `entity_id`, and every other source holds NULL. The rows graph then shows `PUBLISHED_BY` for
  those sources.
- **Baseline, m0068_measure, read only, 2026-12-11.**
  - `psql m0068_measure: SELECT content_type, count(*), count(publisher_id) FROM corpus.sources
    GROUP BY 1` gives `news_article|20|0` and `podcast_episode|80|0`.
  - 15,300 entities of type `org`.
  - org:hacker-news, org:bbc, org:nvidia and org:andreessen-horowitz are all present as entity
    natural ids (4 of 4 checked).

## 3. Diagnosis by loss

One cause, total loss: no writer existed, so 100 of 100 sources miss the edge. How many of them
the fix reaches depends on prod's registry, which names sources by KG Source id; section 4 counts
it.

## 4. Prediction

Dated: 2026-12-11

**Snapshot and evidence.**

- The snapshot is m0068_measure, prod's 2026-12-11 dump.
- The registry is prod's copy at
  `~/.local/share/closelistening/0071-measure/publishers.prod-20261211.yaml`: sha256
  `4173d9aae1a082eae2e6057d640e12ab39f3d329c45cba8c39d1ed486639aef2`, 3,935 bytes.
  - Database checked that it equals prod's host file `/srv/podcast-scraper/corpus/publishers.yaml`
    (mtime 2026-12-10 19:21:19Z).
  - It is kept out of the public repo (the operator, 2026-11-20), so this record holds its path and
    sha, not its text.
  - It has 20 publishers and 21 listed sources; BBC has two.
- The script is the scratchpad's `predict_0071.py`. It reads in one READ ONLY transaction with the
  same rule as `publisher_entity_id`.

**The run's counts, as integers:**

| count | predicted |
| --- | --- |
| sources | 100 |
| named_by_registry | 20 |
| set | 20 |
| cleared | 0 |
| unchanged | 80 |
| no_entity_row | 0 |

- **Reached.**
  - All 20 news sources.
  - BBC's two sources share one entity (org:bbc, entity 1145), so 19 distinct publishers.
- **Not reached.** The 80 podcast sources: the registry names no podcast source, so they stay NULL
  and count as unchanged.
- **Listed, not stored.** One registry source, `source:6e5787f5d9019b5f05f5`, is not a source on
  the snapshot. Nothing is written for it.
- **What must not move.**
  - No other column of `sources`. No row of any other corpus table, apart from the regime's own
    record of the run (its receipts, run and ledger rows, and the revision bump).
  - Receipts: 20, one per set source.
  - No entity is created; `entities` keeps 15,300 rows of type org.
  - No gating scoreboard number moves, since no scoreboard reads the column.

**Revision 1, after the step-5 read (2026-12-11).**

**What the migration writes.** It sets `publisher_id` only, through `ctx.rows.update`, as 0063
does.

- It does not call `merge_source`, and it passes no `updated_at`.
- On the 20 set rows `publisher_id` changes and every other column stays as it was, `updated_at`
  included.
- On the other 80 rows nothing changes.
- Sources with any other column changed: 0.

**The 20 sets, by identity.** Each pair is the source's natural id, then the entity id it will
hold, then that entity's natural id.

| source | entity_id | org |
| --- | --- | --- |
| `source:086cf7ee8196a5b52f17` | 5742 | org:south-china-morning-post |
| `source:0f90c142536df2544caf` | 93413 | org:import-ai |
| `source:140216a5b6554dde3d4e` | 69274 | org:bank-for-international-settlements |
| `source:14333881097406c7c46f` | 34949 | org:rest-of-world |
| `source:16bca3c1a6d06a99f1f7` | 95853 | org:stat |
| `source:1796df62c4a287ccaef6` | 1145 | org:bbc |
| `source:2360e62852151e6e3104` | 66677 | org:techcabal |
| `source:2c152edcbf5a6dc45984` | 52235 | org:quanta-magazine |
| `source:416290f643d7574e2fa0` | 106326 | org:the-conversation |
| `source:5d6759a8aa07a056bc96` | 108247 | org:the-diplomat |
| `source:7170fc473d11956d2f13` | 113643 | org:ars-technica |
| `source:795a5369f7cef7f208f8` | 87208 | org:mit-technology-review |
| `source:7aae8f2de4f5bbb6df8d` | 117789 | org:simon-willison |
| `source:8c3d9d5d77bb3a8307bb` | 118249 | org:the-verge |
| `source:91cba085b21b72ec6d05` | 8047 | org:meduza |
| `source:94537534d0ee5d247dde` | 1145 | org:bbc |
| `source:97656cefc7b0673b2ad5` | 9877 | org:federal-reserve |
| `source:a8c3140f4b866cb9bc76` | 10276 | org:hacker-news |
| `source:d592eddffea98806b157` | 12175 | org:nature |
| `source:fa080031bb9f0725b354` | 43640 | org:al-jazeera |

**Graph outcome.**

- 20 PUBLISHED_BY edges, source to org, over 19 distinct orgs.
- All 19 org rows are their own canonical (`canonical_id = entity_id`, read on the snapshot), so
  each edge ends at the org listed above.
- Duplicate natural ids: 0. `entities_natural_id_key` is a UNIQUE constraint, so
  `scalar_one_or_none` cannot see two.

**Before and after, as integers.**

| count | before | after |
| --- | --- | --- |
| `count(publisher_id)`: all sources | 0 | 20 |
| `count(publisher_id)`: news | 0 | 20 |
| `count(publisher_id)`: podcast | 0 | 0 |
| `entities` rows | 141,707 | 141,707 |
| `entities` rows of type org | 15,300 | 15,300 |
| `migration_receipts` rows | 674,461 | 674,481 (20 added) |

**Gating numbers** (S1, S1n, S1c, S2, S3, S6, S7-wrong, S12, A1): each one's difference is 0.
0071 writes no GI, KG, transcript or content table, which is all they read. `gating_moves` is
`{}`.

**Rows added after the second step-5 read (ACCEPT, 2026-12-11).**

| population | predicted |
| --- | --- |
| `sources` rows with only `publisher_id` changed | 20, the table above |
| `sources` rows with every column equal | 80, the podcast sources, none named by the registry |
| `source:6e5787f5d9019b5f05f5` (listed, not stored) | no row before or after; none is created |
| the 19 orgs merged away (`canonical_id != entity_id`) | 0 |
| receipts by table | `sources` 20, every other table 0 |
| `migration_runs` rows | 14 before, 15 after (one apply run) |
| `corpus_migrations` ledger rows | 4 before, 5 after (one `0071_source_publishers`, status applied) |
| `corpus_revision.revision` | 702 before, 703 after (a run with receipts bumps it once) |

Section 6's "a source the registry does not name is cleared" is a scenario test of the rule. On
this snapshot no source holds a publisher yet, so the prediction is `cleared` 0.

**Step-8 spot checks** (the step-5 readers', added unchanged):

The second reader's checks, added to the first's below:

- Both BBC sources hold entity 1145.
- `updated_at` is byte-equal before and after on every source.
- The receipts delta is exactly 20, all `sources`.
- `entities` stays at 141,707 rows, 15,300 of type org.
- The 0-cleared case is shown on the snapshot.

1. `publisher_id` matches the table above for all 20, with 0 mismatches. It is NULL on all 80
   podcast sources, and no row exists for `source:6e5787f5d9019b5f05f5`.
2. Both BBC sources hold entity 1145, and the receipts count is exactly 20.
3. The before/after diff of `sources` shows only `publisher_id` changed, on exactly 20 rows.
   `entities` is unchanged at 15,300 org rows.
4. The run's message records sha `4173d9aa…aef2`, and a run on the sample registry is refused.

- **The guard.** The run is refused when the registry names none of the stored sources. The
  shipped sample registry has 4 `org:example-*` publishers and names 0 of the 100 (measured with
  the same script), so it is refused.

### Revision: `registry.py` registers 0082

Dated: 2026-12-19T17:07Z

`upgrade/registry.py` is a path this record lists, so registering 0082 is a revision of it (0068's
record, revision 5, carries the change). `registry.py` gains the import
`m0082_adfree_cut_on_rows.AdfreeCutOnRowsMigration` and one entry after
`BridgeIdsOnTheirRowsMigration()`; no other line.

- **This migration's module, list and plan do not change:** no line of its file, its list or its
  plan inputs is touched, and its behaviour is not (the registry only names classes).
- **Its code digest does change.** `upgrade.registry` is in every migration's import closure here
  (`outcome_hook.module_closure`: 597 modules, `podcast_scraper.upgrade.registry` among them), so
  any edit to `registry.py` moves the one digest they share (now `23d5efcd5d88`, the same for
  0068 and 0070 to 0081). Its shipped outcome (code digest `2caccc7b…`) is already stale against
  the tree (`23d5efcd5d88`) and stays so; it is rebuilt on the chain
  at the lock (run sheet §2 item 3), as revision 4 of 0068's record already says.
- **Must not move:** this record's gate integers, the order of the registered ids.

## 5. Acceptance

Dated: 2026-12-11

Two fresh reviewers (sonnet, read-only, no context from this session), each given sections 1-4
and the code named there:

1. **REVISE** (minutes 4). It found these gaps:
   - no identity list for the 20 sets;
   - "no other column" left unstated against `merge_source`;
   - no edge count, and canonical ids unchecked;
   - gating numbers unnamed;
   - no counts for entities, receipts or `count(publisher_id)`;
   - duplicate natural ids unaddressed.

   Revision 1 answers each in section 4. It corrects one premise: 0071 sets `publisher_id` only
   and does not call `merge_source`, so `updated_at` does not move (no `onupdate`, no trigger on
   `sources`).
2. **ACCEPT** (minutes 5), with five rows to add: the populations for changed and unchanged
   rows, the regime's own rows as integers, the listed-not-stored source, the 80 by population
   plus 0 merged orgs, and receipts by table. Each is added in section 4.

The step-8 spot checks are both readers', listed in section 4.

### Acceptance of the `registry.py` revision

Dated: 2026-12-19T17:10Z

One fresh reader (sonnet reviewer, `Review budget: 8 minutes`) read this revision and 0068's,
0070's, 0072's, 0073's and 0075's in one pass: "RECORD 0071: accept". It confirmed the stored
outcome's digest `2caccc7b` and that `upgrade.registry` is in the closure (via the parent
package's `__init__.py:30`, a `TYPE_CHECKING` import that `outcome_hook._imports` counts). No
contradiction in this record.

## 6. Build

- The migration and its tests: a35a84b35 on `batch-3/public` (`git branch -r --contains
  a35a84b35` gives `origin/batch-3/public`; it is not on main until batch 3 merges).
- The writer: d2dce78a3, with its tests (`test_corpus_writer.py` publisher cases,
  `test_db_import_corpus.py`, `test_db_news_recheck.py`, `test_db_graph.py` `PUBLISHED_BY`).
- The migration's scenario tests were written before its code:
  `tests/integration/upgrade/test_m0071_source_publishers.py`.
  - A named source with an entity is set.
  - A publisher with no entity row stays NULL, is named in the message, and is never created.
  - A source the registry does not name is cleared.
  - A registry naming no stored source is refused.
  - The dry run writes nothing.
  - A second apply is refused, and undo then apply writes the same.

## 7. Measure

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068 and 0070 applied in registry order. Its host registry
`/work/infra/rhx/corpus/publishers.yaml` has sha256 `4173d9aa…aef2`, prod's file of §4.

- The gate report, `0071_source_publishers.gate.json`, was measured 11:10:14Z at
  `rehearsal/batch-3-lock` 0c89a7366 on a clean tree, in a transaction rolled back on rhx itself.
  - sources 100, named by the registry 20, set 20, cleared 0, unchanged 80, no entity row 0.
  - `rows_changed` 20, all `sources`; verify ok, "20 source(s) hold their publisher, 80 NULL".
  - `applied_before`: 0055, 0063, 0066, 0068, 0070.
- Every integer equals §4's prediction and run sheet §3.3.

## 8. Verdict

A fresh reader (sonnet reviewer, launched by Public, about 3 minutes, 65k tokens) read this
record, the migration, its tests, the gate report above, the registry files and run sheet §3.3.

- Its findings:
  - all seven counts equal the prediction and §3.3;
  - `applied_before` is right;
  - `6 passed` on the module's tests;
  - the run reads the registry only through `for_source(...).publisher.id`, so 9b's file (one
    comment line differs from prod's, Common b304ec21) writes the same entities;
  - a wrong registry that still names some sources is not caught by the guard; only the sha check
    catches it.
- Undo and a second apply are tested on synthetic data only, not run on rhx.

Verdict: GO WITH CONDITIONS

- **C1** At the lock, the host file's sha256 is checked before the dry run, and the dry run's
  message shows `/app/output/publishers.yaml` with the same sha (met: §10 steps 2 and 3).
- **C2** This record filled and the gate report committed (met: this commit).
- **C3** §10 states what a missing or unreadable registry does (met: §10 step 3).

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070 applied) from the lock at 28a7d59f2 (clean tree), with prod's registry sha256
`4173d9aa…aef2` (rhx's `publishers.yaml.bak-20261219-9b`), 23:22:05Z, rolled back: class `full`,
`rows_changed` 20, `plan_sha256` `3da369e6…` and verify ("20 source(s) hold their publisher, 80
NULL") all equal to §7; `code_digest` `ac154a04…`.
`upgrade/outcomes/0071_source_publishers.json`, outcome
5dac655c481ad7f769fa8dc6ab006d50466882e79c1abf297052e35aba9dd470. It replaces outcome e152dd3c.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0071_source_publishers` on the gate report of §7. `upgrade/outcomes/0071_source_publishers.json`,
outcome e152dd3c58953fd6cca7c3f2460f86661ba07a7cb9024eb4436832b750c083c2. It is rebuilt at the lock from the gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 0996f7a57 (clean trees), 2026-12-20T15:41:36Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 20, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0071_source_publishers.json`, outcome cff508bbcccd94cbc32227739c0dc52ea26b68e1c8aff825bcdebaf7120758d8. It replaces outcome 5dac655c.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at b843cb0f7 (clean trees), 2026-12-21T09:35:15Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 20, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0071_source_publishers.json`, outcome 77dae625817aa9ef485b5114fd27ea18d9057f7cba1acc1e4cb96bbb91163972. It replaces outcome cff508bb.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 1b58fe4e2 (clean trees), 2026-12-21T15:15:04Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 20, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0071_source_publishers.json`, outcome 60d68b0f0f5b3e36ebef5f20f40454b3f0bfa6499daf3f4c48c10a24044c38df. It replaces outcome 77dae625.

## 9. Operator review

Not started.

## 10. Before apply / deploy

Dated: 2026-12-12

The runbook, at the lock, after 0070 (registry order) and before 9b:

1. **Which registry the run reads.** `corpus-cutover` runs the Common api image
   (`docker-compose.podcast-db.yml:129-131`, infra main 8655186, `CL_IMAGE_COMMON_API`, built as
   `podcast-scraper-stack-api` by Common `.github/workflows/images.yml:38`). That image sets
   `ENV PODCAST_PUBLISHERS_FILE=/app/output/publishers.yaml` (Common main fc4ac74,
   `docker/api/Dockerfile:22`). `/app/output` is the `corpus_data` volume (`podcast-db.yml:148`),
   bound to `PODCAST_CORPUS_HOST_PATH` (`docker-compose.prod.yml:333-338`), which the deploy writes
   as `/srv/podcast-scraper/corpus` (`.github/workflows/deploy-prod.yml:457`). So the run reads the
   host file `/srv/podcast-scraper/corpus/publishers.yaml` with no `-e`. Infra's compose files set
   no `PODCAST_PUBLISHERS_FILE` themselves (`git grep` over infra origin/main: none).
2. **Check the file is the measured one** before the dry run: its sha256 on the host equals
   `4173d9aae1a082eae2e6057d640e12ab39f3d329c45cba8c39d1ed486639aef2` (§4). Different: stop; the
   prediction is for that file.
3. **Dry run:** `"${CUT[@]}" python -m podcast_scraper.cli upgrade run --database --dry-run`.
   Expected: set 20, cleared 0, unchanged 80, receipts 20; its message names
   `/app/output/publishers.yaml` and the sha of step 2 (different path or sha: stop).
   A refusal "names none of the stored sources" means the run read the image's sample or no file
   (a missing file loads as an empty registry, `publishers.py:138-139`): stop and check step 1.
   An unreadable file raises from `read_text` (`publishers.py:140`) and the run fails; that path
   has no test.
4. **Apply:** the same without `--dry-run`. Its verify: every source holds the publisher the
   registry names, every other source NULL.
5. **Spot checks** (§4, step 8): both BBC sources hold the same entity; `count(publisher_id)` on
   `sources` is 20; the receipts delta is 20, all `sources`.
6. **Undo,** if a check fails: `"${CUT[@]}" python -m podcast_scraper.cli upgrade undo
   --migration 0071_source_publishers`; it restores the 20 receipts (NULL).
7. **9b comes after,** not inside this runbook: replacing the host file with Common's registry
   moves which publishers the next corpus write sets (the writer reads the same file,
   `corpus_writer.py:701`, `:1146`; the nightly's image sets the same path, Common
   `docker/pipeline-llm/Dockerfile:19`). Until 9b the nightly keeps what 0071 set, since both read
   the same file.

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 08:23:29Z to 08:23:40Z, release b87eef2, migration run 20 ok, verify ok, 20 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: 60d68b0f0f5b3e36ebef5f20f40454b3f0bfa6499daf3f4c48c10a24044c38df
Module sha256: 62942762de827ee91ed044f49b1494f3ef66e27747a8657a3a85beaf6dd926fc

## 11. After apply / deploy

On prod on 2026-12-22: the apply run ok and its verify_rows ok (migration_runs.result.verify), and the shipped outcome sha256 equals the one the run was stamped with.

The lock's after-measures on prod, 2026-12-22 (the run sheet; prod's values, relayed by the database
session):

- **Identity step (run sheet 3.12c), 13:47:47Z to 14:08:52Z:** build 16 published, 119,949
  clusters, 132 canonicals moved, twin repairs 0, `write_plan` 115.5 s, total 1,257.5 s;
  projections build 33. The dry build had counted 110 moves; the other 22 are members created
  after build 8, and each one's live canonical equals the dry build's target.
- **Section 4 step 1, the incremental index, 14:51:19Z to 16:38:16Z:** exit 0, peak memory 2.73
  GiB of 6 GiB. An earlier start at 14:20:51Z exited 2 on a command-line flag and wrote nothing.
  `check-corpus` PASS 37 of 37, `natural_id_refs` PASS.
- **Section 4 step 2:** the feeds spec 33ea4273; `enrich` 16:41:09Z to 16:53:01Z, status ok,
  566.6 s (`insight_density` and `insight_sentiment` 662 of 662, `guest_coappearance` and
  `grounding_rate` 1 of 1); projections build 34; `corpus_revision` 2874; `config_hosts_feeds` 1.
  A dry identity build after it: 0 moves, rolled back. The identity step after it: inputs
  unchanged, build 16 stays, twin repairs 0.
- **Run sheet 3.13 spot checks:** pass on build 16. Two wrong merges are known (squire with
  square; one canonical of kominers) and are batch 4's item 68.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

## 12. Retrospective

Not started.

## Not covered

- The guard refuses a registry naming none of the stored sources. A wrong registry that names
  some is caught only by §10 step 2's sha check, by hand.
- A missing registry has no test of its own; it reaches the tested "names none" refusal through
  `load_registry`. An unreadable one is not tested.
- Undo and a second apply ran in tests on synthetic data, not on rhx.
- The 20 `(source, entity)` pairs of the gate's plan were not checked one by one against §4's
  identity table; the plan carries source ids only.
- Prod's file at the lock is not seen here: rhx has the 2026-12-15 read (`4173d9aa…aef2`).
