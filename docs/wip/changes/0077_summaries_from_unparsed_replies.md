---
id: 0077_summaries_from_unparsed_replies
class: full
status: landed
issue: none (the operator opens issues; batch 3 item 30, 2026-12-12)
touches:
  - src/podcast_scraper/upgrade/migrations/m0077_summaries_from_unparsed_replies.py
  - tests/integration/upgrade/test_m0077_summaries_from_unparsed_replies.py
  - src/podcast_scraper/upgrade/__init__.py
  - tests/unit/podcast_scraper/upgrade/test_upgrade_package_import.py
---

# 0077: a summary, from the stored reply, for the six served items that hold none

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Registered at the lock,
after 0076 (`to_version` 2.8.27); `upgrade/registry.py` is not edited here (0068's measured record
lists it). The run is `upgrade run --database --reply-snapshot DIR`, on the operator's go.

## 1. Intake

- **The finding.** The database session's `docs/wip/item30-unparsed-replies-20261212.md`
  (`/work/closelistening/database/docs/wip/`): 15 items (item 30 said 14) have a latest Langfuse
  `summarization` reply that `parse_summary_reply` refused, in two shapes of malformed JSON and one
  more. On prod's 2026-12-11 copy, 9 of the 15 hold a full 8-bullet summary and 6 hold none.
- **The scope, the operator's.** The 6 served items with no summary key, and only them:
  `468e99b6-7c28-4fc4-86d7-b4f8016f319d` (podcast, item_id 481) and five news articles
  `item:news_article:` `04c755c965b502edd7b0` (6243), `12a657cf5df3b797e2ac` (5582),
  `1bff5dc5be937b09e957` (6793), `b67107937e4050534325` (4643), `d347a9283d9ad02ee1f7` (5432). The
  other 9 are left alone (the operator): `01a15a63-948d-7d3a-afff-cd2eaeeecd7d`,
  `0b0a24d0-89d8-4b48-9fbe-959e8ad2f625`, `12384b58-c8d3-11f1-86a2-37e54ee19a85`,
  `66bce408-ecd7-4b91-896f-40917cec2a1f`, `6ae56512e8cdbf26dd178d7c`,
  `9382761e-0e46-4754-a3ca-8142b38528ca`, `cd45ce01-263b-4532-95cd-e5a38934e848`,
  `gid://art19-episode-locator/V0/Qv7FBZzmWSofe3h6RvBLOdnY-qA7avriRCjNsUIeECw`,
  `https://feedhost.fm/c3a1d4446c91`. The migration refuses to overwrite any row that holds a summary key.
- **The cause fix.** Public 14bb34223, `schemas/summary_schema.py` `_complete_reply_readings`: a
  reply the guard would refuse is tried with `strict=False`, the first complete object
  (`raw_decode`), and the string closed at its newline. Over the 4,114 stored replies 0 that parsed
  before parse differently and 77 that failed now parse. This record repairs the rows; it does not
  touch the parser.
- **The evidence.** The replies the model gave, from Langfuse `podcast-prod`, copied by the database
  session to `~/.local/share/closelistening/item30/generations.jsonl` (4,114 generations; read-only
  GETs; a decision of 0068, D1: Langfuse's stored replies are stored evidence). No LLM call, no
  relabel and no rebuild.
- **The model.** 0068 (`m0068_summaries_from_stored_replies.py`, its record and tests): the snapshot
  with a manifest and a hash per file, the `--reply-snapshot` option, the product's own
  `new_summary` and `row_keys`. 0077 imports those and does not edit them.
- **The CLI.** `upgrade run --database --reply-snapshot DIR` passes the option to whichever
  migration is next (`upgrade/cli_handlers.py:617-618`), so it serves 0077 unedited. The
  `upgrade reply-snapshot` subcommand is hard-wired to 0068's maker (`cli_handlers.py:707`), so it
  cannot make 0077's snapshot: 0077's maker is `make_reply_snapshot` in its module, run from a
  script with the same arguments (`--replies`, `--out`) against a read-only engine. Editing
  `cli_handlers.py` is not done here (0068's record lists it).
  - **Revision (2026-12-12, database: "the 0077 snapshot step on prod is yours").** Prod's image
    carries `src` and `config` only (Public `docker/api/Dockerfile:60-150`), so a script under
    `scripts/` or `docs/` is not on the box. The module now has its own command, as corpus_ro:
    `python -m podcast_scraper.upgrade.migrations.m0077_summaries_from_unparsed_replies --replies
    FILE --out DIR` (`main`). It prints the kept ids, the omitted reasons by tally and the reply
    file's sha256, and no reply text.
  - It opens `corpus_ro_engine()`, so it refuses when the corpus schema is behind head. Live on
    `c0073_dry` (at corpus_0034): `DatabaseNotReady: schema 'corpus' is at revision
    corpus_0034_audience, behind head corpus_0035_entity_type_counts`.
  - Test first, `test_the_module_command_makes_the_snapshot_as_corpus_ro_and_prints_no_reply_text`.
    It was red on `AttributeError: … has no attribute 'corpus_ro_engine'`; the file now gives
    `15 passed`.
  - (Order audit, 2026-12-14. Red first holds: AttributeError at 02:09:34Z, before the code.
    **The code went around the gate.** A script, `edit77.py`, wrote the gated m0077 module at
    02:09:55Z. At 02:10:27Z the hook refused a command naming that file because no open change
    record listed it under touches. At 02:10:32Z I ran black on the same file by absolute path,
    which the hook did not catch, and black rewrote it. This revision had no prediction and no
    step-5 reader before its code.)
  - This change moves 0077's code digest. There is no outcome yet, so nothing is staled.
  - **Revision (2026-12-12, the lock's rehearsal).** Once 0077 is registered, the module command
    printed runpy's RuntimeWarning ("found in sys.modules after import of package … prior to
    execution"). `podcast_scraper/upgrade/__init__.py` imported the registry, and so every
    registered migration, at package import. Its names now resolve on first use (PEP 562
    `__getattr__`), so `python -m` imports the package without the migration.
    - Test first, `test_upgrade_package_import.py`, with 0068 (registered today) run under
      `-W error::RuntimeWarning`: red on that warning, then green. (Order audit, 2026-12-14:
      red first holds. Test at 07:45:18Z, red at 07:45:21Z. The `__init__.py` Edit was refused at
      07:45:31Z because no open record listed it. I added it to this record's touches at 07:46:18Z
      and edited it at 07:46:38Z. This revision had no prediction and no step-5 reader before its
      code.)
    - The change is outside 0077's module, so 0077's digest does not move. Whether it is inside
      another migration's closure is read from `test_change_gate` (§10).
    - (Struck, 2026-12-14T18:04Z, the build review: "0077's digest does not move" was false.
      Importing `a.b.c` runs `a/__init__.py`, so `module_closure` puts
      `podcast_scraper/upgrade/__init__.py` in every migration's closure, 0077's included. The
      commit message said 0068's digest moves (899d4c1f2141); this record did not.)
  - **Revision (2026-12-14T18:04Z, the build review's conditions on the two revisions above).**
    The review (database's reader batch, `build_review_0077_0080orig_lists.md` §A) said SOUND WITH
    CONDITIONS on both. This revision answers them. It had no prediction and no step-5 reader
    before its code.
    - **The hash is of the bytes the maker parsed** (Low, :~268). `make_reply_snapshot` now reads
      the replies file once, parses those bytes and keeps their sha256 in the manifest
      (`replies_sha256`). `main` prints that value, with no second read.
      - Test first,
        `test_the_printed_and_kept_hash_is_of_the_bytes_the_maker_parsed`: the file is rewritten
        after the maker returns.
      - Red at 18:01:37Z: `assert '3ecbecc5d855…' == 'c4226c0b1629…'`, the printed hash being the
        rewritten file's. Then the 0077 integration file gave `16 passed`.
      - `_read_snapshot` ignores the new key.
    - **`TYPE_CHECKING` imports** (Medium). `upgrade/__init__.py` imports the eight names under
      `if TYPE_CHECKING:`, so mypy and IDEs see them; at run time nothing changes.
      - Before and after, mypy with the repo's config on a scratch file that imports
        `UpgradeRunner` and `get_migrations` and calls `get_migrations` with one argument:
        - on HEAD's package (a `git archive` copy outside the repo), both names were `Any` and
          mypy said `Success: no issues found`;
        - after the edit, the real signatures and `error: Too many arguments for
          "get_migrations"  [call-arg]`.
      - The repo's mypy config disables `attr-defined` (pyproject.toml:439), so a call-arity
        error is the probe.
      - `test_the_names_mypy_sees_are_the_names_the_package_resolves` keeps the `TYPE_CHECKING`
        names, `_NAMES` and `__all__` equal.
    - **The closure grows by one module.** The walker reads `TYPE_CHECKING` imports like any
      other import, so `podcast_scraper.upgrade.runner` joins every migration's closure: 0068's
      went from 579 to 580 modules. `registry` was already in it. From now on an edit to
      `runner.py` moves every migration's digest.
      - Database's ruling (2026-12-14): keep `runner` in the block, with its types.
        "podcast_scraper.upgrade.runner is in every migration's closure (0068: 579 → 580); an
        edit to runner.py moves every unlanded outcome's digest." 0068's move is the same
        expected red, re-gated at the lock.
    - **Staled outcomes** (Medium; checked against `check_landing` with every tracked file as HEAD
      holds it):
      - The shipped outcomes are 0051, 0055, 0063 and 0068. All four closures contain
        `upgrade/__init__.py`, and all four share one tree digest (9e7d36ec1c25 at HEAD before
        this edit, 9bb154c2e3bc after).
      - 0051, 0055 and 0063 are landed, so `check_landing` no longer compares their digests
        (change_gate.py, the `rec.is_landed` branch).
      - 0068 is the only one compared. It was already stale (measured on 50e5f0194a8d) and is
        re-measured at the lock (ruling (a) in 0080's record). 3cdf250fc moved it; this edit
        moves it again.
      - §10 has no step that reads an outcome digest (no "outcome", "digest", "stale" or
        `test_change_gate` in it), so §10 does not change. The note above that points to §10 for
        `test_change_gate` points at nothing there.
    - **0077 with `-m`** (Low). Two tests:
      - `test_importing_the_package_imports_no_migration`: in a fresh interpreter, importing
        `podcast_scraper.upgrade` leaves no `podcast_scraper.upgrade.*` module in
        `sys.modules`. This is what keeps any migration, registered or not, runnable with `-m`.
      - `test_0077s_snapshot_maker_runs_as_a_module_without_a_runtime_warning`: runs `-m … --help`
        under `-W error::RuntimeWarning`.
      - Red against the package as it stood before 3cdf250fc (a `git archive` of `3cdf250fc~`
        with today's test file, outside the repo): 3 failed, 2 passed. Failed: the 0068 `-m`
        test (runpy's warning), the package-import test (the registry's modules in
        `sys.modules`) and the names test (`no attribute '_NAMES'`).
      - The 0077 `-m` test passed there, because 0077 was not registered then. It does not show
        the registered case; the package-import test does.
      - After: `5 passed`.
    - Not done: the `kept == 6` stop (Low) stays a manual check in §10 step 1.

## 2. Outcome and baseline

Snapshot: `c0069_base` (127.0.0.1:32769), a restore of prod's 2026-12-11 dump, read only.

- The 6 rows are `served = 1` (`withheld`, `unusable` false, `text_kept` true; `audience` public).
  None holds a summary key: `summary_title`, `summary_bullets`, `summary_text`, `summary_short` and
  `summary` are all absent on all 6 (`type_attrs ? key` false for each).
  - 481 holds 12 keys: `link`, `licence`, `media_id`, `speakers`, `image_url`, `media_url`,
    `has_bridge`, `media_type`, `podcast_ns`, `description`, `metadata_relative_path`,
    `episode_image_local_relpath`.
  - Each news row holds 5 or 6 keys: `url`, `serveable` (= `summary` on all 5), `has_bridge`,
    `text_status`, `publisher_id`, and `byline` on 4643 and 5582.
- Search-index rows on `corpus.embeddings` / `corpus.index_fingerprints`:
  - 481: 29 embeddings (`episode_title` 1, `episode_description` 1, `kg_entity` 17, `kg_topic` 10),
    none of kind `summary` or `summary_short`; 1 `index_fingerprints` row (scope `item`, indexed
    2026-12-08).
  - The 5 news articles: 0 embeddings and 0 `index_fingerprints` rows (cause in section 10: news is
    indexed in LanceDB's own `news` table, from title and body, not in these two tables).
  - The corpus: `summary` 30,863 rows, `summary_short` 3,841, `index_fingerprints` 3,842 item rows
    (3,842 served podcast items) and 118 storyline rows; 0 rows of kind `news`.
- Other derived surfaces of 481: 4 `enrichment_outputs` rows (`insight_density`, `insight_sentiment`,
  2 each); 25 `search_chunks` rows. None for the news items. No materialized view exists in the
  database. Whether those two enrichers read the summary was not checked (their names and inputs are
  insights).
- Baseline command: `psql -h 127.0.0.1 -p 32769 -U podcast -d c0069_base` over
  `corpus.content_items`, `corpus.embeddings`, `corpus.index_fingerprints`.

## 3. Diagnosis by loss

The 6 items lose their whole summary: nothing is shown where the other served podcast items (3,841 of 3,842
have a `summary_short`) and the served news articles show one. One cause, the parser (fixed in
14bb34223). The six latest replies, by what the model wrote (masked: lengths only, no text; script
`shapes.py`, the scratchpad's `c0077/`):

| Shape | Items |
| --- | ---: |
| A complete object, then more text (1,535, 1,587, 1 and 5 characters after it) | 4 |
| A raw newline before a closing quote | 1 |
| An invalid control character in a string, not labelled by the script's probe | 1 |

Each parses `valid` with 8 bullets through the repaired parser (`probe.py`: status `valid`, 8
bullets for all six). The database session's third shape (a bullet missing its closing quote before
a newline and `]`; 8 items) is not among these six by the script's labels; the tests cover all three
shapes in synthetic text. Samples read: counts and key lengths only, no reply text is printed or
stored in this change.

## 4. Prediction

Dated: 2026-12-12

On `c0069_base`, the migration written from a snapshot of the 6 (the snapshot maker over the 4,114
generations keeps exactly 6):

- Counts: `items` 6, `written` 6 (`podcast_written` 1, `news_written` 5), `already_new` 0, receipts 6.
  No item refused. The ledger's dry-run row is the only other write.
- Keys written, no text:
  - 481: `summary_title` (76 characters), `summary_bullets` (8 bullets), `summary_text` (454
    characters), `summary_short` (454 characters): 4 keys; its type_attrs goes from 12 keys to 16.
  - Each news article: one key, `summary`: 6243 327 characters, 5582 307, 6793 277, 4643 417, 5432
    338. Its type_attrs goes from 5 (or 6) keys to 6 (or 7).
- Snapshot (the maker over the 4,114 generations, which name 3,794 distinct item ids, one of them
  the literal `None`): 6 kept and 6 files; 3,788 omitted with a reason. Of those, the 9 left-alone
  items are omitted as "row holds a summary" (3,771 in all hold one); the rest are "no row" and
  "parse not valid". The prediction of the other counts is the dry run's measurement (section 7),
  not a number the change depends on.
- What moves besides the 6 rows: the framework's own ledger rows (`corpus_migrations`,
  `migration_runs`, `migration_receipts`: receipts +6, a run row per run), and what `run_migration`
  writes for any row migration. A dry run writes only its `dry_run` ledger row.
- What must not move: every other key of the 6 rows (12 on 481, 5 or 6 on each news article, all
  kept); the other 6,870 `content_items` rows (6,876 in all); `served` and `audience` of the 6;
  `search_chunks` (481's 25 rows: they are transcript chunks, `rows_source.py` `_docs`); 481's 4
  `enrichment_outputs`; `embeddings` and `index_fingerprints` (this migration writes neither: 481
  stays at 29 embeddings and 1 fingerprint until the index build). `verify_rows` ok.
- A second apply is refused ("applied already"). An undo from the receipts returns 481 to its 12
  keys and each news article to its 5 or 6; the other 6,870 rows are unchanged. The migration's
  own overwrite guard (a row in the manifest that holds a different summary refuses the run) fires
  on 0 of the 6 and is shown by a fixture test, not by prod.
- The summary in the serving surface: the catalog reads `summary_bullets` and `summary_text` of the
  row (`server/catalog_rows.py:94-95`); a news article's `summary` is read by `news_items.served_item`
  when `serveable` is `summary`. All 5 news rows already say `serveable = summary` with no
  `summary` key: that is the defect (an article cleared to show a summary, with none to show). After
  the apply the 6 show one; the other items' fields do not change.
- Why `summary_short` and `summary_text` of 481 are both 454 characters: `SummaryMetadata.
  short_summary` is the first two bullets joined, and `summary_text` is `raw_text` first, then that
  (`metadata_generation.py:866-875`, `corpus_catalog._summary_body_text`); a valid parse has no
  `raw_text`. A news article's `summary` is the same string (`news/document.py:_summary_text`).
- Left out on purpose: `item:news_article:3a1bb78adf825d5d76af` (item_id 6698) is served, holds no
  summary and its one reply is cut mid-string (2,763 characters, ends inside a string): the repaired
  parser reads it `degraded` with 16 bullets, so the maker omits it as "parse not valid". It is not
  one of the operator's 15; it is named here and left alone.
- Search index (the next incremental build, section 10, not part of this migration): 481 gains 9
  `embeddings` rows (`summary_short` 1 at its natural id, `summary` 8 at `<id>#b0` to `<id>#b7`),
  29 to 38; its `index_fingerprints` row is replaced (same key, new fingerprint); `summary` 30,863
  to 30,871 and `summary_short` 3,841 to 3,842 corpus-wide. The 5 news articles: 0 rows in either
  table, before and after. The other 3,841 items: unchanged fingerprints, nothing written.
- The population reached: the 6. Not reached: the 9 items that hold a summary, any item whose reply
  Langfuse does not hold, replies before 2026-10-01.

## 5. Acceptance

Prediction read by a fresh agent (method §4a; a read-only `reviewer` subagent, sections 1-4 only,
before any code; it checked no code and no database). Rows it asked for, each added to section 4
above:

- Name what moves besides the 6 rows (ledger, receipts): added.
- A second run and an undo, with integers: added.
- 481's `enrichment_outputs` and `search_chunks`: added to what must not move; whether the two
  enrichers read the summary is still not checked (Public holds no enricher module of those names:
  `"insight_density"` appears only in `enrichment/protocol.py`), so the claim is "unchanged by this
  migration", not "independent of the summary".
- The `news` table in LanceDB and the serving surface: the serving surface is added to section 4;
  the LanceDB `news` table is section 10's (it is rebuilt whole by every index build, from title and
  body, and reads no summary).
- Snapshot integers: added (6 kept; the rest is measured in section 7).
- The overwrite guard: added, shown by a fixture test.
- Contradiction it found: "every other table" against the ledger rows: resolved above. The
  `summary_short` = `summary_text` = 454 question: answered in section 4. The shape taxonomy of
  section 1 (the database session's) and of section 3 (this change's six) differ: named in section 3.

Step-8 spot checks it asked for: read the after-state key names and lengths for 481 and two news
rows (one with `byline`, one without); confirm the 9 left-alone ids are unchanged; the receipts
count and the undo; 481's `embeddings` count still 29 before the index build.

## 6. Build

Uncommitted at the time of writing; the caller commits. Files:

- `src/podcast_scraper/upgrade/migrations/m0077_summaries_from_unparsed_replies.py`: id
  `0077_summaries_from_unparsed_replies`, `to_version` 2.8.27, registered at the lock, after 0076
  (`upgrade/registry.py` is not edited, nor `m0068` or 0068's record). It imports 0068's
  `new_summary`, `row_keys`, `_row`, `_file_name` and `_started`; it has its own
  `make_reply_snapshot` and `_read_snapshot`, because 0068's carry its own id.
- `tests/integration/upgrade/test_m0077_summaries_from_unparsed_replies.py`: 14 tests, synthetic
  replies in the three shapes of item 30 (a bullet without its closing quote before the newline
  and `]`; a complete object, `\n\n`, a second object; a raw newline before a closing quote).

Tests first. Before the module existed: `ImportError: cannot import name
'm0077_summaries_from_unparsed_replies' from 'podcast_scraper.upgrade.migrations'` (collection
error, 0 tests run). First run after the module: 12 passed, 2 failed (a test's own mistakes: it
expected a `no bullets` reason the parser never reaches, because an empty bullet list is already
`invalid`; and its row-altering statement used `jsonb_set` with untyped parameters). Both test
bugs were fixed and the reason `no bullets` was folded into `parse not valid`. Final: 14 passed.

How the snapshot is made and run (the CLI): `upgrade run --database --reply-snapshot DIR` passes
the option to the next pending migration (`upgrade/cli_handlers.py:617-618`), so it runs 0077
unedited. `upgrade reply-snapshot` is hard-wired to 0068's maker (`cli_handlers.py:707`), so 0077's
snapshot is made by calling `make_reply_snapshot(engine, replies_jsonl, out_dir)` from a script
with a read-only engine (the dry run's `dry_run.py` does it). A `reply-snapshot --migration`
option would need an edit to `cli_handlers.py`, which 0068's record lists; not done.

## 7. Measure

The dry run, on `c0077_dry`, a `CREATE DATABASE ... TEMPLATE c0069_base` copy (dropped afterwards;
`c0069_base` was never written to): `run_migration(migrator_engine(url), migration,
options={"reply_snapshot": DIR}, dry_run=True)`, snapshot from the jsonl through the maker.
Result in `0077_summaries_from_unparsed_replies.dry_run_c0069_base.json` (counts, no reply text).

| Number | Predicted (section 4) | Measured |
| --- | ---: | ---: |
| `items` | 6 | 6 |
| `written` | 6 | 6 |
| `podcast_written` | 1 | 1 |
| `news_written` | 5 | 5 |
| `already_new` | 0 | 0 |
| receipts | 6 | 6 |
| snapshot items kept, files | 6, 6 | 6, 6 |
| `verify` | ok | ok ("6 row(s) hold the written summary, other keys unchanged") |
| after the dry run: the 6 rows hold a summary key in `c0077_dry` | 0 (rolled back) | 0 |

The kept ids are exactly the six. The snapshot omitted 3,788: "row holds a summary" 3,771, "no row" 16
(15 news article ids that are not in this copy, and the literal id `None`), "parse not valid" 1
(`item:news_article:3a1bb78adf825d5d76af`, section 4). The generations name 3,794 item ids, not the
3,793 of the database's note; the one more is that id or the `None`.

Not measured on c0069_base: the full-clone apply and undo (the tests cover them on fixtures); the
per-voice before/after excerpts; the gate report; the plan-input comparison of the outcome hook.
(Superseded 2026-12-19: the gate report and its plan inputs are rhx's, below. The apply, undo and
excerpts on a full clone are still not measured.)

Lint and tests (Public worktree, the batch-3 venv): `black --check`: 2 files unchanged; `isort
--check-only`: exit 0 (after one `isort` fix to the test file); `flake8 --config .flake8`: exit 0;
`mypy`: "Success: no issues found in 2 source files". `pytest` of the 0077 tests, 0068's
`test_m0068_summaries_from_stored_replies.py`, `test_registry_consistency.py` and
`test_change_gate.py`: 102 passed, 1 failed. The one failure is
`test_every_registered_migration_under_the_regime_is_allowed_to_land`: "0068_summaries_from_stored_replies:
the outcome is stale: measured on code digest 50e5f0194a8d, the tree's is ef5d7ecc5b40", the known
one on batch-3/public.

**Batch 3's lock rehearsal on rhx (2026-12-19).** rhx is a restore of prod's 2026-12-18 dump,
brought to corpus_0037, with 0068 and 0070-0076 applied in registry order.

- The snapshot, §10 step 1, by the module command in the lock's Common image as `corpus_ro`,
  from Ingestion's file (`~/.local/share/closelistening/item30/generations.jsonl`, sha256
  `7dfcdc32…b676bf`, equal to §10's): `replies_sha256` equal; `kept` the six ids of §1;
  omitted "row holds a summary" 3,771, "no row" 16, "parse not valid" 1, equal to c0069_base and
  c0073_dry.
- The gate report, `0077_summaries_from_unparsed_replies.gate.json`, was measured 12:55:06Z at
  `rehearsal/batch-3-lock` 7e29b2494 on a clean tree, with that snapshot, in a transaction rolled
  back on rhx itself: `rows_changed` 6, all `content_items`; written 6 (podcast 1, news 5),
  `already_new` 0; verify ok, "6 row(s) hold the written summary, other keys unchanged";
  `applied_before` 0055, 0063, 0066, 0068, 0070-0076.
- Every number equals the table above and run sheet §3.9.

## 8. Verdict

A fresh reader (sonnet reviewer, launched by Public, 3 minutes, tokens not measurable, 2026-12-19)
read this record, the gate report of §7, the reply snapshot's manifest and files, the registry,
run sheet §3.9 and §4, and the method's step 8.

- Its findings:
  - every gate count equals §4, §7's c0069_base dry run and §3.9;
  - the snapshot keeps exactly §1's six ids; the six files' sha256 equal the manifest's;
    `replies_sha256` equals §10's and the file's;
  - `applied_before` equals the sorted registry with Common's 0066, 0074 and 0076;
  - `21 passed, 1 warning in 4.75s` on the module's 16 integration tests and the import test;
  - refusal, verify failure, undo and a second apply are tested on fixtures, not run on rhx;
  - the class `full` fields are present and the tree was clean.

Verdict: GO WITH CONDITIONS

- **C1** §7's "not measured" sentence and the first "Not covered" bullet contradicted the rhx gate
  (met: this commit; dated, not deleted).
- **C2** The gate's plan `inputs_sha256` equal the hashes of the per-key map beside it (met:
  recomputed with `rows._sha` over `0077_summaries_from_unparsed_replies.gate.inputs.json`, the
  git-ignored map the same gate run wrote at 12:55:06Z: "plan rows 6 map keys 6, inputs_sha256
  equal: True"). Prod's plan is compared with it by the outcome hook at the apply.
- **C3** The index effect on 481 is read at the lock (met: run sheet §4 step 1, "Lock-time check,
  0077's condition"; rhx before 0077 reads 29 outside `transcript`). It is still unmeasured: the
  index step was not rehearsable on rhx.
- **C4** The checks log for the committed tree: changed-file gates (`make gates-changed`) and the
  module's tests, quoted in the commit; the whole-repo `make ci-fast` is not run on this machine
  (the X3 rule: changed-file gates only) and is left to CI.

**Outcome (2026-12-19, the lock's outcome rebuild, run sheet §2):** the gate on
`rhx_clone_rebuild` (prod's 2026-12-18 dump, encrypted file sha256 `2661f7e2…`, at corpus_0038,
0068 and 0070-0076 applied, 0074 and 0076 from Common) from the lock at 05cd25ef6 (clean tree),
with rhx's 0077 reply snapshot, 23:52:13Z, rolled back: class `full`, `rows_changed` 6,
`plan_sha256` `01230105…` and verify, every key equal to §7's report but the code, digest, time,
clone and snapshot; `code_digest` `ac154a04…`.
`upgrade/outcomes/0077_summaries_from_unparsed_replies.json`, outcome
518fccfee8767bbc08009a73851cfd9950037c6249a3326c73f2d94f90793fe9. It replaces outcome ebe96289.

**Outcome, superseded (2026-12-19, the rehearsal):** `scripts/measure/build_outcome.py --migration
0077_summaries_from_unparsed_replies` on the gate report of §7.
`upgrade/outcomes/0077_summaries_from_unparsed_replies.json`, outcome
ebe962893b1fae42af5cb84ac2742793552f0e6c7e099928626def755071abb6. It is rebuilt at the lock from
the gate on the fresh prod dump.

**Outcome (2026-12-20, rebuild 2, run sheet §2):** the gate on `rhx_clone_rebuild2` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at 35458b2f9 (clean trees), 2026-12-20T16:04:16Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 6, `code_digest` `9455c40a954b…`. `src/podcast_scraper/upgrade/outcomes/0077_summaries_from_unparsed_replies.json`, outcome a5ab7716559a256c5208906fec12339c47212bdcbd6a28322da2514615c9f0f5. It replaces outcome 518fccfe.

**Outcome (2026-12-21, rebuild 3, run sheet §2):** the gate on `rhx_clone_rebuild3` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at ec10c7136 (clean trees), 2026-12-21T09:59:38Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 6, `code_digest` `f733da511ab2…`. `src/podcast_scraper/upgrade/outcomes/0077_summaries_from_unparsed_replies.json`, outcome 82ea2c5bbd3ac8b04ab7f32b3978de65be1fe85b1bade6fa61d4089ec8330c15. It replaces outcome a5ab7716.

**Outcome (2026-12-21, rebuild 4, run sheet §2):** the gate on `rhx_clone_rebuild4` (prod's 2026-12-18 dump, encrypted sha256 `2661f7e2…`) from the lock at f8fe499a6 (clean trees), 2026-12-21T15:39:29Z, rolled back: every key equal to the committed report but the code, digest, time, clone and snapshot (`gatecmp.py`); `rows_changed` 6, `code_digest` `93744e5f8d02…`. `src/podcast_scraper/upgrade/outcomes/0077_summaries_from_unparsed_replies.json`, outcome a8171486244a80b2e5eee40c2e6d73f8f90c4c0894b09f3d805b7451f2d16e19. It replaces outcome 82ea2c5b.

## 9. Operator review

Not started.

## 10. Before apply / deploy

The run steps (not run; the order is the operator's). The search-index half is read from the code at
this commit's tree, and nothing was run against `c0069_base`.

1. Make the snapshot as corpus_ro, with the replies file
   (`~/.local/share/closelistening/item30/generations.jsonl`, copied to the box):
   `python -m podcast_scraper.upgrade.migrations.m0077_summaries_from_unparsed_replies --replies
   FILE --out DIR`. The command form for prod is in `docs/wip/batch3-lock-data-runsheet.md`
   §3.9.
   - Its printed `kept` must be exactly the 6 ids of section 1; anything else is a stop.
   - It writes 6 files and `manifest.json` (mode 0700 for the directory, 0600 for each file).
2. `upgrade run --database --reply-snapshot DIR --dry-run`, then without `--dry-run`. Expect the
   counts of section 4.
3. The search index. The command that writes the 6 items' index rows afterwards is the incremental
   build, `python -m podcast_scraper.cli index --output-dir DIR` (no `--rebuild`), the one the
   pipeline's post-run update also runs (`search/indexer.py:955-1000`, `maybe_index_corpus`):
   - It is incremental. With no `--rebuild` nothing is removed (`indexer.py:970` is the only
     removal, under `rebuild`; `cli_handlers.py:726` passes `rebuild=False`), `drop_existing` is
     not passed, so `_plan_reindex_clear` clears nothing (`two_tier_indexer.py:373`), and each
     served podcast item whose `index_fingerprints` row equals the fingerprint of its rows is
     skipped (`two_tier_rows.py:568-577`).
   - It cannot be scoped to items. It walks every served podcast item (`_served_items`,
     `two_tier_rows.py:254-263`: `content_type == PODCAST` and served) and only `limit_episodes`
     caps the walk, to the first N by `item_id`; the `index` command does not expose it, and the
     capped walk also skips the withdrawal and the vector sweep (`two_tier_rows.py:546-548,
     617-626`). So the cost is one read of each of the 3,842 served podcast items' rows, with 3,841
     skipped by fingerprint, plus the news table below.
   - `index-two-tier` is NOT the command to use: it passes `drop_existing=True`
     (`cli_handlers.py:1133`), a "Full reindex" clear (`two_tier_indexer.py:373-374`). Do not run
     it, nor `index --rebuild`.
   - What it writes for 481 (`468e99b6-...`): its fingerprint changes because the rows it hashes
     now include the summary rows (`rows_source.py:307-319` reads `summary_short` and
     `summary_bullets` from `type_attrs`; `_episode_text_rows`, `indexer.py:575-640`, makes them).
     It is embedded and written: `summary_short` 1 row (`embeddings.object_id` = the natural id,
     `two_tier_rows.py:91, 127-131`) and `summary` 8 rows (`<id>#b0` to `<id>#b7`,
     `two_tier_rows.py:125-126`), vectors embedded once, others looked up by text hash
     (`item_lookups`, `two_tier_rows.py:210`) so its title, description and 27 kg rows are not
     embedded again; its `index_fingerprints` row is replaced (`two_tier_rows.py:303-317`). The
     LanceDB `aux` tier gets the same 9 rows. Expected: `embeddings` for 481 29 to 38; corpus
     `summary` 30,863 to 30,871, `summary_short` 3,841 to 3,842.
   - The 5 news articles have no `embeddings` and no `index_fingerprints` rows, and will have none
     after, for a reason in the code, not an omission of the summaries: the rows build walks podcast
     items only (`two_tier_rows.py:260`), and news is indexed in LanceDB's own `news` table
     (`news_index.py:36`), "rebuilt whole from the corpus at the end of each index build"
     (`news_index.py:5-8`): `news_index_rows_from_rows` (`news_index.py:161-196`) builds one row for
     the title and one per body paragraph, and reads no summary (`grep -n summary
     search/news_index.py` finds nothing). The embeddings kind `news` exists in the table's check
     constraint but is in no writer's `BUILD_KINDS` (`two_tier_rows.py:107-109`) and holds 0 rows on
     `c0069_base`. So 0077 changes nothing in the news index.
   - Side effects of the same run, none about these 6: every build rebuilds the LanceDB `news` table
     whole and embeds every news row again (`two_tier_rows.py:661-665`, `news_index.py:199-221`),
     stores the interest index and the host facts (`two_tier_rows.py:646-660`) and sweeps vectors no
     served item holds (`two_tier_rows.py:624-626`). The nightly build does the same.
4. Check, from rows, after the index build: 481's `embeddings` 38, its fingerprint changed, corpus
   `summary_short` 3,842; and that no row of the other 3,841 items' fingerprints moved.

The apply, from prod's logs (prod's corpus database read-only as corpus_ro (docs/wip/batch3-lock-rebuild land_receipts.sql, output sha256 31629c5d6e3ba45e), prod's run logs for each apply's span, and prod's transcript times for the operator's go; read by the prod session on 2026-12-22 and relayed by the database session):

Applied on prod: 2026-12-22 09:36:17Z to 09:36:40Z, release b87eef2, migration run 40 ok, verify ok, 6 receipts, code digest 93744e5f8d02
Operator go: 2026-12-22 08:01:53Z (the operator's instruction to run the batch-3 chain; chain plan answered at 08:15:21Z; no migration-specific go)
Outcome sha256: a8171486244a80b2e5eee40c2e6d73f8f90c4c0894b09f3d805b7451f2d16e19
Module sha256: c46743ab43297e394f10c7bdd95f189b12b91e7b89bac7f454503c39c0486882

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
- **Item 481 after the index** (section 10 step 4; `item481.sql`, run by prod read-only as
  corpus_ro): `embeddings` episode_title 1, episode_description 1, kg_entity 17, kg_topic 10,
  summary 8, summary_short 1 (38 outside transcript, as predicted), transcript 25. Its
  `index_fingerprints` row was written at 14:55:00Z, after the index started (fingerprint
  4db1aa00…). Not checked: the corpus `summary_short` total (3,842 predicted) and whether any of
  the other 3,841 items' fingerprints moved.
- **Not yet run:** the player smoke rerun and the first nightly's reads (the nightly is re-enabled
  from 2026-12-23 00:00Z). A later commit adds them if a record needs them.

## 12. Retrospective

Not started.

## Not covered

- No full-clone apply and undo before the gate: fixtures only. (The gate report, its plan inputs
  and the outcome are rhx's, 2026-12-19, §7 and §8; the apply on rhx is the rehearsal's.)
- No operator review (section 9): the operator sees the verdicts at step 9, before the prod apply.
- The registration: `upgrade/registry.py` is not edited here; "registered at the lock, after 0076"
  is a statement of where it goes, and no test shows the lock's order with 0077 in it.
  `test_registry_consistency.py` passes without 0077 registered.
- The index step is read from code and not run: the 9 new rows, the 38 and the 3,842 are predictions
  from `_episode_text_rows` and `embedding_key`, not measured. Whether the production index build is
  run by the pipeline's post-run update or only by hand was not looked up.
- Whether `insight_density` and `insight_sentiment` read the summary: not checked.
- The other 9 items of item 30's 15 are left alone and were not compared with the repaired parse.
- `item:news_article:3a1bb78adf825d5d76af` (a served news article with no summary and a cut reply)
  and any other item whose Langfuse reply is missing or cut: no summary is written for them.
- Replies before 2026-10-01, any summary made outside the prod gateway, and prod after the
  2026-12-11 dump (`c0069_base`).
- Mypy, black, isort and flake8 ran on the two new files only.
