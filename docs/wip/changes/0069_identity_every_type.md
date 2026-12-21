---
id: 0069_identity_every_type
class: full
status: open
issue: none (the operator opens issues; public RFC-139, ADR-185 to ADR-188)
touches:
  - Common src/<package>/stages/kg/entity_clusters.py
  - Common src/<package>/stages/identity/ledger.py
  - Common src/<package>/stages/identity/guards.py
  - Common src/<package>/identity/db/ledger_inputs.py
  - Common src/<package>/identity/db/corpus_identity.py
  - Common src/<package>/identity/merge_rule.py
  - Common src/<package>/stages/upgrade/lists/s5d_reviewed_fuzzy_joins.json
  - Common src/<package>/stages/upgrade/lists/s5d_reviewed_fuzzy_joins.decided_at.json
  - Common src/<package>/stages/identity/person_match.py
  - Common src/<package>/stages/speaker_detectors/naming_vocabulary.py
---

# 0069: one identity build over every source type

Method: [CORPUS_CHANGE_METHOD.md](../../guides/CORPUS_CHANGE_METHOD.md) §4. Design:
[RFC-139](../../rfc/RFC-139-every-entity-every-source.md), ADR-185 to ADR-188.

## 1. Intake

- **The change.** The nightly identity build reads every registered source type, not podcast
  episodes only. Each type joins within its declared scope (a podcast's show, an article's
  publisher). Every item counts the same toward the canonical pick, and a show in review joins
  but counts zero.
- **How it ships** (the operator, 2026-12-11): all of RFC-139 in batch 3, live, with no switch
  and no later batch. The first nightly after the deploy applies it. It is not a registered
  migration. The data migrations run before that nightly (database orders them).
- **The code.** batch-3/common: cac331f0 (switches removed), 66e6db80 (an organisation pair can
  be reviewed apart, and 25 apart entries), a0b43311 (RFC-139 step 3 and its review fixes).
  W4 (identity across news, 2026-12-13): 3df41e5 (the resolver's files path reads every type,
  no byline author), 332ef7e (person titles, gendered title pairs, pair 65 apart, rule version
  /2), 891c3b7 (three joins restored as reviewed groups). e496631 is a test fix only.

### Decisions

- **The publisher stays news' join scope** (the operator, 2026-12-11). The choice was shown
  with both rehearsals in §2: no publisher scope gives 7 moves, the publisher scope gives 77 with
  about 20 wrong. The wrong ones become reviewed `apart` entries, and new ones that articles
  bring are reviewed as they appear.
- **database's three conditions** (2026-12-11):
  - the measurement is on a fresh prod dump at the lock, with the batch-3 code and every
    batch-3 data change applied first, in registry order;
  - the operator's go for 0069 is the deploy go, given with the outcome table and the
    reviewer's verdict;
  - the undo is redeploying the previous release, proven on the clone to give back the
    baseline canonical map, or else receipts of `entities.canonical_id`.
- **W4's rulings** (database, 2026-12-13), all in the build at the lock:
  - a title is stripped only for a person, only when two words or more remain, and never when
    what remains starts with "of"; the title-plus-family reference stays (#904);
  - a gendered title pair (prince/princess, king/queen, duke/duchess, lord/lady, sir/dame,
    count/countess and the like) is never a one-word spelling variant;
  - pair 65 (the boxer Muhammad Ali, "Ali" the episode editor) is kept apart;
  - the three joins the two-word limit splits (Allenby, Lula, Mkhwanazi) are restored as
    reviewed groups;
  - the ledger's rule version moves to `cluster-person-no-bridge-guarded-publisher-verified/2`.

## 2. Rehearsal (c0069_base, prod's 12-11 dump)

**Setup.**

- c0069_base is copied to `c0069_r1` in the local test database.
- Each run is the nightly's build (`corpus_identity.build_identity_on`) in one transaction,
  rolled back.
- Each run reads the person and organisation member-to-canonical map before and after the build
  inside that transaction (Common `docs/wip/0069-measure/rehearse.py`).
- The feeds spec is the 12-06 rehearsal copy, not prod's.

| Code | Moved | Orgs | People | Served canonicals lost | Refused | Seconds | Output |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Today's (Common a69acab7) | 0 (inputs unchanged) | 0 | 0 | 0 | no | 55 | `rehearsal_todays_code.json` |
| RFC-139, publisher scope | 77 | 18 | 59 | 76 | no | 152 | `rehearsal_publisher_scope.json` |
| RFC-139, no news scope (not chosen) | 7 | 0 | 7 | 6 | no | 107 | `rehearsal_no_news_scope.json` |
| RFC-139, publisher scope, 25 aparts (ships) | **58** | **15** | **43** | **58** | **no** | 142 | `rehearsal_with_aparts.json` |

Today's code changing nothing means the moves are RFC-139's alone, with no drift since the
last published build. The cause of the wrong joins is visible in the ledger
(Common `docs/wip/0069-measure/why.py`):

- a cluster's scope is the union of its members';
- inside one publisher the near-spelling and bare-surname rules meet thousands of names;
- examples: "Trump" and "Melania Trump" share `org:the-verge`, and "ABC News", "NBC News" and
  "BBC News" share `org:al-jazeera`.

**Organisations.** A reviewed `apart` cut only people: an organisation apart the ledger joined
refused the whole build (`apart_contradicts_ledger`). Common 66e6db80 extends it to
organisations, test first.

**Iteration.**

- **Round 1:** 20 entries. The build refused two:
  - Kobak still entered Kozak's cluster through another member;
  - a reviewed group joined the two Gerasimovs through the podcast's unresolved Gerasimov.
- **Round 2:** 3 more entries name those members, and the build is no longer refused.
- **Round 3:** two new wrong joins appear (`eric-trump`, `king`) once the first cuts removed
  their partners. 2 more entries.
- **Round 4:** 58 moves, no new wrong join, no refusal.

### The 25 apart entries, checked by the operator

The operator's check, 2026-12-11, pair by pair in the session: none is one person or
organisation, so all 25 stay apart. Row 20 (Robert Reiner) is "not sure", so it stays apart by
ADR-167's cautious split. Common da8ccfdf records it in each entry's basis.

Each row: two ids the build would have joined; the entry keeps them apart. A wrong row
is struck by deleting it from Common's reviewed list.

| # | Kept apart | From | Why I read them as two |
| --- | --- | --- | --- |
| 1 | `org:abc-news` | `org:bbc-news` | two broadcasters, one letter apart |
| 2 | `org:nbc-news` | `org:bbc-news` | two broadcasters, one letter apart |
| 3 | `org:abc-news` | `org:nbc-news` | two broadcasters, one letter apart |
| 4 | `org:marvell` | `org:marvel` | a chipmaker and a comics publisher |
| 5 | `person:alice-wang` | `person:alice-huang` | different surnames |
| 6 | `person:bino-paul` | `person:paul` | a bare given name joined to a full name |
| 7 | `person:bryan-smith` | `person:brad-smith` | different first names (Brad Smith is Microsoft's president) |
| 8 | `person:chen-jingguang` | `person:chen-jining` | different given names |
| 9 | `person:chris-head` | `person:chris-oshea` | different surnames |
| 10 | `person:dmitry-kobak` | `person:dimitri-kozak` | a data scientist and a Russian official |
| 11 | `person:judge` | `person:federal-judge` | a title, not a person |
| 12 | `person:king` | `person:stephen-king` | a bare surname many people share |
| 13 | `person:lee` | `person:john-lee` | a bare surname many people share |
| 14 | `person:robert-medhurst` | `person:robert-hurt` | different surnames |
| 15 | `person:trump` | `person:melania-trump` | in the news a bare Trump is mostly Donald Trump, not Melania |
| 16 | `person:valery-gerasimov` | `person:dmitriy-gerasimov` | Valery is the Russian general; Dmitriy is another person |
| 17 | `person:vladimir-potanin` | `person:vladimir-putin` | a businessman and the president |
| 18 | `person:zhang-youxia` | `person:zhang-yuxuan` | different given names |
| 19 | `person:ibrahim` | `person:anwar-ibrahim` | a bare name many people share; unsure, so split (ADR-167's cautious split) |
| 20 | `person:robert-reiner` | `person:robert-c-reiner` | unsure they are one person, so split (ADR-167's cautious split) |
| 21 | `person:dmitry-kobak` | `person:dmitri-kozak` | as row 10: the other spelling of Kozak |
| 22 | `person:valery-gerasimov` | `person:unresolved-gerasimov-buzzsprout-18725041` | a human read the episode's unresolved Gerasimov as Dmitriy (reviewed group) |
| 23 | `person:dmitry-kobak` | `person:dmitry-kozak` | as row 10: the third spelling of Kozak |
| 24 | `person:eric-trump` | `person:trump` | a son joined to a bare surname |
| 25 | `person:king` | `person:dawn-fazackerley-king` | a bare surname joined to another full name |

### The 58 moves the build makes with them

| Member | Canonical before | Canonical after |
| --- | --- | --- |
| `org:australian-defense-force` | `org:australian-defense-force` | `org:australia-defense-forces` |
| `org:azattyq-asia` | `org:azattyq-asia` | `org:azattyk-asia` |
| `org:bbc-actionline` | `org:bbc-actionline` | `org:bbc-action-line` |
| `org:dental-and-pharmaceutical-benefits-agency` | `org:dental-and-pharmaceutical-benefits-agency` | `org:the-dental-and-pharmaceutical-benefits-agency` |
| `org:israel-defence-forces` | `org:israel-defence-forces` | `org:israel-defense-forces` |
| `org:john-hopkins` | `org:john-hopkins` | `org:johns-hopkins` |
| `org:politiico` | `org:politiico` | `org:politico` |
| `org:severstroy` | `org:severstroy` | `org:severstroi` |
| `org:silentcrow` | `org:silentcrow` | `org:silent-crow` |
| `org:state-great-hural` | `org:state-great-hural` | `org:state-great-khural` |
| `org:sueddeutsche-zeitung` | `org:sueddeutsche-zeitung` | `org:suddeutsche-zeitung` |
| `org:the-associated-press` | `org:the-associated-press` | `org:associated-press` |
| `org:the-commonwealth-fund` | `org:the-commonwealth-fund` | `org:commonwealth-fund` |
| `org:the-financial-times` | `org:the-financial-times` | `org:financial-times` |
| `org:world-health-organisation` | `org:world-health-organisation` | `org:world-health-organization` |
| `person:andrei-chibis` | `person:andrei-chibis` | `person:andrey-chibis` |
| `person:avigdor-liberman` | `person:avigdor-liberman` | `person:avigdor-lieberman` |
| `person:balen-shah` | `person:balen-shah` | `person:balendra-shah` |
| `person:burnham` | `person:burnham` | `person:andy-burnham` |
| `person:dave-mccormick` | `person:dave-mccormick` | `person:david-mccormick` |
| `person:dmitri-kozak` | `person:dmitri-kozak` | `person:dimitri-kozak` |
| `person:dmitriev` | `person:dmitriev` | `person:kirill-dmitriev` |
| `person:elaine-w-chen` | `person:elaine-w-chen` | `person:elaine-chen` |
| `person:harvey-jones` | `person:harvey-jones` | `person:harvey-c-jones` |
| `person:ho-hsing-chun` | `person:ho-hsing-chun` | `person:ho-hsin-chun` |
| `person:jeremy-alaire` | `person:jeremy-alaire` | `person:jeremy-allaire` |
| `person:judge-margaret-garnett` | `person:judge-margaret-garnett` | `person:margaret-garnett` |
| `person:macron` | `person:macron` | `person:emmanuel-macron` |
| `person:maj-gen-turki-al-malki` | `person:maj-gen-turki-al-malki` | `person:maj-gen-turki-al-maliki` |
| `person:medvedev` | `person:medvedev` | `person:dmitry-medvedev` |
| `person:michael-waltz` | `person:michael-waltz` | `person:mike-waltz` |
| `person:mirziyoyev` | `person:mirziyoyev` | `person:shavkat-mirziyoyev` |
| `person:nabiullina` | `person:nabiullina` | `person:elvira-nabiullina` |
| `person:president-donald-trump` | `person:president-donald-trump` | `person:donald-trump` |
| `person:president-isaac-herzog` | `person:president-isaac-herzog` | `person:isaac-herzog` |
| `person:president-min-aung-hlaing` | `person:president-min-aung-hlaing` | `person:min-aung-hlaing` |
| `person:president-prabowo-subianto` | `person:president-prabowo-subianto` | `person:prabowo-subianto` |
| `person:president-ulle-madise` | `person:president-ulle-madise` | `person:ulle-madise` |
| `person:putin` | `person:putin` | `person:vladimir-putin` |
| `person:rep-jim-himes` | `person:rep-jim-himes` | `person:jim-himes` |
| `person:senator-jeff-merkley` | `person:senator-jeff-merkley` | `person:jeff-merkley` |
| `person:senator-john-kennedy` | `person:senator-john-kennedy` | `person:john-kennedy` |
| `person:sergei-lavrov` | `person:sergei-lavrov` | `person:sergey-lavrov` |
| `person:sergey-naryshkin` | `person:sergey-naryshkin` | `person:sergei-narishkin` |
| `person:sergey-sobyanin` | `person:sergey-sobyanin` | `person:sergei-sobyanin` |
| `person:sheikh-mujibur-rehman` | `person:sheikh-mujibur-rehman` | `person:sheikh-mujibur-rahman` |
| `person:sihasak-phuangketkaew` | `person:sihasak-phuangketkaew` | `person:sihasak-phuangketkeow` |
| `person:sihasak-phuanketkaew` | `person:sihasak-phuanketkaew` | `person:sihasak-phuangketkeow` |
| `person:stalin` | `person:stalin` | `person:joseph-stalin` |
| `person:unresolved-erdogan-turkeybooktalk-podbean-com-0c63...` | `person:unresolved-erdogan-turkeybooktalk-podbean-com-0c63...` | `person:recep-tayyip-erdogan` |
| `person:unresolved-erdogan-turkeybooktalk-podbean-com-7756...` | `person:unresolved-erdogan-turkeybooktalk-podbean-com-7756...` | `person:recep-tayyip-erdogan` |
| `person:unresolved-erdogan-turkeybooktalk-podbean-com-fdf6...` | `person:unresolved-erdogan-turkeybooktalk-podbean-com-fdf6...` | `person:recep-tayyip-erdogan` |
| `person:unresolved-gandhi-c5da99a8-538b-11f1-bc74-43ef9dc8...` | `person:unresolved-gandhi-c5da99a8-538b-11f1-bc74-43ef9dc8...` | `person:mahatma-gandhi` |
| `person:warsh` | `person:warsh` | `person:kevin-warsh` |
| `person:witkoff` | `person:witkoff` | `person:steve-witkoff` |
| `person:yahya-sarea` | `person:yahya-sarea` | `person:yahya-saree` |
| `person:yury-trutnev` | `person:yury-trutnev` | `person:yuri-trutnev` |
| `person:zelensky` | `person:zelensky` | `person:volodymyr-zelensky` |

The 58 moves are spelling variants, titles dropped ("President Donald Trump"), and a bare
surname joining its one full name in a publisher ("Putin" to Vladimir Putin, "Witkoff" to Steve
Witkoff). I judged each by its names only; no item was read.

## 2b. Undo proof (rehearsal)

The steps, on a throwaway copy of c0069_base (`c0069_undo`, Common `docs/wip/0069-measure/undo.py`), each
build committed:

1. Read the baseline person and organisation map: 34,152 members, 33,214 canonicals.
2. Build and publish with 0069's code (Common a0b43311): build 4, 58 canonicals moved, 33,156
   canonicals.
3. Build and publish with the previous release's code (Common a69acab7): build 5, 58 moved
   back, 33,214 canonicals.
4. Compare the step 3 map with the baseline (`undo_compare.py`): `differ: 0`.

**The undo is redeploying the previous release**, then the identity build and the projections
build at once (run-sheet §3.13). Receipts of `entities.canonical_id` are not needed on this
evidence. *Corrected 2026-12-13:* this said "its first nightly gives back the baseline
canonical map". The nightly's identity build runs at the end of `enrich`, which in the drill
ran nothing without an enricher its config enables (§3.13, "The first drill failed").

**Correction (2026-12-13): a69acab7 is not the previous release.** It is on batch-3/common only.
The previous release is Common main fc4ac74, the code in Common's deployed API image
(`batch3-lock-data-runsheet.md`), with its `PUBLIC_REF` Public 9c5d66e. a69acab7 changes no
canonical against build 3 (§2's "today's" row), so the steps above show the map coming back, but
they did not run the code a redeploy runs.

**Re-proven with the previous release and W4** (Common `docs/wip/0069-measure/w4/undo_w4.sh`,
`w4/undo_w4.log`), on a TEMPLATE copy of `c_mv_b`, each build committed:

1. Baseline: 34,153 members, 33,215 canonicals.
2. Build with the batch-3 code (Common 891c3b7, W4): build 4, 70 moved, 33,147 canonicals.
3. Build with the previous release (Common fc4ac74, Public 9c5d66e): build 5, 70 moved back, 33,215
   canonicals. Against the baseline: `differ: 0`.
4. The served joins (Common `w4/served_check.py`): the previous release, served from rows, with an
   `identity_ledger.json` stamped `…-publisher-verified/2` beside it. The file reads
   `version_mismatch` to that code, and the served map still equals the baseline (`differ: 0`,
   938 joined members, 41,767 entries).

**Why the ledger's new rule version does not break the undo.** Served from rows, nothing serving
reads `identity_ledger.json`, in the previous release or in batch 3:

- the id map is `entities.canonical_id` (`ledger.served_id_map` -> `intents.entity_id_map`);
- the display, the group borrows and the refresh branch to rows (`ledger_display.build_from_ledger`,
  `web_borrows._group_borrows`, `refresh_guard` -> `refresh_identity_rows`, which reads and writes
  no ledger file);
- the identity build makes its ledger in memory from the rows (`build_ledger_from_rows`), stamped
  with the running code's rule version. The previous release's first build after the redeploy
  rebuilds with its own rule, because the inputs' `ledger_sha256` changes with the rule.

So the undo needs no /1 ledger artifact and no receipts: the redeploy, then one identity build,
run at once with Common `scripts/ops/rollback/identity_rebuild.py` (257060d; the previous
release has no identity-only command), then `db build-projections`: run-sheet §3.13, drilled
in the previous release's image (differ 0, projections recording the new build). Between the
redeploy and that build, the previous release serves W4's map from the rows.
Still reading the file: the quality report
(`name_report`), old file migrations, and `edges_cli`'s refresh after a pass that rewrote GI or KG
files, which writes the file without a rows check; none of them serves.

The previous release logs that the schema (corpus_0036) is ahead of its head (corpus_0033) and
starts anyway; batch 3's schema migrations are not undone by the redeploy.

**Not covered:**

- only the member-to-canonical map was compared; the derived surfaces were not;
- the copy is the 12-11 dump, not the fresh one at the lock.

## 2c. The O2 table: themes and storylines at 0.5

Measured read-only on `c0069_r1`, clock fixed at 2026-12-11. Before is Common a69acab7, after is
a0b43311. The details, commands and per-cluster lists are in `../0069-measure/o2/O2_TABLE.md`
(from `compare.py` and Common `docs/wip/0069-measure/o2/{sl_run,th_run}.py`). The reader sees 3,842 episodes and 2,768
articles.

`th_run.py`'s "before" arm passes `news_rows=` to `build_topic_clusters_payload`: it runs only
against Common a69acab7, which it measured. From Common e9ec059a on (the news join after forming
removed, RFC-139 4a, 2026-12-12) the parameter is gone and that arm raises `TypeError`; the script
is left as it was (database, 2026-12-12).

**Storylines** barely move:

- 112 of 118 published storylines are unchanged;
- 6 gain 9 members in all and lose none;
- none appear and none go;
- 3 proposals now hold article-only topics, but a candidate needs `bar_days=28`, so one run
  cannot show whether article-led storylines publish.

| | Before | After |
| --- | --- | --- |
| Storylines published | 118 | 118 |
| Members (sum) | 440 | 449 |
| Articles attached | 111 | 111 |
| Registry candidates | 152 | 155 |

**Themes** move a lot; the operator accepted this for the rollout, to be analysed on prod as it
runs (2026-12-11). In themes the weight works as include or exclude (`formed_with`), so an
article's topic forms themes like an episode's.

| | Before | After |
| --- | --- | --- |
| Themes | 3,420 | 4,397 |
| Unchanged / changed / new / gone | | 3,113 / 289 / 995 / 18 |
| Themes with an article-only member | 0 | 1,203 |
| Themes made only of article topics | 0 | 631 |

The lance index is the rehearsal snapshot's (2026-12-06), not the 12-11 dump's. The theme numbers
are of that index.

## 2d. W4 on the rehearsal (2026-12-13)

The identity build alone (`build_identity_on`), each run on a TEMPLATE copy of `c_mv_b` and then
dropped; the eval set, the scripts and every file are in Common
`docs/wip/w4-identity-across-news`.

**`c_mv_b` against `c0069_base`, on the build's inputs** (Common `docs/wip/0069-measure/w4/inputs_diff.py`, the
build's own `_read_rows` and input digests under the same code, read-only; `w4/inputs_diff.out`,
`w4/inputs_rows_diff.txt`). They are not the same state:

- `c_mv_b` is `c0069_base` with the batch-3 chain applied on 12-12 (0068, 0070 to 0077;
  `corpus.migration_runs`).
- The identity inputs differ in 14 `item_entities` rows (4 only in `c0069_base`, 10 only in
  `c_mv_b`; all `contributes_to`, a host or guest), 5 `item_nodes` rows and 1 entity
  (`person:chris-odinet`). Every one is a receipt of 0072_published_names_completed (12
  `item_entities`, 4 `item_nodes`) or 0073_voice_records_agree (2, 1 and the entity). The
  bridges, the served canonicals and `entity_identifiers` (empty in both) are equal.
- The batch-3 base code (Common 3df41e5) makes the same 58 moves on `c_mv_b` as round 4 on
  `c0069_base`: all 58 (entity, from, to) equal. 0072 and 0073 move no canonical.

**Moves against build 3:** base 58; with W4 and the three restored groups, **70**. The 57 shared
moves are round 4's (read in §2). The 13 new, each read by ingestion and by a fresh sonnet reader
that saw only labels and stored descriptions, blind and shuffled
(`reader2/labels.jsonl`; it agreed on all 13):

| path | move | deciding items | eval set | ingestion | second reader |
| --- | --- | --- | --- | --- | --- |
| title strip | Governor Kathy Hochul -> Kathy Hochul | Odd Lots 430; 4892 | 82 same | same | same |
| title strip | Maj Gen Turki al-Maliki -> Turki al-Maliki | BBC 6445; BBC 4239, Al Jazeera 6119 | 90 same | same | same |
| title strip | Mayor Zohran Mamdani -> Zohran Mamdani | Past Present Future 1997; Odd Lots 422 | 81 same | same | same |
| title strip | Prime Minister Anthony Albanese -> Anthony Albanese | BBC 4373 | 109 same | same | same |
| title strip | Prime Minister Anwar Ibrahim -> Anwar Ibrahim | The Diplomat 4658, 6514 | 99 same | same | same |
| title strip | Prime Minister Narendra Modi -> Narendra Modi | China-Global South 257 | 77 same | same | same |
| title strip | Sen. Jack Reed -> Jack Reed | Ars Technica 4934; Ars Technica 4968, The Verge 5061, 5062 | 127 same | same | same |
| title strip | Prime Minister Andy Burnham -> Andy Burnham | BBC 5464, 6423; Past Present Future 1979, 1981, 1995 | 101 unsure | same | same |
| title strip | Maj Gen Turki al-Malki -> Turki al-Maliki (canonical only; joined in the base) | BBC 4220 | none | same | same |
| title + family | Chancellor Merz -> Friedrich Merz | Rest Is Politics 3060; 3094, 3092; Sinica 1436 | none | same | same |
| title + family | Mayor Mamdani -> Zohran Mamdani | The Daily 2269; Odd Lots 422, Sinica 1426 | 231 unsure | same | same |
| title + family | Secretary Gaertner -> Francisco Gaertner | Explaining Brazil 367 (both) | none | same | same |
| apart | "Ali" split from Muhammad Ali | Philosophy For Our Times 69, 92 | 65 different | different | different |

Restored as reviewed groups (proposals in the outcome table; with them the build keeps build 3's
join):

| group | deciding items | ingestion | second reader |
| --- | --- | --- | --- |
| General Allenby + "Allenby" (new group) | Empire 1345 (episode 412), 1399 (episode 413) | same | same |
| President Lula + "Lula" (added to the existing Lula group) | Explaining Brazil 366, 387, 390 | same | same |
| General Mkhwanazi + "Mkhwanazi" (new group) | BizNews Radio 3346, 6332, 3470 | same | same, **on outside knowledge**: the bare side's description (3470, "a public figure whose press conference …") does not name him |

The gendered-pair refusal moves nothing here: "Prince of Wales" and "Princess of Wales" are
separate canonicals in build 3 and in every run.

## 3. The enrichers (RFC-139 step 3), on the same clone

- **person_web.** It now looks up the reader's people that `wants_web_lookup` keeps, plus every
  non-placeholder GI person.
  - Before: 6,304 GI people of served episodes.
  - After: 15,177 by the reader rule, and the old set is inside it by construction
    (`web_people.json`).
  - Rows already derived are carried forward.
  - The new lookups spread over nights: `max_persons` is 200 per run (`person_web.py:90`, no
    profile overrides it), behind a shared 1 req/s limiter (`_WEB_MIN_INTERVAL_S`). At prod's
    measured 5.5 people a minute (2026-09-15, the comment at `person_web.py:1815`), a full run
    is about 36 minutes against `expected_duration_s=3600`.
  - About 8,900 new people at 200 a night is about 45 nightlies. Not measured on prod.
- **temporal_velocity.** It counts each item once, where it counted once per Topic node before.
  The top 20 trending topics on the clone are identical before (Common a69acab7) and after
  (a0b43311): same order, scores and totals. Clock fixed at 2026-12-11, 3,842 public bundles,
  4,310 topics on both sides. Only the top 40 were compared.

| Topic | Rank before | Rank after | Score before | Score after | Total before | Total after |
| --- | --- | --- | --- | --- | --- | --- |
| recursive self-improvement | 1 | 1 | 89.788 | 89.788 | 55 | 55 |
| human-ai collaboration | 2 | 2 | 57.9406 | 57.9406 | 35 | 35 |
| ai governance | 3 | 3 | 52.5183 | 52.5183 | 34 | 34 |
| enterprise ai adoption | 4 | 4 | 51.9651 | 51.9651 | 32 | 32 |
| supply chain resilience | 5 | 5 | 45.4436 | 45.4436 | 31 | 31 |
| cross-border payments | 6 | 6 | 44.3078 | 44.3078 | 23 | 23 |
| financial inclusion | 7 | 7 | 42.6824 | 42.6824 | 23 | 23 |
| national security concerns | 8 | 8 | 40.1765 | 40.1765 | 24 | 24 |
| ai incident attribution | 9 | 9 | 37.5274 | 37.5274 | 24 | 24 |
| unreleased models | 10 | 10 | 37.1014 | 37.1014 | 22 | 22 |
| post-quantum cryptography | 11 | 11 | 37.0181 | 37.0181 | 25 | 25 |
| ai security | 12 | 12 | 34.9068 | 34.9068 | 22 | 22 |
| ai safety concerns | 13 | 13 | 34.7736 | 34.7736 | 23 | 23 |
| reward hacking | 14 | 14 | 34.425 | 34.425 | 32 | 32 |
| political accountability | 15 | 15 | 33.119 | 33.119 | 20 | 20 |
| quantum computing threat | 16 | 16 | 32.9143 | 32.9143 | 20 | 20 |
| national security risk | 17 | 17 | 32.7048 | 32.7048 | 21 | 21 |
| us ai policy | 18 | 18 | 29.0687 | 29.0687 | 19 | 19 |
| market volatility | 19 | 19 | 28.3717 | 28.3717 | 18 | 18 |
| open source models | 20 | 20 | 28.1882 | 28.1882 | 22 | 22 |

## 4. Still to do before the operator's go

1. **The O2 table: done on the rehearsal (§2c).** At the lock it is repeated with a current index.
2. **The undo proof: done on the rehearsal (§2b).** At the lock it is repeated on the fresh dump.
3. **The derived surfaces, in order after the identity publish:**
   - the projections build, recording the published identity build (Common 314b7897 guarantees
     the order, and its test is
     `test_an_identity_publish_is_followed_by_a_projections_build_of_it`);
   - the search-index rows of moved members (targeted rows, never a rebuild);
   - `person_web` and `org_web`;
   - themes and storylines.
4. **The measurement at the lock:** a fresh prod dump (a prod action on the operator's go), the
   batch-3 code at the lock, with 0068, 0070, 0071, 0072 to 0076 and 0077 applied first in
   registry order (0077 added 2026-12-12, database). Prod's feeds spec. The code includes W4
   (§2d): the outcome table counts the moves against build 3 with it, lists W4's moves by path
   (title strip, title + family, apart) and the three restored groups as proposals, and the
   undo proof (§2b) is repeated with the previous release, fc4ac74.
5. **An independent reviewer's verdict** on this record and the 25 entries.
6. **The operator's check of the 25 entries: done (§2).** Then the deploy go.

## 5. At the lock on rhx `closelistening` (2026-12-20): MISSED, 66 of 68

0069 has no flag: its moves happen in the first identity build on batch 3's code. On rhx that was
the chain's identity step (run sheet §3.12c), not §4 step 2's enrich, so 0069 and the reviewed-list
join published together as build 12. Build 12 moved 116 canonicals against prod's build 8 (the
12-18 dump), the same 116 entities to the same targets as rhx_clone_twin's dry build.

- **Against the 68** (W4 Revision 2, measured on c_mv_w4i at Common a411403: `dryrun/moves_c_mv_w4i.json`, `canonical_moved` 68), by entity:
  66 are among build 12's moves, every one to the same target; 50 of build 12's moves are outside
  the 68 (the join's, by elimination); 2 of the 68 are not made.
  - `person:elaine-w-chen` → `person:elaine-chen`: on rhx the two are one cluster with the
    canonical the other way round (`elaine-chen` → `elaine-w-chen`), already so in build 8. Build
    12's decisions join them (ledger rule, reviewed list). Unchanged from prod; nothing to do.
  - `person:senator-john-kennedy` → `person:john-kennedy`: not joined. Build 12 holds the
    reviewed apart `reject | human | person:john-kennedy | person:senator-john-kennedy |
    s5d-reviewed`, added to `s5d_reviewed_fuzzy_joins.json` in Common c7a924be (2026-12-19) as
    two people, the president and a Louisiana senator. a411403 predates it.
- **Why 68 cannot be expected exactly at the lock:** c_mv_w4i's base was build 3; rhx's is prod's
  build 8. That is a statement of the base, not the cause of the two above.
- **The spot checks (run sheet §3.13), read on build 12:** `sen-jack-reed` its own canonical;
  `maj-gen-turki-al-malki` → `maj-gen-turki-al-maliki` and `turki-al-maliki` its own;
  `prime-minister-narendra-modi` → `narendra-modi`; `chancellor-merz` → `friedrich-merz`;
  `trump` / `melania-trump` and `king` / `stephen-king` apart; `config_hosts_feeds` 1. No `sen-`,
  `maj-` or `col-` canonical beyond the 11 (Common `w4_spot.py`'s list): 10 on rhx, all in it;
  the eleventh, `maj-gen-turki-al-malki`, now joins `maj-gen-turki-al-maliki`. All held.
- **§4 step 2's identity build** (after its enrich): inputs unchanged, build 12 stays, 0 moves.

## Not covered

- **The moves are judged by name only** for §2's 77 (and so the 57 the W4 build shares). No
  item was read for them; the operator checked the 25 entries by name, too. RFC-139 §8 check
  5's labelled sample with a stated precision is not done. W4's 13 new moves and 3 restores
  (§2d) were read on their stored descriptions by two model readers; no human read them.
- **Not prod's state.** This is the 12-11 dump with the 12-06 feeds spec. None of batch 3's
  data changes are applied, and two of them (0072 to 0076) rename and retype voices that
  identity reads.
- **New wrong joins** inside a publisher will appear as articles arrive. Nothing detects them
  except review.
- **person_web's prod rate** is the 2026-09-15 number. The backlog's nights are an estimate.
- **Themes' index** is the 12-06 rehearsal snapshot's; a current one at the lock.
- **Not run:** the full build through `run_identity_build` with leases. The rehearsal calls
  `build_identity_on` on an open transaction, as the gate does.
