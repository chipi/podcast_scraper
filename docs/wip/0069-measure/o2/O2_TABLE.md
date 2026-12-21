# O2: RFC-139 grouping rule, before vs after (read-only, clone c0069_r1)

Before = Common a69acab7 (`common-old`), after = Common a0b43311 (`common-37`), both with the public
source `pub-b3`. Clock fixed `now=2026-12-11T00:00:00Z`. Rows mode, DB `c0069_r1` (copy of prod 2026-12-11 dump).
Nothing written to any DB, repo or production system; no index built.

## Commands (all in S/c0069/o2/)

`sl_run.py`, `th_run.py` and `tv_measure.py` are in Common `docs/wip/0069-measure/`
(they import Common's package; ADR-170).

```text
U=postgresql+psycopg://podcast:podcast@127.0.0.1:32769/c0069_r1
L=/work/closelistening/snapshots/rehearsal-final/search_index        # the only lance index found
for side in old 37; do PYTHONPATH=$S/common-$side/src:$S/pub-b3/src $S/pub-b3/.venv/bin/python sl_run.py $U sl_$side.json; done
for side in old 37; do PYTHONPATH=$S/common-$side/src:$S/pub-b3/src $S/pub-b3/.venv/bin/python th_run.py $U $L th_$side.json {old|new}; done
$S/pub-b3/.venv/bin/python compare.py   # tables; the article-only and candidate counts came from helper scripts not committed (session scratch c0069/o2)
```

- `sl_run.py` = tv_measure.py pattern: `TopicThemeClustersEnricher().enrich` over `aggregate_inputs(bundles_from_rows(..., Viewer.ADMIN))` (3842 episodes).
  Prior registry: the enricher itself reads it from the clone's published rows (`registry_state`, source=`artifact`) - identical input on both sides. `reconcile` is wrapped only to capture proposals/candidates.
- `th_run.py` = body of `build_topic_clusters_for_corpus` minus its write/`hold`/`record_theme_run`; skip-gate off (`prior_fingerprint=None`); `prior_payload` = the published theme build from rows (3123 clusters), same both sides.
  Before: news rows passed as `news_rows` (attach only). After: `formed_with(rows, *_weighed_rows(root, lance_dir))`.
- Items the reader sees (rows, public): podcast_episode 3842 (38143 topic mentions), news_article 2768 (24974).

## Storylines (topic_theme_clusters + storyline_registry)

| | before | after |
| --- | --- | --- |
| storylines published | 118 | 118 |
| quiet | 22 | 22 |
| proposals (this run's raw clusters) | 174 | 175 |
| registry candidates | 152 | 155 |
| members (sum) | 440 | 449 |
| news articles attached | 111 | 111 |
| storylines with an article-only topic (member with no episode) | 0 | 0 |
| runtime of enrich (s) | 16.1 | 25.4 |

Published: **unchanged 112, changed members 6 (all 6 only gained members, none lost), new 0, gone 0.** (match: identical member set; else same id.)
Proposals (pre-registry): unchanged 161, changed 10, new 4, gone 3; proposals holding an article-only topic: 0 -> 3.

All 6 changed storylines (before -> after):

- **changed** (delta 2) before: `model distillation` [14] agent orchestration; ai reasoning models; ai safety; ai safety concerns; ai scaling laws; ai security; compute strategy; cyber incident response; existential risk; local ai models; model distillation; model routing; open source ai; open weight models || after: `model distillation` [16] agent orchestration; agentic web; ai reasoning models; ai safety; ai safety concerns; ai scaling laws; ai security; compute strategy; cyber incident response; existential risk; humanoid robots; local ai models; model distillation; model routing (+2 more)
- **changed** (delta 2) before: `reward hacking` [23] ai alignment; ai and existential risk; ai arms race; ai for science; ai governance; ai incident attribution; ai research automation; ai takeover risk; alignment problem; chip export controls; coalition formation; coalition politics; compute scaling; economic sovereignty (+9 more) || after: `reward hacking` [25] ai alignment; ai and existential risk; ai arms race; ai for science; ai governance; ai incident attribution; ai research automation; ai takeover risk; alice huang affair; alignment problem; chip export controls; coalition formation; coalition politics; compute scaling (+11 more)
- **changed** (delta 2) before: `vaccine hesitancy` [2] pandemic preparedness; vaccine hesitancy || after: `vaccine hesitancy` [4] herd immunity threshold; measles elimination status; pandemic preparedness; vaccine hesitancy
- **changed** (delta 1) before: `central bank independence` [4] central bank independence; digital payment systems; financial stability; interbank market revival || after: `central bank independence` [5] central bank independence; digital payment systems; financial stability; interbank market revival; systemic risk
- **changed** (delta 1) before: `cross-border payments` [14] blockchain technology; cross-border payments; crypto regulation; currency devaluation impact; data sharing; digital identity; financial inclusion; fraud prevention; import dependency; informal economy; regulatory compliance; regulatory engagement; stablecoin adoption; tokenized assets || after: `cross-border payments` [15] blockchain technology; cross-border payments; crypto regulation; currency devaluation impact; data sharing; digital identity; financial inclusion; foreign exchange services; fraud prevention; import dependency; informal economy; regulatory compliance; regulatory engagement; stablecoin adoption (+1 more)
- **changed** (delta 1) before: `digital asset regulation` [6] central bank digital currency; crypto agility; digital asset regulation; post-quantum cryptography; quantum computing threat; tech industry response || after: `digital asset regulation` [7] ai cryptography breakthrough; central bank digital currency; crypto agility; digital asset regulation; post-quantum cryptography; quantum computing threat; tech industry response

Why no storyline gained an article-only topic: 3 proposals now hold article-only topics (thc:russian-drone-attacks, thc:sabotage-incident,
thc:north-korea-china-relations; 5 topics) and entered as candidates (152 -> 155), but a candidate needs `bar_days=28` days since `first_seen`
(`storyline_registry.py` ready test); a first-seen-today candidate cannot publish in a single-day run. The 6 storylines' 9 added members each carry episodes; I did not trace whether the weighting or only the changed lift edges caused them (22204 topics carry item weights). Not traced:
A real effect on storyline creation is not measurable from one run; it needs the daily runs (or the
`search.storyline_history` replay, which this change excludes from news: `replay` skips `_count_other_items`).

## Themes (intelligence/search/topic_clusters, lance index of the rehearsal-final snapshot)

Lance index: /work/closelistening/snapshots/rehearsal-final/search_index (built 2026-12-06, 3610 episodes, `news_aux` table present). No index exists in the clone itself;
this one is from the rehearsal corpus, 5 days older than the DB dump, so topic rows missing a DB label are dropped (labels: 32197).

| | before | after |
| --- | --- | --- |
| themes | 3420 | 4397 |
| topics clustered (rows) | 30466 | 38822 |
| singletons | 21851 | 27780 |
| members (sum) | 8615 | 11042 |
| themes with an article-only member (no episode) | 0 | 1203 |
| article-only topics as members | 0 | 2170 |
| themes entirely article-only | 0 | 631 |
| news topics attached as `news_members` (not forming) | 820 | n/a (0 news_rows) |
| runtime (s; collect+cluster, incl. DB reads) | 39.4 | 26.9 |

Runtime note: before ran first (cold lance/page cache); after second. Compare with caution.
Themes: **unchanged 3113, changed members 289 (122 only gained, 167 lost some), new 995, gone 18.** (match: identical member-id set; else same `tc:` id; else greatest overlap.)

15 largest changes (by symmetric difference of member topics):

- **new** (delta 12) before: `-` [0] - || after: `icj genocide ruling` [12] genocide ruling; genocide verdict; icj case; icj genocide ruling; icj genocide verdict; icj judgment; icj justice proceedings; icj ruling; myanmar genocide ruling; rohingya genocide case; rohingya genocide ruling; rohingya genocide verdict
- **changed** (delta 10) before: `ai mathematical proof` [8] ai math proof generation; ai mathematical proof; ai-driven proof generation; ai-generated mathematics; ai-generated proofs; mathematical creativity; mathematical proof; proof generation || after: `ai proof verification` [16] ai math proof generation; ai mathematical proof; ai proof capability; ai proof generation; ai proof verification; ai science progress; ai-assisted theorem proving; ai-driven proof generation; ai-generated mathematics; ai-generated proofs; computational verification; formal proof verification; mathematical progress; mathematical proof (+2 more)
- **changed** (delta 9) before: `ai chip dominance` [5] ai chip competition; ai chip dominance; ai chip market dominance; ai economic dominance; ai economy dependence || after: `ai chip dominance` [14] ai chip competition; ai chip dominance; ai chip investments; ai chip market dominance; ai economic dominance; ai economy dependence; ai hardware dominance; ai industry growth; ai innovation ecosystem; ai spending boom; ai technology race; global ai infrastructure; nvidia chip dominance; nvidia ecosystem
- **changed** (delta 9) before: `ai chip export controls` [10] ai chip export controls; ai chip exports; ai export controls; chips rule enforcement; cross-border tech policy; deemed export controls; export controls; geopolitical chip control; us technology export policy; us-china ai export controls || after: `ai chip export controls` [15] ai chip export controls; ai chip export policy; ai chip exports; ai export controls; ai export restrictions; chip export controls; chips rule enforcement; deemed export controls; dual-use controls; export controls; semiconductor export controls; us chip restrictions; us technology export policy; us-china ai export controls (+1 more)
- **new** (delta 9) before: `-` [0] - || after: `u s -china technological competition` [9] china tech competition; geopolitical tech race; global tech competition; u s -china ai rivalry; u s -china tech rivalry; u s -china technological competition; us-china geopolitical race; us-china tech rivalry; us-china tech tensions
- **changed** (delta 8) before: `tokenization of assets` [7] real-world asset tokenization; rwa tokenization; tokenization; tokenization of assets; tokenized assets; tokenized finance; tokenized financial instruments || after: `tokenization of assets` [13] real-world asset tokenization; tokenisation of finance; tokenised finance; tokenised financial markets; tokenised transactions; tokenization; tokenization in payments; tokenization of assets; tokenized assets; tokenized capital markets; tokenized finance; tokenized financial instruments; tokenized securities trading
- **changed** (delta 7) before: `ai safety governance` [24] ai ethics discourse; ai safety; ai safety alignment; ai safety and agency; ai safety and ethics; ai safety coalition; ai safety concerns; ai safety controls; ai safety coordination; ai safety culture; ai safety debate; ai safety discourse; ai safety evaluation; ai safety frameworks (+10 more) || after: `ai safety governance` [21] ai safety; ai safety and agency; ai safety coalition; ai safety concerns; ai safety controls; ai safety coordination; ai safety culture; ai safety debate; ai safety discourse; ai safety evaluation; ai safety frameworks; ai safety governance; ai safety language; ai safety movement (+7 more)
- **changed** (delta 7) before: `ai regulation` [13] ai and technology policy; ai governance divergence; ai model regulation; ai policy frameworks; ai policy regulation; ai regulation; ai regulation debate; ai regulation feasibility; ai regulation strategy; government regulation; policy and regulation; regulatory capacity; us ai policy || after: `ai regulation` [12] ai governance divergence; ai policy regulation; ai regulation; ai regulation challenges; ai regulation debate; ai regulation demands; ai regulation feasibility; ai regulation strategy; ai trade regulation; government regulation; regulatory capacity; us ai policy
- **new** (delta 7) before: `-` [0] - || after: `north korea-russia cooperation` [7] china-russia-north korea relations; north korea-russia cooperation; north korea-russia military alliance; pyongyangs geopolitical alliances; russia-north korea alliance; south korea-russia relations; strategic alliance
- **new** (delta 7) before: `-` [0] - || after: `russian military losses` [7] military death estimates; military death toll estimation; military loss data; russian military deaths; russian military losses; russian soldier fatalities; ukraine war casualties
- **changed** (delta 6) before: `u s bond yields` [9] bond yield dynamics; bond yield spikes; bond yields; government bond yield surge; interest rate dynamics; interest rate trends; treasury bond yields; u s 10-year yield surge; u s bond yields || after: `u s bond yields` [9] bond yield dynamics; bond yield spikes; bond yields; global bond yield increases; government bond issuance; government bond yield surge; sovereign bond yields; u s 10-year yield surge; u s bond yields
- **changed** (delta 6) before: `ai in drug discovery` [7] ai drug design; ai in drug discovery; ai-driven drug discovery; ai-powered biology; drug discovery acceleration; drug discovery pipeline; molecular design || after: `ai in drug discovery` [13] ai drug design; ai drug development; ai in clinical research; ai in drug discovery; ai-driven cures; ai-driven drug discovery; ai-driven research; ai-powered biology; drug discovery acceleration; drug discovery bottlenecks; drug discovery pipeline; molecular design; pharmaceutical innovation
- **changed** (delta 6) before: `us-china ai competition` [20] ai arms race; ai arms race dynamics; ai development race; ai race between nations; ai race dynamics; china ai race; china military ai race; china tech competition; geopolitical ai race; geopolitical tech race; global ai competition; global tech competition; u s -china ai competition; u s -china ai rivalry (+6 more) || after: `us-china ai competition` [14] ai arms race; ai arms race dynamics; ai development race; ai race between nations; ai race dynamics; china ai race; china military ai race; geopolitical ai race; global ai competition; u s -china ai competition; us-china ai competition; us-china ai race; us-china ai relations; us-china ai rivalry
- **changed** (delta 6) before: `ai creativity` [13] ai and artistic creation; ai and human creativity; ai creative tools; ai creativity; ai creativity threat; ai democratization of creativity; ai for professional designers; ai in creative work; ai-driven creativity; artist vs technology role; creative tooling; human creativity in ai era; human vs ai creativity || after: `ai creativity` [11] ai and human creativity; ai creativity; ai creativity threat; ai for professional designers; ai in creative work; ai-assisted creativity; ai-driven creativity; artificial intelligence and creativity; artist vs technology role; human creativity in ai era; human vs ai creativity
- **changed** (delta 6) before: `ai scientist autonomy` [2] ai scientist autonomy; scientific method in ai || after: `ai scientist autonomy` [6] ai research autonomy; ai scientific autonomy; ai scientist autonomy; ai scientists; ai-driven science; autonomous science

## Not covered

- Storyline creation/publication of article-led storylines: one run cannot pass `bar_days=28`; not simulated (no history replay, which also excludes news by design).
- Production-index themes: the lance index is the rehearsal-final snapshot (2026-12-06), not an index of the 12-11 dump; no index was built or rebuilt.
- Runtimes are single runs on a shared machine, not benchmarks (theme before-run was cold).
- Theme `id_history`/id retention, super-themes, news attach counts on themes, and the viewer-facing effect (labels, ordering) were not compared.
- Only `Viewer.PUBLIC` items (reader) and ADMIN bundles for episodes (as the executor does); non-default config (thresholds) not swept.
- Matching is by member-set / id / overlap, a heuristic: "changed" vs "new+gone" pairs of themes could be classified differently by another rule.
- Full per-cluster member lists are in cmp.json (top15) and the sl_*/th_*.json outputs; the md truncates to 14 labels.
