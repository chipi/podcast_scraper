# RFC-139: Every entity, every source — one entity model and cross-corpus identity

- **Status**: Accepted (every decision taken, §9); built in this repository: the content-type
  hooks (`content_types.py`) and the per-type `counts` on cards; not built: counts per source type
  in `entity_item_counts`, the source-agnostic entity readers, and the cross-corpus identity build.
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator (decided every question in §9 on 2026-12-11); ingestion (Common: identity,
  enrichment, themes and storylines); public (schema, entity index, cards); Player (pages, follows,
  settings); database (migrations, prod data steps)
- **Related ADRs**:
  - [ADR-185](../adr/ADR-185-an-entity-is-source-agnostic.md): an entity is source-agnostic; source
    types contribute appearances to it
  - [ADR-186](../adr/ADR-186-cross-corpus-identity-is-one-build.md): cross-corpus identity is one
    build over every source type; each type declares its join scope
  - [ADR-187](../adr/ADR-187-joins-across-scopes-are-reviewed.md): joins across scopes are reviewed;
    an automatic rule comes only behind a labelled eval set
  - [ADR-188](../adr/ADR-188-settings-filter-what-is-shown.md): a listener's source settings filter
    what is shown, never what exists
  - [ADR-178](../adr/ADR-178-ontology-v3-in-two-halves.md) (ontology v3, the schema this model sits
    on), [ADR-180](../adr/ADR-180-bylines-join-within-their-publisher.md) (bylines and publishers),
    [ADR-177](../adr/ADR-177-content-types-and-transports-are-seams.md) (decision 8, shared reads
    default to podcast items: §7 row 1a)
  - [UXS-019](../uxs/UXS-019-news-in-the-public-viewer.md) (the entity rail's type chip: §7 row 10a)
  - Common CRFC-006 and CPRD-001 (News 2.0: storyline formation and the `#newsonly` summary, §7
    rows 4b-4c)
  - Common ADR-166 (the identity ledger) and ADR-167 (guards inside the join), Common CADR-003 (one
    topic id per label)
- **Related RFCs**:
  - [RFC-134](RFC-134-news-as-the-second-content-type.md) (news as the second content type): this
    RFC replaces its per-source decisions on entities (§7)
  - Common RFC-131 (person identity, one home), Common RFC-128 (durable storylines), Common CRFC-005
    (the corpus database: identity tables, `entity_item_counts`)
  - Player RFC-138 (shows in review): what a listener may see is decided by audience, beside this
    RFC's source settings
- **Related Documents**:
  - [Ontology v3](../architecture/corpus/ontology-v3.md)
  - [Corpus change method](../guides/CORPUS_CHANGE_METHOD.md) (every identity change that moves
    served canonical ids)

## Abstract

- **What:** people, organisations, topics, objects, themes and storylines are one kind of thing
  whatever source names them. A source type (podcasts and news today, more later) contributes
  appearances to an entity; it never creates a kind of entity of its own. Cross-corpus identity
  means one identity build over the items of every source type, with one set of rules.
- **Why:** the system grew podcast-first, and news was added as a second type with rules of its
  own at every layer: the identity build reads podcast items only, the enrichers read podcasts with
  a news read beside them, themes and storylines form from podcast topics and news attaches after.
  So an entity behaves differently depending on which source named it, and every new source type
  would add another set of special cases.
- **How:** one model (an entity, its appearances, counts per source type), one identity build over
  every type with a join scope each type declares, joins across scopes reviewed before any
  automatic rule, and the listener's source settings applied at read time only. The earlier
  per-source decisions this changes are listed in §7, each marked kept, superseded, generalised or
  changed; none is open (§9).

## Problem statement

Ontology v3 (ADR-178) already models the corpus generically: a `Source` publishes `ContentItem`s,
and an item names `Person`, `Organization`, `Topic` and `Object` nodes. What is built on top of it
is not generic. Read from source on batch-3 (public, Common), 2026-12-11:

- **Identity reads podcasts only.** Common `identity/db/ledger_inputs.py:147`
  (`ledger_items(content_types=PODCAST_ONLY)`), with the same default in the candidate and evidence
  collectors (`stages/kg/entity_clusters.py:103`, `stages/identity/guards.py:263`). The canonical
  pick counts podcast bridges only (`identity/merge_rule.py:160-162`).
- **Shared reads default to podcast items** (public ADR-177 decision 8): the catalog builders and
  search take a type filter that defaults to `podcast_episode`. Right for item surfaces; it is the
  default every entity reader above inherited.
- **The join rule needs a shared show.** The ledger joins a name only to a cluster it shares a show
  with (`stages/kg/entity_clusters.py:345-363`); an article has no show, so it can join nothing.
- **Enrichment reads podcasts, with news beside them.** The enrichers take the podcast bundles and,
  since batch 3's W3 (Common 3adf168c), a separate news read per enricher, with the episode's
  spelling winning where both name an entity. That is the per-source shape this RFC removes.
- **Themes and storylines form from podcast topics only;** articles attach afterwards (Common
  RFC-128, "News in themes and storylines"; RFC-134 §11).

Measured on prod's corpus of 2026-12-11 (a restore of `corpus-20261211.dump`, sha256
603528847e…, read-only; Common's identity code at batch-3/common 633cd10f), building the person
and organisation ledger with the build's own code over podcast items, then over every item with
the rule unchanged:

| | Podcast items only | Every item, rule unchanged |
| --- | ---: | ---: |
| items read | 3,844 | 6,869 |
| person and organisation candidates | 22,166 | 34,049 |
| candidates seen only in articles that join any cluster | — | 0 of 11,883 (none has a scope) |
| podcast ids assigned to a different canonical | — | 8 (articles change frequency, so the seeding order) |

Both builds kept the published build's canonical ids (`keep_canonical`), so no served canonical
moved; the 8 are member ids that joined a different cluster, or joined one for the first time. Two
of them land on a different person (an unresolved "Gerasimov" voice moves from Dmitriy to Valery
Gerasimov; `person:alice-wang` from Alice Wong to Alice Huang). The feeds spec read was the
rehearsal copy, not prod's.

These numbers describe appearances, not kinds: "named in articles and in no episode" is a count of
zero in one column of an entity's counts, never a category of entity. On the same snapshot, by
canonical entity, with byline authors left out:

| | Articles, no episode | Both | Episodes, no article |
| --- | ---: | ---: | ---: |
| People | 5,031 | 476 | 11,197 |
| Organisations | 5,532 | 1,313 | 8,233 |
| Topics | 20,454 | 1,751 | 30,446 |

**Use cases:**

1. **One person across media.** A minister quoted in three articles and interviewed on two
   podcasts, spelt three ways, has one page, one bio, one follow, and counts "2 episodes · 3
   articles".
2. **One storyline across media.** A thread such as the Strait of Hormuz forms from the topics of
   every source, not from podcast topics with articles attached afterwards.
3. **A third source type** (filings, reports) arrives and every entity surface, the identity build,
   enrichment and grouping take it with no change to their code.

## Goals (what success looks like)

The operator accepted these on 2026-12-11. Each says how it is checked (§8).

1. **One entity, whatever its sources.** Every person, organisation, topic, object, theme and
   storyline has one id, one page and one record, whatever sources name it. Its appearances are
   listed per source type, with counts.
2. **Cross-corpus identity is one build.** It reads the items of every source type with the same
   rules and guards. No source-specific code path decides a join.
3. **One reader for enrichment and grouping.** Bios, logos, similarity, trends, themes and
   storylines read an entity's appearances from all sources through one reader.
4. **A new source type changes no entity code.** A test-only third type goes through identity,
   enrichment, grouping and the entity pages with no change to their code.
5. **No wrong merges.** Wrong merges stay at zero, and every merge across scopes is measured against
   a labelled set before an automatic rule exists.

## Non-goals

- **Rendering an article:** unchanged (RFC-134 §10, ADR-179).
- **Grounded insights for articles:** News 2.0 (Common CRFC-006). Until then an article contributes
  KG appearances only, so any reader of insights sees none from articles (§6).
- **An automatic rule for joins across scopes:** after the labelled set (ADR-187).
- **Pages and bios for byline authors:** left out for now, by role (§5).
- **Item surfaces** (a show's episode list, the catalog, a player): they list items of one type and
  stay as they are (§7, row 1).

## Constraints and assumptions

- **A wrong merge is worse than a split** (Common ADR-167). Every change to the join rule is
  measured before it ships.
- **Served canonical ids move only under the corpus change method:** dry run, outcome table,
  receipts, undo, an independent review and the operator's go.
- **Fixes on prod come from stored evidence only:** no relabel, no model call, no rebuild of the
  search index (the operator's rule of 2026-10-01).
- **Ontology v3 is the schema;** this RFC adds no node or edge type.

## Design

### 1. The model

- **A source type** is a content type with a module (`podcast_episode`, `news_article`, a later
  `filing`). It declares, in one place: its items, its join scope (§2), and the roles its items
  carry.
- **An item** belongs to one source and one source type.
- **An appearance** is an entity named by an item, with a role (`mentioned`, `host`, `guest`,
  `author`, `participant`, an open vocabulary per ontology v3).
- **An entity** is a person, organisation, topic or object (KG nodes), or a theme or storyline (a
  grouping of topics). It has one canonical id, one label and its appearances. It has no source type.
- **Counts are per source type,** never one mixed count. A page says "12 episodes · 30 articles".
  Common CRFC-005 §4 designed the counts this way; the table as built does not hold this shape: `entity_item_counts` (public `db/schema.py:1928-1945`)
  is keyed `(build_id, entity_id)` with one `items` count across types, written by the projection
  build (`db/projections.py`, `_write_counts`). Counts per type need a corpus migration (the source
  type in the key, or a new table), the projection build writing them, and every reader of
  `entity_item_counts` moved (Rollout). An entity's card carries them as one map keyed by source
  type (`counts: {content_type: items}`), not as a named field per type; `episode_count` stays as a
  deprecated alias until Player moves.
- **No source-specific category of entity** exists in code, docs or reports. "Named only in
  articles" is a query over counts, used to measure a backlog, never a branch.

ADR-185 pins this.

### 2. Cross-corpus identity

- **One build over every served item of every source type,** shows in review included: their
  items join, so the operator sees a review guest as the same person as in public shows, but do
  not count toward frequency and the canonical pick, so they never move a public label (§6).
  Through one input reader: Common's
  `ledger_items`, `candidates_from_items` and `evidence_from_items` take the set of registered
  source types, not `PODCAST_ONLY`. Bridges already include every type (`identity/db/
  corpus_identity.py:222-240`).
- **Each source type declares its join scope,** the unit within which the existing same-scope rule
  joins spelling variants. For podcasts the scope is the show. For news it is the publisher, from
  the item's KG `PUBLISHED_BY` edge (the operator, 2026-12-11: "Publisher to news is what show is to
  podcast"). An item with no publisher has no scope and joins nothing by the same-scope rule: never
  a guess (ADR-180 rule 6). A later type declares its own scope in its module.
- **The same candidate rules, guards and evidence for every type.** A guard reads the items two
  names share, of any type: two people an article itself tells apart (a co-byline, or two mentions
  the guard separates) are evidence the same way two voices in one episode are.
- **Frequency and the canonical pick** follow one rule for every type: every item counts the same,
  whatever its source type (§9, O1, decided 2026-12-11); items of shows in review do not count (§6). The member ids whose cluster changes (8
  on the snapshot) are listed one by one in the identity change's outcome table, and the ones that
  land on a different person become reviewed `apart` entries before the build ships.
- **A served canonical id stays the canonical** of its cluster when a new source type joins it
  (the ledger build's `keep_canonical`, Common `stages/identity/ledger.py`; identity-merge-rule
  §4, "kept if already canonical"; CRFC-005 §3.3, "a later import that adds an alias never moves
  it"). This protects the
  canonical ids, not which cluster a member joins: the 8 ids above changed cluster with
  `keep_canonical` held.
- **A publisher is a far wider scope than a show:** a show names a small cast, a publisher
  thousands of people. Whether the same-scope rule is as safe within a publisher is measured
  (§8, check 5), not assumed.

ADR-186 pins this.

### 3. Joins across scopes

- **The same spelling is already one entity across every scope:** the id is the normalised name,
  so an identical written id is one row whatever shows or publishers write it. That join has no
  guard; the operator accepted it at E06 on 2026-11-25 ("Accept, list them"), with the shared ids
  listed by the census. It is kept; the rule below is for spelling variants only.
- **Reviewed first.** Spelling variants in different scopes (two shows, a show and a publisher, two
  publishers) join only through the reviewed lists (`groups`, `apart`, and the topic groups for
  topics), proposed by a committed script and accepted or rejected by the operator.
- **What is proposed:** pairs of distinct canonical entities of one kind whose labels are equal
  after folding case, accents and punctuation, or after removing a leading title ("Prime Minister
  Narendra Modi" / "Narendra Modi"), across scopes of any source types. On the snapshot the folded
  pairs where one side appears in articles only number 57 people, 16 organisations and 21 topics;
  the full cross-scope count is not measured yet.
- **The accepted and rejected pairs are the labelled set** for a later automatic rule, which is
  measured against it before it exists.

ADR-187 pins this.

### 4. Enrichment and grouping

- **One reader** gives each entity its appearances across every source type. `person_web`,
  `org_web`, `topic_similarity`, `topic_consensus`, `temporal_velocity`, themes and storylines read
  it; none reads a source type by name. It reads public shows only: items of a show in review are
  left out, as Player RFC-138 §4 requires of every aggregate.
- **Public's entity readers are readers too:** the KG index (`server/kg_index.py`), the cards
  (`server/relational_view.py`), the scoped graph (`search/scoped_graph.py`) and the OG cards
  (`og/build.py`). Today they read a hard-coded pair, `ENTITY_SOURCES` (public
  `content_types.py:53`), keep per-type maps by name (`news_person_ref_by_norm` and its siblings,
  `kg_index.py:159-161`), and resolve a label from the podcast map first, then the news map
  (`relational_view.py:313-318`): the "episode's spelling wins" shape removed above. They move to
  the registered source types and one resolution order (Rollout).
- **A per-type parameter is allowed only as a declared input of one rule** (a weight per source
  type, for example), never as a second code path.
- **Themes and storylines: one rule with a per-type weight** (§9, O2, decided 2026-12-11). Every
  type's topics form and sustain themes and storylines through one rule; each source type declares
  a weight, applied in formation and lifecycle alike. Articles start below episodes, as the
  operator decided on 2026-11-18. The weight is chosen by the operator from a table of how many
  themes and storylines change at two or three candidate weights, measured on a prod snapshot
  before it ships. A weight of 0 reproduces today's podcast-only formation, so the range is
  bounded. "News never wakes a quiet storyline" becomes "an article's weight alone does not wake
  one", which the chosen weight must satisfy.
- **What a source type cannot supply yet is a missing input, not a rule.** `topic_consensus` reads
  insights; articles have none on rows until News 2.0, so they contribute nothing to it, and the
  reader says so in its counts.

### 5. Roles

- **Byline authors** are people with the role `author`. They join within their publisher (ADR-180)
  and get no page or bio for now (the operator, 2026-12-10). This is a rule on a role, not on a
  source type, so it holds for any later type whose items carry authors.
- **Co-appearance is a rule on roles** (§9, O4, decided 2026-12-11): people who share an item as
  host, guest or participant. Only podcasts carry those roles today, so the output is the
  episodes-only co-appearance the operator kept on 2026-12-10; a later type with those roles is
  included without a code change. Two people mentioned in one item are not co-appearing.
- **An item's own publisher** is not one of the organisations it names, as the KG index already
  leaves it out (public `server/kg_index.py`); otherwise every article of a publisher would name
  it. Confirmed by the operator on 2026-12-11 (O5).

### 6. Listener settings

- **A source setting (Show news) filters what is shown, at read time.** It hides that source type's
  appearances and counts; it never changes identity, enrichment, grouping or which entities exist.
- **A page whose every appearance the listener's settings hide still exists** (§9, O3, decided
  2026-12-11): it shows the entity (name, bio, logo) and a line such as "3 articles, hidden by your
  Show news setting"; the page offers no control to show them, since the setting is the listener's,
  changed in Settings. Never not found. Theme and storyline pages follow the same rule, and Home's
  and Discover's theme and storyline rails leave out one whose every appearance the setting hides.
  Today's cards cannot do this:
  with `news` off they never read the articles and return None for an entity with no episode
  (public `relational_view.py:703-705`, `:1087-1089`, `:1343-1345`), which Player turns into a 404.
  The card therefore always carries the per-type counts (§1), whatever the setting, and the article
  list only when news is shown; it is never None for an entity with any appearance. That breaks the
  card's "byte for byte the old one without news" promise (public `schemas.py:5574-5578`), so it is
  a Player API contract change with its own version (Rollout).
- **Lookup is existence; interest search is shown** (the operator, 2026-12-11). `resolve_entity`
  resolves every entity whatever the settings, so a link or follow never depends on one.
  `search_interests` leaves out an entity whose every appearance the settings hide; its page is
  reached by link or follow.
- **Source settings exist in Player only** (the operator, 2026-12-11). The operator's surfaces (the
  Workbench and other operator tools) have no source settings and show every source type.
- **A deployment without news is not a setting.** Where news is off for the whole deployment
  (Player's server flag `PLAYER_FEATURE_NEWS` off, or a `VITE_NEWS=0` build), the listener has no
  Show news switch: counts leave articles out, and an entity named only in articles is not found.
  With the server flag off the server answers it as an unknown id; a `VITE_NEWS=0` build is not
  visible to the server, so Player applies the same rule to a card whose appearances are all
  articles. The hidden line appears only where the listener has the switch.
- **Audience is not this filter** (Player RFC-138, shows in review). For a listener, an entity that
  appears only in review shows is the same 404 as an unknown id, with no line: a hidden line would
  reveal the show. A listener sees only entities some public item carries (the rule trending's
  public carrier already applies, Common 73d1e1e). Review items join in identity but do not count
  toward the canonical pick (§2); the enrichment and grouping reader reads public shows only (§4).
  Publishing a show needs no identity rebuild: its joins exist, and the next build counts it.
  The cards (`server/relational_view.py`) are built as the viewer sees them (RFC-138 W5 with P12,
  2026-12-12): an admin's include a show in review's own people, organisations and topics, and a
  listener's and the OG cards' stay the public view. The themes and storylines on the cards are
  the public view for everyone, an admin included: groupings are one answer for every viewer
  (RFC-138 §4, `search/groupings_served.py`), so an admin's card does not show a grouping only a
  show in review's topics make. The entity lookup and the interest search
  (`resolve_entity`, `search_interests`) take the viewer too, public when none is passed: an
  admin's find what only a show in review carries (Player's ask G5, 2026-12-12).

ADR-188 pins this.

### 7. Earlier decisions this RFC changes

Each row names where the decision is recorded and what happens to it. Superseded rows get a note in
their document pointing here; earlier text is appended to, never rewritten. Every row's status was
proposed by the builder and confirmed by the operator on 2026-12-11 (§9, O5); row 10a was then
corrected by the operator the same day (§9, after O5).

| # | Decision | Where | Here |
| --- | --- | --- | --- |
| 1 | Every podcast surface sees news only when it asks for it | RFC-134, goal 3 | **Kept for item surfaces** (catalog, a show's episodes, players), which list one type. **Superseded for entity surfaces** (people, organisations, topics, themes, storylines) by ADR-185 and ADR-188 |
| 1a | Shared reads default to podcast items: catalog builders and search take a type filter defaulting to `podcast_episode`; a surface sees another type only when it asks | public ADR-177 decision 8 | **Kept for item readers. Superseded for identity, enrichment and grouping readers**, which take the registered source types (ADR-185 decision 4, ADR-186 decision 1) |
| 2 | People mentioned in articles join through the existing joining and guards | RFC-134 §8, ADR-180 rule 1 | **Kept**, and made concrete: one build, a scope per type (ADR-186) |
| 3 | Bylines join within their publisher; publishers are organisations | ADR-180 | **Kept.** The publisher is also news' join scope (ADR-186) |
| 4 | Themes form from podcast topics only; storylines cluster from podcast topics; articles attach after; news alone starts only a candidate storyline | RFC-134 §11 (2026-11-18); Common RFC-128, "News in themes and storylines"; Common E05-news, "Decisions: mixed-content themes and storylines" | **Superseded in part** by ADR-185: themes and storylines form from the topics of every source type. The 2026-11-18 decision already foresaw news forming storylines "only after research sets an article's weight"; O2 (decided 2026-12-11) makes it one rule with a per-type weight in formation and lifecycle, articles below episodes, the weight chosen from a measured table (§4). A weight of zero would leave formation podcast-only in effect |
| 4a | A theme's articles kept beside its members: `news_item_ids` per member beside `episode_ids`, and `news_members` for news topics that match no member | Common RFC-128 (themes, `topic_clusters.json` schema 3), `intelligence/search/topic_clusters.py:58`; public UXS-019 | `news_item_ids` beside `episode_ids` is appearances per type: **kept**. `news_members` exists because news topics take no part in forming themes, a category of news topic: **superseded** with row 4 |
| 4b | Storyline formation is separate from news: the attach score decides how news affects a storyline's lifecycle; display shows news of all member topics | Common CRFC-006 (News 2.0) "Formation is separate"; Common CPRD-001 D8 ("Yes for lifecycle, no for display") | **Superseded in part** with row 4: formation reads every type's topics. The lifecycle effect follows O2's per-type weight (decided 2026-12-11); display is kept |
| 4c | A storyline summary variant over its news alone (`<id>#newsonly`, R9) | Common CRFC-006 | **Kept** as a read-time view of one type's appearances (ADR-188's shape), not a category of storyline |
| 5 | Counts stay separate: episodes and articles counted on their own | RFC-134 §11; Common CRFC-005 | **Kept:** counts per source type are the model (§1) |
| 6 | Identity is podcast-only; no news identity build until after E06; the canonical pick counts podcast bridges only | Common `identity-merge-rule.md` §4 step 2 and §8 decision 3 (the operator, 2026-11-25) | **Superseded** by ADR-186. Frequency: every item counts the same (O1, decided 2026-12-11) |
| 7 | Identity decisions are cross-episode | Common RFC-131, ADR-166, ADR-167 | **Generalised:** "episode" reads "item of any source type"; the ledger, guards and the cautious-split rule are unchanged (ADR-186) |
| 8 | Co-appearance stays episodes-only | batch 3 item 3, the operator, 2026-12-10 | **Kept** (the operator's decision), written as a rule on roles (host, guest, participant) rather than on a source type (O4, decided 2026-12-11; §5): the same output today |
| 9 | People named in articles count in trends; byline authors left out; organisations followable; no special Wikidata run | batch 3 item 3, the operator, 2026-12-10 | **Kept,** each as a consequence of §1 and §5 (trends read every appearance; authors by role) |
| 10 | An entity named only in articles is not found for a listener with Show news off | batch 3 item 3 W1 and W2 (public f9d9a080d, Player e5e2a698) | **Superseded** by ADR-188: settings never decide existence. The page exists and says what the settings hide (O3, decided 2026-12-11; §6) |
| 10a | The entity rail's type chip defaults to Podcasts ("RFC-134: podcast surfaces see news only when asked"); "In the news" sits below the podcast items | public UXS-019 (Frozen) | **Changed** (the operator, 2026-12-11): UXS-019's rail is the Workbench's, an operator surface with no source settings, so its entity-rail chip defaults to every source type. Player's entity pages have no type chip: their articles section follows Show news, as it does today (Player `EntityCardBody.vue`); a chip there would be new Player UX for the operator. Item surfaces keep the Podcasts default (row 1) |
| 11 | A publisher counts as a show; reviewed joins across the corpus; articles do not count toward frequency | the operator's three decisions, relayed by database on 2026-12-11, then all put on hold by the operator the same day | The first two **confirmed** by the operator on 2026-12-11 (O5) and pinned in ADR-186 and ADR-187. The third is replaced by O1's decision (every item counts the same, 2026-12-11) |

Built code that follows a superseded row is reworked, not patched: Common 3adf168c (batch 3's W3,
the enrichers' separate news read) is rebuilt on §4's one reader, and public f9d9a080d's
`ENTITY_SOURCES` (batch 3's W1) becomes the registered source types.

### 8. How each goal is checked

| Goal | Check |
| --- | --- |
| 1 | An integration test: an entity named by an episode and an article under two spellings has one card, one id and per-type counts |
| 2 | A unit test: the identity inputs read every registered source type; a static check fails on a content-type literal (`podcast_episode`, `news_article`, `PODCAST_ONLY`, `ENTITY_SOURCES` as a fixed set) in identity, enrichment, grouping or entity-reader code outside the type registry; the entity readers are public's `server/kg_index.py`, `server/relational_view.py`, `search/scoped_graph.py` and `og/build.py`. Its allow-list is reviewed by the operator and is empty for all of these when this ships; only item readers (row 1a) may stay on it |
| 3 | The same static check over the enrichers and the groupings; a test that each takes its entities from the one reader |
| 4 | A test-only third source type (as RFC-134's core release proved the seams) runs through identity, enrichment, grouping and the entity cards |
| 5 | Each identity change on a prod snapshot clone under the corpus change method: merges by scope and by kind, guard blocks, member ids that change cluster and served canonicals moved (predicted as integers); every cross-scope merge read against the reviewed list; and a labelled sample of new within-scope joins, publisher scopes first (precision on a stated number of pairs), since a wrong same-scope merge is otherwise not detected |

### 9. Questions and the operator's answers

All five were decided by the operator on 2026-12-11, each as the builder recommended ("O1-O4 ok on
all recommendations"; "O5 all 7 also as recommended"). None is open.

- **O1: frequency. Decided: every item counts the same, whatever its source type.** The other
  options were a per-type weight, or articles not counting (a source branch inside identity).
  Counting every item moves 8 podcast member ids to a different cluster on the snapshot (served
  canonicals held), two of them to a different person; those are listed in the identity change's
  outcome table and the wrong ones become reviewed `apart` entries before the build ships (§2).
- **O2: themes and storylines. Decided: one rule with a per-type weight,** in formation and
  lifecycle alike; articles start below episodes; the weight is chosen from a measured table of
  two or three candidates (§4). The other options were equal weight, or today's attach-only shape.
  **Settled 2026-12-11 (the operator):** articles start at 0.5 (`ContentType.group_weight`), and
  the rule ships live in batch 3 with no switch (Common `intelligence/entities/formation.py`).
  The table measured on the release's clone shows what 0.5 changes, beside 0069's outcome table.
- **O3: a page whose every appearance the listener's settings hide. Decided: the page exists,**
  with a line saying what the settings hide, and no control on the page (decided later the same
  day, below; §6). The other options were
  not found, or ignoring the setting.
- **O4: co-appearance. Decided: a rule on roles** (host, guest, participant), which gives the
  episodes-only result the operator kept on 2026-12-10 and carries to later types with those
  roles (§5). The other options were a source rule, or every co-mention.
- **O5: the builder's classifications. Decided: all seven as recommended.**
  1. RFC-134 goal 3: kept for item surfaces, superseded for entity surfaces (§7 row 1).
  2. ADR-177 decision 8: kept for item readers; identity, enrichment and grouping read every type
     (row 1a).
  3. Themes: `news_item_ids` per member kept as appearances per type; `news_members` superseded
     (row 4a).
  4. The storyline `#newsonly` summary: kept as a read-time view of one type's appearances (row 4c).
  5. The entity rail's type chip: changed to default to the listener's Show news setting (row 10a);
     corrected below: the Workbench shows every type, and Player's pages have no chip.
  6. Row 11: the publisher as news' join scope (ADR-186) and reviewed joins across the corpus with
     the reviewed pairs as the labelled set (ADR-187) confirmed; "articles do not count toward
     frequency" replaced by O1.
  7. An item's own publisher is not one of the organisations it names (§5).

Decided by the operator later on 2026-12-11, after the reviews by public, database and Player:

- **Lookup and interest search:** lookup always resolves an entity, whatever the settings;
  interest search leaves out an entity whose every appearance the settings hide (§6). The other
  option was interest search keeping it as a hit with its hidden count.
- **The Workbench's entity-rail chip** defaults to every source type: the operator's surfaces have
  no source settings, which exist in Player only (§6, row 10a).
- **Shows in review:** a review-only entity is a 404 for a listener, with no line, as Player
  RFC-138 says (§6). Identity joins review items' people and organisations so the operator sees the
  overlap RFC-138 §8's smoke is for, but they do not count toward the canonical pick, and a
  listener sees only entities a public item carries; aggregates and enrichment read public shows
  only (§2, §4, §6). The other option was no identity input from review items, which leaves the
  admin with unjoined per-episode nodes until the next build after publish.
- **A deployment without news** (server flag off, or a `VITE_NEWS=0` build): an entity named only
  in articles is not found (§6). The other option was a page with no appearances.
- **No control on a hidden page:** the page says what the setting hides and nothing more; the
  listener changes the setting in Settings (§6). The other options were a link to Settings, or a
  button showing the page's articles once.
- **Themes and storylines with every appearance hidden:** the page exists with the hidden line;
  Home's and Discover's rails leave them out (§6). The other option was listing them on the rails.

## Rollout

- **Docs first** (this RFC, ADR-185 to ADR-188, and the notes in the earlier documents).
- **Then the code,** in batch 3 item 3:
  - Common: the one entity reader and the enrichers on it (replacing Common 3adf168c); the identity
    inputs over every type with the scopes of §2, review items joining but not counting toward the
    canonical pick; the one reader over public shows only; byline authors left
    out of the identity candidates (§5), built before 0069's measurement so the measurement is of
    what ships.
  - Public: `ENTITY_SOURCES` and the KG index's per-type maps replaced by the registered source
    types, with one resolution order (§4); the cards carrying `counts` per type and never None
    (§1, §6), under a new Player API contract version that Player's release moves to; lookup
    resolving whatever the settings, interest search filtering (§6); the readers of a theme's
    `news_members` and a storyline's `news_scores` (`db/intents.py:2261-2263`, `:2403-2415`)
    moved with row 4a, so the cards do not silently lose a theme's articles; the storyline OG card
    passing `news=True` like the person, topic and organisation cards (`og/build.py:444`), since
    an OG card has no listener; lookup ignoring a `news` parameter.
  - The card contract, in this order: public ships the new version first (the `counts` map keyed
    by source type, `episode_count` kept as an alias, a 200 card for an entity whose appearances
    the setting hides, a 404 for a review-only entity and, in a deployment without news, for an
    articles-only one), and Player then moves to it, reading both shapes while it does. Player adds
    the hidden branch where an empty card becomes "not found" today (`EntityCardBody.vue`), the
    same on theme and storyline pages, leaves such themes and storylines out of Home's and
    Discover's rails, and stops sending `news` to lookup.
  - Both: the static check of §8.
- **A corpus migration for counts per type** (§1), with its own change number from database: the
  source type in `entity_item_counts`' key (or a new table), the projection build writing it, and
  every reader of `entity_item_counts` moved.
- **Then the corpus change** for the identity build under the method (Common change record 0069,
  the number database assigned on 2026-12-11; the record is not written yet), measured on a prod
  snapshot clone with prod's feeds spec (the publisher check reads it), with the outcome table,
  receipts and undo, and the operator's go before prod. The measurement times the whole identity
  build's statements at about twice the items, not the ledger alone (prod's build had a 388 s
  statement, batch 3 item 19). All of it ships in batch 3 with no switch (the operator,
  2026-12-11): the code is live, so the first nightly after the deploy applies 0069. It is
  measured on a fresh prod dump at the lock with the batch-3 code and every batch-3 data change
  applied first in registry order (0068, 0070, 0071, 0072 to 0076); the operator's go for 0069 is
  the deploy go; the undo is redeploying the previous release, proven on the clone to give back
  the baseline canonical map, or else receipts of `entities.canonical_id` (database, 2026-12-11).
  0069 is not a registered migration: the data migrations run before that first nightly.
- **0069 is done only when every surface built from `entities.canonical_id` is consistent** for
  the affected entities, in this order after the identity publish: the projection build
  (`entity_item_counts`, `entity_weeks`, `cluster_reach`), checked to record the published identity
  build; the search-index rows of moved members (targeted rows, never a rebuild); the enrichment
  outputs keyed by canonical (`person_web`, `org_web`); then themes and storylines.
- **Then the reviewed pairs** (§3): the proposal script, the operator's review, the build applying
  the lists.

## Rollback

- The docs carry no runtime effect.
- The identity change is undone from its receipts (0069): `entities.canonical_id` and the
  `identity_clusters` rows restored, then the derived surfaces of the Rollout rebuilt from the
  restored state, in the same order. A retired identity build cannot be published again today:
  Common `identity/db/corpus_identity.py` retires the previous build when a new one is published
  (`:1127`), and a search of that file found no path that publishes a retired build.

## Not covered

- **Player's documents are not annotated here.** Player adds its pointer notes (its batch-3 W2
  docs; the 404 behaviour is in Player e5e2a698, with no decision record) when the redesign's code
  lands.
- **Older Player builds** (the store apps run older bundles) get a 200 card where they got a 404;
  how they render it is not checked. Player RFC-132 (routes and redirects) was not read for an
  entity URL that used to 404 and now renders.
- **Player's RFC-138 line references** were reported by Player's review and not re-read here.
- **The full count of cross-scope pairs** (§3) is not measured; only the pairs where one side
  appears in articles only.
- **The measurement above used the rehearsal copy of the feeds spec,** not prod's: the publisher
  verified mode reads its `known_hosts`.
- **Byline authors are not yet excluded from the identity build's candidates** (`entity_clusters.py`
  reads every Person node); §5's rule is not built.
- **Objects** (`Object` nodes) are named in §1 but no reader of objects was audited.
- **Search** (the news tables of the index, RFC-134 §9) is not covered: whether person and
  organisation search over every type needs index rows is not decided.
- **The MCP tools, the Workbench and Studio** were not read for per-source logic. Public's scoped
  graph (`search/scoped_graph.py:389-418`) reads `ENTITY_SOURCES` with no setting applied; whether
  Player passes the setting to it is not checked.
- **A bio or logo for an entity with no episode** is not checked: the cards must keep `web`
  filled when the episodes are empty, and whether the enrichers write a record for such an entity
  today is not read.
- **The publisher scope's precision is not measured.** A publisher names far more people than a
  show does; how many within-publisher joins are wrong is unknown until check 5's labelled sample.
- **Reviews.** The advisor (claude-fable-5-1) reviewed this before the operator's decisions and
  again after them, and public, database and Player reviewed it on 2026-12-11; their findings are
  applied here. Player's W2 commit text, database's doc copies and the
  measurement's numbers themselves were not re-read by any reviewer.
