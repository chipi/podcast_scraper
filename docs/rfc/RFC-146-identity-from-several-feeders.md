# RFC-146: Identity from several feeders, and extension content types in Studio and grouping

- **Status**: Draft
- **Authors**: contributed from a product built on the platform
- **Stakeholders**: the platform's engineers (identity build, schema, Studio, enrichment); the
  operator (merge decisions and the order of work)
- **Related ADRs**:
  - [ADR-177](../adr/ADR-177-content-types-and-transports-are-seams.md) (content types are seams)
  - [ADR-185](../adr/ADR-185-an-entity-is-source-agnostic.md) (an entity is source-agnostic)
  - [ADR-186](../adr/ADR-186-cross-corpus-identity-is-one-build.md) (one identity build over every
    source type)
  - [ADR-187](../adr/ADR-187-joins-across-scopes-are-reviewed.md) (joins across scopes are reviewed)
- **Related RFCs**:
  - [RFC-139](RFC-139-every-entity-every-source.md) (one entity model and cross-corpus identity)
  - [RFC-141](RFC-141-non-text-content-types.md) (non-text content types)
- **Base**: `public/b5-public` at `b0997d2d5`, with the build's repository on its batch 5 branch

## Abstract

- **What:** the identity build takes evidence from a product built on the platform, beside what it
  reads today: identifiers items state, joins a named person reviewed, and declared aliases. The same
  contribution lists what Studio, grouping and the job queue need before they treat an extension's
  content types as they treat podcasts.
- **Why:** identity today comes from names that are said. A product whose documents carry an
  identifier, or whose feeds belong to a known organisation, cannot put that knowledge in the graph.
- **How:** one optional extension point. The build validates the evidence, stores it, applies what is
  valid as ledger decisions and never rewrites an extracted id.

**Architecture alignment:** this builds on RFC-139 and ADR-186. It adds no node or edge type and no
second writer of an entity's canonical id. The identity build itself is not in this repository; its
side is described here by behaviour and specified in a companion record kept with the build.

**What exists.** The first build (I1), the extension point (I2), the merge of evidence into the
rows build (I3), the identifiers items state, with the join over them (I4), and the legal-form rule
(I5, switched off) are built on this
branch. An earlier probe of I3 (a working change with no tests)
was removed; [What the probe did differently](#what-the-probe-did-differently) records what it did.
Everything else is a proposal with no code.

## Problem Statement

The platform was built around podcast episodes. Three of its assumptions do not hold for a product
that registers its own content types:

1. **Identity comes from names that are said.** The build plans from written names, the spelling
   rules, per-item bridge aliases and reviewed lists. A document that states who published it, with
   an identifier, has no way to carry that into the build.
2. **The consolidation step plans every build afresh.** A join applied once by any other means is
   reverted by the next build, so knowledge must be a build input.
3. **The catalogue behind Studio holds one content type.** Items of other types are in the corpus
   rows and are not listed.

The result is a graph that holds one organisation under several spellings ("Acme", "Acme
Corporation"), and a product that matches names again at read time on every surface.

**Measured starting point**, on one extension's corpus of under a thousand items of several content
types (2026-12-28): no identity build had ever been published, and the normal order of work (ingest,
then enrich) could not make the first one; the platform's rules alone would have merged a handful of
organisations, and reviewed groups for the product's reference organisations some tens more; Studio
listed the podcast items only.

**Use cases:**

1. **A document carries an identifier.** Its organisation is one entity under that identifier,
   whatever the text calls it.
2. **A product knows two names are one.** After a person accepts it, "Acme" and "Acme Corporation"
   join on every build; "Acme Corporation" and "Acme Labs", a unit of it, never do.
3. **An operator inspects the corpus.** Every registered type appears in the graph, the library and
   coverage, and a wrong join can be seen and rejected.

## Goals

1. **Known identity reaches the graph.** What a source states about an item is build input.
2. **Every join is a ledger decision** that names its source and can be withdrawn.
3. **No unreviewed, unmeasured name joins.** A name match alone only proposes. The probe did not
   meet this goal: in the measured run its first build merged some tens of organisations with one
   decision recorded, so nearly all joins came from the alias rule, and the one proposal later
   rejected shows that the rule errs. Under this design those joins are proposals.
4. **A product that supplies nothing sees no change** from the identity evidence path.
5. **A registered content type is visible** wherever the platform lists, filters or counts content.

## Constraints and Assumptions

**Constraints:**

- A wrong merge is worse than a split.
- A served canonical id moves only under the
  [corpus change method](../guides/CORPUS_CHANGE_METHOD.md). A nightly build never moves one because
  of extension evidence; such a change is held (see Served canonicals).
- An entity id is the normalised name, so two different organisations with the same written name are
  already one row. Nothing here splits a written id per mention.
- The build's existing refusals are all-or-nothing, so extension input must be checked before it
  reaches them.

**Assumptions:**

- A product can state, from its own data and the ids the build holds, what it knows about which ids
  are one organisation and which are not.

## Design and Implementation

### 1. Where identity knowledge comes from

| Feeder | What it states | How it reaches the build |
| --- | --- | --- |
| The content type | What it **knows** about an item: publisher or owning organisation, with identifiers | Graph nodes through `ContentType.kg_extend` (exists), and evidence with source `identifier` |
| A reference set | Organisations the product holds before any item names them, with identifiers and classed aliases | Evidence with source `alias` or `reviewed` |
| Text extraction | Names found in the text | Nodes as extracted |
| A person | Accept, reject, keep apart | The platform's decisions, or a product's evidence with source `reviewed` |
| A product's own data | A unit and its parent, or names listed as distinct, with no person named | A keep-apart pair with source `declared` |

A product derives its reference set from its own source registry, so a source added today is known
before any item names it. An entity row appears in the corpus only once an item writes its id, and
the build joins ids that exist. Writing what a type knows uses `kg_extend` and `join_scope`, which
exist, and an organisation's identifiers are persisted as claims when its item is imported (I4).

**Parts are never merged into wholes.** A company and its subsidiary are two entities; the relation
stays in the product's data and the pair goes into `apart`, as `declared` unless a named person
decided it.

### 2. Evidence has sources

A group has one of three sources (identifier, reviewed, alias). A keep-apart pair has one of two
(reviewed, declared): an identifier and an alias are ways of saying that names are one, not that two
are distinct.

- **Identifier:** an item states `(scheme, value)`. This is not a name join, and is outside ADR-187.
- **Reviewed:** a named person accepted this written id for this reference entity, with who and when.
  It is a reviewed list held by another party, admitted under ADR-187 decision 1 by a one-sentence
  amendment. Proposed sentence: "A reviewed list held by another party, naming who accepted each
  pair and when, is a reviewed list under this decision."
- **Alias:** a label equals a declared alias after normalisation. This is a rule in ADR-187's sense.
  Alias matches are **proposals** and do not join until a person accepts the pair, or the product's
  rule ships with precision and recall on a labelled sample of that product's corpus (ADR-187
  decision 4).
- **Declared** (pairs only): the product states that two ids are distinct and no named person stands
  behind it.

`reviewed` means a named person, with who and when, on a group and on a pair alike.

**A decision on a name covers only the id that was read,** not its legal-form spellings. Folding
spellings inside evidence would be an unmeasured alias rule, which ADR-187 decision 4 forbids; it is
the legal-form rule (I5), with its own labelled sample.

Each build reports its new evidence joins.

A written name is in one of these states:

| State | Meaning |
| --- | --- |
| Extracted | The id is written; no evidence speaks about it |
| Proposed | Evidence offers a join that may not apply yet (an unmeasured alias match) |
| Held | A join or a cut that would move a served canonical; recorded and reported, not applied |
| Joined | Applied; the id's `canonical_id` points at its cluster |
| Rejected | A keep-apart is recorded for the pair |

For example (invented): a maker of display panels, "ACME Display Co.", writes the short name "ACM",
which is also the abbreviation of a public body, the Aviation and Coastal Ministry. An alias match
proposes the join; a person rejects it.

### 3. The hook

`Extension.identity_evidence` is optional. It takes `{written id: label}` for the ids the build holds
and returns a document. The build passes it only what a product can read from the rows: the written
organisation ids and their labels, no other kinds, and no identifiers until open question 7 is
decided. Less data is also less to hash and less time inside the build's leases.

```python
{
    "version": 1,
    "groups": [
        {
            "ids": ["org:acme", "org:acme-corporation"],
            "source": "identifier" | "reviewed" | "alias",
            "why": "text shown to a reviewer",
            "identifier": {"scheme": "...", "value": "..."},   # source identifier
            "reviewer": "...", "reviewed_at": "YYYY-MM-DD",    # source reviewed
            "canonical": "org:acme-corporation",                # optional
            "display": "Acme Corporation",                      # optional
        }
    ],
    "apart": [
        {
            "ids": ["org:acme-corporation", "org:acme-labs"],
            "source": "reviewed" | "declared",
            "why": "...",
            "reviewer": "...", "reviewed_at": "YYYY-MM-DD",    # source reviewed
        }
    ],
    # optional: without it, every alias group is a proposal
    "alias_rule": {"sample": "...", "precision": 0.0, "recall": 0.0},
}
```

The producer declares the **source** only. It does not declare a basis.

**Time.** A hook is warned about after 60 seconds and fails the build (`IdentityEvidenceFailed`,
naming the extension) after 300 (`IDENTITY_EVIDENCE_WARN_SECONDS`,
`IDENTITY_EVIDENCE_DEADLINE_SECONDS` in `extensions.py`), since the build holds its leases while it
waits. The hook runs on a thread of its own, which cannot be stopped: past the deadline it runs on
until it returns or the process ends, keeps the connections it holds, and anything it writes is still
written; its answer is discarded, and a long-lived process calls it again beside it on the next
build. Thread-local sessions of the calling thread do not carry over to it, and a query still running
when the interpreter exits is cut off.

### 4. Scope and validation

- Evidence covers **organisation ids only**, and one kind per group.
- The build validates each extension's evidence on its own, **drops** what is invalid and reports it
  per extension. Invalid: a non-organisation id, a mixed-kind group, an id the build does not hold, a
  group or pair that contradicts a committed reviewed list (the list wins and the conflict is
  reported), a group holding two values of one identifier scheme, or a group contradicting another
  group or pair.
- **A keep-apart pair against a group** holding both its ids: a `reviewed` pair drops the group,
  whatever its source. A `declared` pair drops an unreviewed group (identifier or alias); against a
  `reviewed` group the pair itself is dropped and reported.
- A dropped group is dropped **whole**: a group `{a, b, c}` with a keep-apart `{a, b}` loses `c`'s
  join too.
- An **unknown top-level key** is dropped and reported, and the rest of the document is taken: a
  producer that adds a field must not fail a build as lost evidence. A misspelt `groups` or `apart`
  is therefore read as not supplied, and only the report says so. An unknown key inside a group or a
  pair drops that entry; `why` is required. An unknown `version` still refuses the document
  (section 8).
- **Bounds.** A `why` or an `alias_rule` sample holds at most 2,000 characters and any other text
  512 (`text_too_long`); a group holds at most 100 ids (`too_many_ids`). A document keeps the
  entries that fit in 50,000 entries and 16 MiB of stored JSON, pairs first, and counts the rest
  (`document_full`, which names the first five). A build writes a group's `why` on its first edge alone.
- **Text no column takes** (a NUL, or a surrogate UTF-8 cannot hold) drops the group, pair or
  `alias_rule` that holds it (`unstorable_text`), so what an extension states never stops a build.
- Contradictions **between extensions** are not checked when each document is validated: the merge
  (I3) checks them, with a symmetric rule (both dropped).
- The build **never refuses because of what an extension's evidence says**. It does fail or refuse
  when evidence it should have is missing (below).
- Every row keeps the **name of the extension** that supplied it.

**Current fault.** In the probe, a mixed-kind group, or an `apart` that contradicts a reviewed group,
refuses the whole build; an evidence `apart` can split a served cluster with no refusal; and the
evidence of all extensions is merged anonymously.

### 5. Basis and precedence

The build assigns the basis; the producer declares only the source. Extension evidence is written
with basis `rule`, scorer `identity-evidence:<extension>`, and the person and date in the row's
evidence. `human` stays the platform operator's. A product-held decision ranks at the top of
extension evidence, below committed lists; on conflict the list wins and the conflict is reported.
The database owner keeps basis `rule` with that scorer; no basis value is added.

| Rank | Who | Basis |
| --- | --- | --- |
| 1 | A platform operator's run-time decision (I6) | `human` |
| 2 | The committed reviewed lists | `human` |
| 3 | A product's reviewed decision: reject (a `reviewed` pair), then accept | `rule` |
| 4 | A product's `declared` keep-apart pairs | `rule` |
| 5 | An identifier an item states | `rule` |
| 6 | A product's alias rule, once measured | `rule` |

Ranks 1 to 3 against each other are the platform's early leaning and are to be confirmed in review.

**Current faults.** The basis check on `identity_changes` allows only `rule`, `scorer` and `human`.
The probe writes the producer's string unvalidated, `human` carries powers elsewhere in the build,
and an evidence display name is recorded as an operator rule.

### 6. Served canonicals

Canonical order: the platform's reviewed canonical, a served canonical, an evidence canonical, the
rules. Evidence attaches unserved ids to a served cluster, which keeps its id. Evidence groups do not
count toward the served-canonicals check. A group that would join two served canonicals, or an
`apart` that would split a served cluster, is held: recorded, reported, not applied, and the build
proceeds. A held item applies only in an operator-run build under the corpus change method. A
withdrawal of evidence that would split a served cluster is held the same way. So is a join that
would give a served cluster another canonical, through a committed list's canonical for one of the
ids it brings. [Applying a held item](#applying-a-held-item-i7) is how one is decided.

A keep-apart against a served join is held **and reported** whatever the join rests on (an
identifier, the legal-form rule, an extension's group), a `declared` pair as a `reviewed` one: it is
something to decide, with its ids, its `source` and the reason, in the build's report and in the
cluster's `confirm` decision. A `reviewed` pair that another extension's group contradicts is not
applied (section 4), and where the two ids are served as one it is held too
(`contradicts_extension_group`). This is the one case where the two sources differ: a `declared`
pair that another extension's group contradicts is dropped only, also where its ids are served as
one.

**A published join is applied again, so it gives way where it must.** A new pair of the platform's
name rule can put two served canonicals in one component through a join that evidence, claims or the
legal-form rule made. The new pair is cut, held and reported (`served_canonicals_meet`, source
`platform`), and nothing served moves. Where the ledger or a committed list joins the two clusters,
the published join is what gives way, held as it would be if stated now. A component that the
platform's own joins would refuse by themselves still refuses.

A keep-apart is held only where it takes part in splitting a served cluster: another pair of the same
component, which divides nothing served, applies.

A canonical needs no justification of its own: the group's `why` covers it. The build records which
step chose a cluster's canonical in the evidence of its `confirm` decision (for an evidence
canonical, naming the extension). Since an evidence canonical ranks below a served one, it decides
only for clusters that are not served.

A group's `display` is the shown name of the cluster that holds its canonical, after a committed
list's name and ahead of the rules'; two different ones decide nothing.

### 7. Reproducibility

- The evidence is **sorted canonically** (ids within a group, then groups and pairs, by extension
  name and ids). Neither the hash nor a decision key depends on list order or extension order.
- The **full evidence document is stored with the build**, not only its hash, in a new table
  `identity_build_evidence (build_id, extension, document JSONB, sha256)`, `build_id` referencing the
  build with `ON DELETE CASCADE`, unique on `(build_id, extension)`. The build's `inputs` keeps only
  the hashes.
- The hook reads the product's data **outside the build's snapshot**, so the two reads can differ.
  The stored document is what the build used: replaying it against a copy of the corpus at that
  state gives the same plan, without the product's data.

### 8. Missing evidence

- **A loss guard.** An uninstalled extension, or a hook returning nothing, must not silently undo
  every evidence join and change served ids on the next build. When an earlier build used evidence
  from an extension and this one has none from it, the build refuses with `evidence_lost`, modelled
  on the existing refusal for lost configuration. An **explicit withdrawal command** records that the
  evidence is meant to go.
- **A broken extension.** The build loads extensions, so a broken entry point would fail it. The
  build fails loudly at its start and names the extension. A hook that raises does the same. The
  published build stays.
- The guard detects an extension that supplies nothing, not one that supplies less (open question 6).

| Failure | What the build does |
| --- | --- |
| Entry point does not load, or the hook raises | Fails at start, names the extension |
| Unknown `version` or wrong shape | Drops that extension's document and reports it; if it supplied evidence before, `evidence_lost` |
| Unknown top-level key | Drops the key, reports it, takes the rest |
| An invalid group or pair | Drops it, reports it, proceeds |
| Conflict with a committed list | The list wins; reported |
| A join of two served canonicals, or a split of a served cluster | Held, reported, proceeds |
| Evidence gone (uninstalled, empty) | Refuses `evidence_lost` |
| Files import over a corpus whose build used evidence | Refuses `evidence_lost` |

### 9. Which builds call the hook

The probe's hook sat in the function that assembles the build's inputs, which the **files import**
and the **migration gate's build** also reach. The design restricts the hook to the rows build:
the files import does not call it, and the gate's build replays the evidence stored with the
published build instead of calling a product's code inside a gate.

### 10. The first build

The first identity build on a corpus served from rows is an **explicit command** an operator runs
once, never a side effect of serving or of a scheduled run. It builds only when `identity_builds`
holds no row other than refused ones.

### 11. Undo

There is no restore of a retired build. Undo is a reject (or a withdrawal) plus a new build, and that
is itself a served change: under section 6 a split of a served cluster is held and applies only in an
operator-run build under the corpus change method. For the first build, the only way back is a copy
of the database taken before it.

### Applying a held item (I7)

**Status:** built on this branch, not yet reviewed by the platform. The five questions at the
end of this section are built as stated there and are open to change.

```text
identity-held                                               # list, read-only
identity-apply-held <held id> --reviewer <name> --reason <text> [--decide accept|apart] [--apply]
identity-withdraw-decision <decision id> --reviewer <name> --reason <text> [--apply]
```

**What the command writes.** A held item is applied by recording a reviewed decision that every later
rows build reads, never by changing the served rows directly. There are two decisions: `accept` (these
ids are one) and `apart` (this pair is two). They are the store of I6, an operator's decisions as a
build input with basis `human`, so that store is built first and this command is its first writer.

**What a held item is.** The build gives each held item an `id`, written with it in the report and in
the cluster's `confirm` decision, so no new table holds held items. The id is the first 16 hex of a
sha256 over: the reason, the extension, the source, the sorted ids, what caused it (the group without
its `why` and `display`, or the published join's scorer, version and pair), and every served cluster
those ids touch (canonical and members). Names, dates, decision ids, build numbers and the items
stating a claim are not in it, so a rebuild of the same state keeps the id.

**Refused if the state changed.** The command refuses unless both hold: the build's current inputs
equal the published build's (`pending_changes` otherwise: run the identity build first, so that an
apply changes one thing), and the id is in the published build's held items (`held_item_stale` when
the same reason and ids are held under another id, `held_item_unknown` otherwise).

**What is applied.** A held pair of the platform's name rule (source `platform`) is applied by an
`accept`, as two served canonicals that would meet.

| Held because | Decision | What the build then does |
| --- | --- | --- |
| Two served canonicals would meet | `accept` of the group's ids | Both clusters join |
| A join would give a served cluster another canonical | `accept` of the group's ids | The join applies and the canonical moves |
| A keep-apart would split a served cluster (`contradicts_extension_group` too) | `apart` of the pair | The cluster is planned again without the pair |
| A served join is no longer stated (withdrawn evidence, a vanished claim, a changed label, the legal-form rule off) | `apart` of the join's pair | The same |

- A split names a pair, never a side per member: where the other members go follows from the joins
  that remain, and a member that could go either way is left on its own. The dry run shows it.
- One decision must not release a second held item. Today a committed list's `apart` drops every
  published evidence join of the cluster it splits, those no longer stated included, so the build of
  this command keeps the other held joins, and lists any item the decision resolves.
- An `accept` or `apart` that contradicts a committed list or a ledger cluster is refused when it is
  written (`contradicts_list`, `contradicts_ledger`): stored, it would refuse every build.

**Ids.** When two served clusters join, the survivor is the platform's choice as today: a committed
list's canonical, else the served id seen first. When one splits, the served id stays with the side
that holds it; the other side takes a canonical by the rules, and a side of one id is no longer a
served canonical, so a later join can take it without a hold. A retired canonical is handled as any
build handles a moved one: `entities.canonical_id` of each member and of aliases pointing at it,
attribution and `about` rows derived again, the items stamped, the corpus revision bumped, and stored
references resolved at read time (`canonical_ids_of`). The platform rewrites no reference held outside
the corpus schema: a product that stores follows by id re-keys them from `identity_changes`.

**Where the decision is stored.** A corpus table, a migration reviewed by the database owner:
`identity_decisions` (id, kind, sorted ids, reviewer, reason, when, the held id, and who withdrew it,
when and why). Rows are withdrawn, never deleted. Its hash is a build input, so a decision publishes a
new build and an empty table adds no input. It is loaded beside the committed lists, under its own
scorer and key, by the rows build and by the migration gate's build. It ranks above everything an
extension states, the identifiers and the legal-form rule. Ranking it above the committed lists
(section 5, rank 1) is not part of this command.

**Run.** One held item per run, a dry run unless `--apply`. It takes the identity build's leases,
reads once, calls the extensions' hooks (stored evidence is not replayed), plans with the decision
added in memory, and writes decision and build in one transaction. The output is the build report and
a `decision` part: the item, the decision, each touched cluster before and after, the canonicals that
move, the members left alone, and any other held item resolved. Exit codes are those of
`identity-first-build`: 0 published or the dry run would, 1 refused or failed, 2 not a corpus this
builds, 4 published but the twin repair or projections failed.

**Listing.** `identity-held` reads the published build's `confirm` decisions: id, reason, source,
extension, ids and the clusters touched. W5 reads the same.

**Undo.** `identity-withdraw-decision` marks the row withdrawn and builds. The served rows do not move
back by themselves: withdrawing an `accept` or an `apart` leaves a served cluster that the next build
holds again, to be applied as any other held item. It takes the checks an apply takes: it refuses
while changes are pending, when the build would apply a held join (`releases_held_item`), and when it
would move a served id (`would_move_served`, naming each move).

**Corpus change method.** It applies: served ids move. On a production corpus an apply is a change
record, a dry run on a copy as the prediction, a copy of the database and the operator's go.

**Tests.** Each kind applied, then a second build unchanged; the survivor, the retired id and no alias
chain; a three-member split with one member left alone; a vanished claim that returns does not rejoin;
a stale, an unknown and a pending-changes refusal, each writing nothing; a dry run writes neither
decision nor build; a decision against a committed list refused; a second held item of the same
cluster stays held; withdraw holds again; the migration gate's build reads the decision; with no
decision the golden digest holds.

**Out of scope:** more than one item per run, choosing the canonical, releasing a hold so that the
build follows the evidence again, persons, republishing a retired build, the view (W5).

**Built this way, open to change** (the five questions of the design):

1. One store for I6 and I7, I6 first: `identity_decisions` (`corpus_0047`), rows withdrawn and never
   deleted.
2. An operator's decision does not override a committed list: a contradicting one is refused when
   written (`contradicts_list`). One that a later list comes to contradict is **withdrawn** by the
   build that publishes without it, in the same transaction, with `withdrawn_by` naming the list
   (`list:<name>`) and a reason naming the entry, so that removing the entry later brings nothing
   back. A dry run, a refused build and an unchanged one withdraw nothing; a change of a list is a
   change of the build's inputs, so the next build publishes and withdraws. No build is refused for
   it. The list wins, so that build moves whatever the list says, served ids included.
3. For a join no longer stated, a standing `apart`; there is no "release".
4. Pending changes refuse (`pending_changes`), and the message names what to run.
5. One change record per apply (documentation only).

**As built, where it differs from the design above or adds to it.**

- **Sides of an `apart`** are computed by every build from what is stated then, whether or not it
  would be applied, so nothing but the decision is stored. A group counts whole, so `apart(b, c)`
  against a group `{a, b, c}` leaves `a` on its own. Several aparts are taken in the order they were
  made.
- **A split side stands for a served canonical in the build that applies the `apart`,** so that no
  held join takes it the moment it is split off. From the next build a side of two or more is served
  in any case; a side of one is not.
- **`releases_held_item`.** The command plans the build and the one after it, and refuses a decision
  by which a held join other than its own would be applied by either. A held item that the decision
  divides, or that lies inside the clusters an accept joins, is listed as resolved.
- **The ledger** (person and organisation clusters from names) takes an operator's `apart` as a pair
  it never joins, whether or not the two names match. An `accept` is refused over a committed list's
  pair and over a pair the ledger keeps apart, unless the ledger only holds it for a person's review
  or because of an operator's own `apart`; a stored `accept` ranks above a guard the ledger raises
  later.
- **Either decision can be taken on a held item** (`--decide`): `apart` refuses a held join for good,
  on one pair of its ids (the first two that serve apart, which drops a longer group whole), and
  `accept` keeps a join whose split is held. So two items that block each other are decided by
  refusing or keeping the join first.
- **A build from before held items had ids** is built once more by the next rows build.
- **Ids of a decision the corpus no longer writes** are left out of it and reported; a decision left
  with fewer than two ids is ignored.
- **Withdrawing** is checked as an apply is, so an `apart` on a pair that a source still states as
  one, and that would join again by itself, cannot be withdrawn until the source stops. An operator
  who wants the pair joined lists it as one in a committed list group, which withdraws the `apart` in
  the next build. A join that another source still states is not held after an `accept` is withdrawn: it is
  that source's join by then. The command says in words, on a dry run too, what stays joined, who
  states it and what would separate it: undo is then two steps.
- `identity-held` also lists the standing decisions, with the id that withdrawing takes, those the
  published build ignores, and those a committed list withdrew. Each command
  that writes needs `--output-dir`, as the other identity commands do.

### What the probe did differently

| Design | Probe |
| --- | --- |
| Explicit first-build command | Builds automatically when an extension supplies evidence |
| Versioned schema with `source` | Separate `groups`, `apart`, `canonical`, `display`, with a producer-declared `basis` |
| Organisation only, validated, dropped per extension, named | Unvalidated, merged anonymously, can refuse the build |
| Basis `rule`, scorer per extension | Producer's basis string, one scorer |
| Aliases are proposals | Alias matches join |
| Served canonical keeps its id; held items | An evidence canonical outranks a served one, and evidence groups count with reviewed ones |
| Sorted, stored evidence | Hash of the unsorted document only |
| Loss guard and withdrawal | None |
| Rows build only | The files import and the gate's build reach the hook |

The probe's first-build and evidence changes also gave the platform operator nothing: only a
product's decisions reached a build. The first two rows are built as designed (I1, I2), except that
validation against committed lists and stored identifiers belongs to the merge (I3).

### The changes

All are in the scope of batch 5. The state is "built on this branch", "probe" (run once, then
removed) or "proposed".

#### Identity

| # | Change | Smallest generic shape | Out of scope | State | Issue |
| --- | --- | --- | --- | --- | --- |
| I1 | A first build on a rows corpus | The explicit command (section 10) | Republishing a retired build | Built on this branch; tests kept with the build | Tracked with the build |
| I2 | The extension point | `Extension.identity_evidence` and the document of section 3 | Fuzzy or model matching; persons | Built on this branch: `tests/unit/podcast_scraper/identity/test_evidence.py` | [#2847](https://github.com/chipi/podcast_scraper/issues/2847) |
| I3 | The build merges the evidence | Sections 4 to 9 | Product data in the platform's lists | Built on this branch; tests kept with the build | Tracked with the build |
| I4 | Identifiers persisted; a shared identifier joins | Claims written at ingest; the build joins ids whose claims share `(scheme, value)` under its own scorer, then writes the canonical's identifier; the clash refusal stays (below) | Looking identifiers up outside; units into parents | Built on this branch: `tests/unit/podcast_scraper/db/test_identifier_claims.py`; the join's tests are kept with the build | [#2848](https://github.com/chipi/podcast_scraper/issues/2848); the join is tracked with the build |
| I5 | A legal-form rule for organisations | A read-only script proposes, a person labels, the rule ships with precision and recall | Brand and former names; persons | Built on this branch, switched off; measured on one corpus's labelled pairs, which also shaped its cuts | Tracked with the build |
| I6 | An operator's decisions as a build input | Stored `accept` and `apart` with basis `human`, hashed | The routes and view (W5) | Built on this branch; tests kept with the build | Tracked with the build |
| I7 | Applying a held item | `identity-apply-held`, a dry run by default, one item per run, recorded as a reviewed decision ([design](#applying-a-held-item-i7)) | Batches; an undo command; the Studio view (W5) | Built on this branch; tests kept with the build | Tracked with the build |

**The shape of I4, as the database owner answered.** `entity_identifiers` stays. Beside it a claims
table is written at ingest, `entity_identifier_claims (entity_id, scheme, value, item_id,
extension)`, unique on all but `extension`, a scheme of at most 128 bytes and a value of at most
1,024 (the table refuses what the import drops). The build joins the ids whose claims share
`(scheme, value)` and then writes the canonical's identifier to `entity_identifiers`; a clash stays a
refusal. The migration is its own commit, with its record reviewed before the code that writes the
table.

**As built.**

- **The claims** are written by the one per-item KG writer, from `Organization` nodes only, and
  replaced when the item is imported again. An entry kg.v3.schema.json would not take, or one too
  long to index, is dropped with a warning. An entry holding a NUL is dropped with the same warning
  from the node's own properties too, since no column takes it; a NUL anywhere else in a node still
  refuses the item. An item that is not served keeps its claims, and the
  build does not read them. `extension` is NULL for the platform's own content types.
- **The join** is a decision on basis `rule`, scorer `identity-identifier`, naming the scheme, the
  value and at most five items. It is judged after the extensions' groups, so an identifier never
  outranks a reviewed or declared pair, a list or a ledger block, and never moves or joins served
  canonicals. A join the published build made that no item states now is held.
- **The refusal that stays** is the one over `entity_identifiers` rows that no build wrote. **A
  claim never refuses a build** (section 4): a claims join that would bring two values of one
  scheme is left out, and two values inside a component the platform's own rules make are reported
  and written to nobody. The platform confirmed this in review: a clash only claims show is dropped
  and reported.
- **`entity_identifiers`** gets, per organisation cluster, each scheme its members claim one value
  of, on the canonical: one value per scheme and organisation. A value two clusters claim is
  written to neither. A row a build writes names it (`entity_identifiers.build_id`, nullable, in
  the claims migration); a later build that keeps the row re-stamps it, moves or removes only rows
  that name a build, and reads only the others as stored identifiers. A build that changes nothing
  writes nothing. A build a row names cannot be deleted.
- A files import over a corpus whose build joined by identifier refuses
  (`identifier_joins_lost`), as `evidence_lost` does for evidence.

An interface change (I2, W1) needs its entry in
[the guide to extension interface changes](../guides/EXTENSION_INTERFACE_CHANGES.md). That guide lists
changes that have landed, so the entry lands with the code.

#### Studio

| # | Change | Smallest generic shape | Out of scope | State | Issue |
| --- | --- | --- | --- | --- | --- |
| W1 | The catalogue follows the registry | A type declares `ContentType.catalogued` (never inferred); artifact listing and route, node expansion, library list and digest follow; caps count items per type (the graph's default load shares its one cap between types in turn). The Player's catalogue stays podcasts | Type filters; coverage | Built (batch 5) | [#2849](https://github.com/chipi/podcast_scraper/issues/2849) |
| W2 | Type lists come from the registry | Health lists every registered type the corpus holds, with `ContentType.label`; the search Type filter and the Library sources follow | Indexing (#2835) | Built (batch 5) | [#2850](https://github.com/chipi/podcast_scraper/issues/2850) |
| W3 | One search row per entity | Merge `kg_entity` and `kg_topic` hits by canonical id | Ranking | Proposed | [#2851](https://github.com/chipi/podcast_scraper/issues/2851) |
| W4 | Coverage per content type | Coverage counts rows per type, expects only its profile's stages, and reports an unregistered type as not counted; the all-clear needs every type counted and complete | The catalogue | Built (batch 5) | [#2852](https://github.com/chipi/podcast_scraper/issues/2852) |
| W5 | The identity ledger is visible | Operator routes over builds, changes, clusters, held items and refusals, a view, then decisions (needs I6) | Republishing an earlier build | Proposed | [#2853](https://github.com/chipi/podcast_scraper/issues/2853) |

#### Grouping and jobs

| # | Change | Smallest generic shape | State | Issue |
| --- | --- | --- | --- | --- |
| G1 | Declared type weights apply in formation | Every item at its type's `group_weight`, with the pair minimum set in the same change | Proposed | Tracked with the build |
| G2 | Storylines on a growing corpus | A decision on the intended behaviour | A question | Tracked with the build |
| J1 | A queued job that nothing will run says so | A warning, a note beside the job, or a one-shot drain command | Proposed | [#2854](https://github.com/chipi/podcast_scraper/issues/2854) |

**J1 may be covered by RFC-141 phase 1a+: to be checked before anything is built.** As RFC-141
section 7 describes it, `after` chains data jobs in the jobs worker's schedule, while the stuck job is
a row of the pipeline job queue that only the server's sweeper promotes, so `after` does not promote
it. Running enrichment as a data job could remove the need.

The platform's side has independently seen accepted identity merges that were never applied; it will
check I3 and I6 against its own case. Nothing else above is reported as in hand.

## Key Decisions

1. **Evidence is a stored input to every rows build.** The build plans afresh, so anything applied
   once is lost at the next run.
2. **A link is a ledger decision, never an id rewrite.** It can be withdrawn and one code path writes
   it.
3. **The build, not the producer, decides what evidence may do.** Basis, rank, validation and served
   ids are the platform's.
4. **Product entity classes are not platform kinds.** Kinds stay person, organisation, topic and
   object; a product keeps classes and relations on its own reference entities.

## Alternatives Considered

1. **Rewrite extracted ids at write time.** Not undoable and a second writer of identity. Rejected.
2. **Fuzzy or model matching.** No labelled set, and a wrong merge is worse than a split. Rejected.
3. **Add a product's data to the platform's reviewed lists.** Puts one product's data in the
   platform. Rejected.
4. **Join on every exact alias.** It is what the probe did; the measured rejection shows it errs, and
   ADR-187 asks for review or measurement. Rejected.
5. **Merge units into parents.** Loses which of the two a text meant. Rejected.
6. **New entity kinds in the platform model.** An ontology change before any product has proved a
   taxonomy. Rejected for now.
7. **A product calls the build with its own list.** The next platform-triggered build would revert it.
   Rejected.

## Evidence

A real build was run with the probe on a **copy** of one extension's development database.

- Build 1 was published over some twelve thousand clusters; a second run reported its inputs
  unchanged. Some tens of organisations merged.
- After the further decisions, build 2 was published, moving a few tens of canonical ids; a second
  run reported its inputs unchanged.
- The keep-apart pairs checked were all apart. No build was refused.

**Status of this evidence:**

- The decisions were made **by an agent session reading passages on the copy, not by a person's
  review**. They are not a labelled set, and no precision figure exists.
- Saved output exists for both builds, their re-runs, the keep-apart check and the counts after
  build 2. It does not exist for the organisation count after build 1.
- The platform's identity unit tests gave 634 passed with and without the probe, with the
  contributing extension left out. No log of that run is saved with the work: **to be re-run and saved
  with the first code push**.
- **The measured database had no published build before**, so the rule about served canonicals was
  never exercised. A corpus that already has a published build must be measured before the identity
  core is accepted.
- The measured build does not follow this design: under it, the alias joins would be proposals.

Exact counts are in the companion record.

## Testing Strategy

### What the platform will check

1. **No change without evidence.** For I1, I2 and I3 each, two cases: no hook installed, and a hook
   returning empty. The platform's side will replay this on its own copy of a corpus and expects a
   **byte-identical** identity build. For I1 and I2 a test kept with the build pins what a build
   stores over a fixture corpus to the value the base gave, and I3's two cases are held to the same
   value. No comparison has been made on a copy of a real corpus.
2. **The measured numbers**, with the way to reproduce them on a copy of a database.
3. **Gates per commit:** black, isort, flake8, mypy, the tests the commit touches, and a secrets
   scan.

### Reproducing the measurement

1. Copy the database while its server is stopped, and point every database URL at the copy. Keep a
   second copy to compare with.
2. Apply the branch in both repositories and install the extension that supplies evidence.
3. Count organisation entities, and how many are their own canonical:

   ```sql
   SELECT count(*),
          count(*) FILTER (WHERE canonical_id IS NULL OR canonical_id = entity_id)
   FROM corpus.entities
   WHERE natural_id LIKE 'org:%';
   ```

4. Record the decisions the run is to use, in the product's own store.
5. Make the first build (the explicit command once it exists; the measured run used the identity
   refresh step with the probe's automatic rule), then run the identity step again. The second run
   must report its inputs unchanged.
6. Run the count, read `identity_builds`, check that `job_leases` is empty and that each keep-apart
   pair still has two canonical ids.
7. Record further decisions and repeat steps 5 and 6.

The counts depend on the database snapshot, the evidence and the decisions, so another corpus gives
other numbers.

### Test coverage

- **I2, built** (`tests/unit/podcast_scraper/identity/test_evidence.py`):
  `test_nothing_supplied_is_nothing_collected`, `test_a_valid_document_is_taken_whole`,
  `test_the_order_of_lists_and_extensions_changes_neither_document_nor_hash`,
  `test_an_invalid_group_is_dropped_and_reported_and_the_rest_stays`,
  `test_a_reviewed_keep_apart_drops_any_group_holding_both_ids_whole`,
  `test_a_declared_keep_apart_drops_an_unreviewed_group`,
  `test_a_reviewed_accept_drops_a_declared_keep_apart_which_then_drops_nothing`,
  `test_an_accept_a_reviewed_reject_dropped_does_not_drop_a_declared_keep_apart`,
  `test_an_unknown_top_level_key_is_dropped_and_named_and_the_rest_is_taken`,
  `test_a_document_that_cannot_be_read_is_refused_whole`,
  `test_a_hook_that_raises_stops_with_the_extension_named`,
  `test_an_entry_point_that_does_not_load_is_named`.
- **I1:** on rows with entity nodes and no build rows, the command publishes build 1 and no other path
  does; a retired build alone still refuses; a refused row alone does not block.
- **I2, I3:** the two no-change cases; each invalid input is dropped and reported under its extension
  while the build proceeds; an unmeasured alias does not join; order of lists and extensions changes
  neither hash nor keys; the stored document replays to the same plan; a served canonical keeps its id
  and a two-served join or served split is held; `evidence_lost` for an uninstalled and an empty hook,
  and the withdrawal command; a broken entry point fails with the extension named; the files import
  does not call the hook.
- **I4:** a test type writes an identifier once; a second claimant keeps its own claim; two ids
  sharing one identifier join; `apart` still wins; served canonicals are kept; a build with no
  claims writes what the base wrote.
- **I5:** precision and recall on the labelled set.
- **I6:** a person's decision beats a reviewed list; a stored reject survives two builds; removing a
  decision reverts it.
- **W1 to W5:** a test extension type appears in artifacts, filters, library and coverage; one search
  row per entity; the ledger routes return merges, rejects and held items.
- **G1:** a type at 0.25 counts 0.25; old and new replayed on one frozen snapshot.
- **J1:** with the jobs API off, a queued job is reported as having no one to run it.

## Rollout and Monitoring

**Rollout plan.** All of it is in batch 5, on branches named `ext/batch-5-seams` in this repository
and in the build's, based on the batch 5 branches, pushed without pull requests, for the platform's
session to fold into the batch's single pull request per repository. Each item is reviewed as it
lands:

1. **The identity core:** the explicit first-build command (I1) first; then I2
   ([#2847](https://github.com/chipi/podcast_scraper/issues/2847)) and I3; then I4
   ([#2848](https://github.com/chipi/podcast_scraper/issues/2848), the schema of persisted identifiers
   reviewed by the platform's database owner first) with its identifier join, I5 with its labelled
   sample, and I6. The measurement on a corpus with a published build comes before the core is
   accepted.
2. **Studio:** W1 ([#2849](https://github.com/chipi/podcast_scraper/issues/2849)) and W2
   ([#2850](https://github.com/chipi/podcast_scraper/issues/2850)), W3
   ([#2851](https://github.com/chipi/podcast_scraper/issues/2851); it needs canonical ids from I1 to
   I3 only, not persisted identifiers), W4
   ([#2852](https://github.com/chipi/podcast_scraper/issues/2852)), W5
   ([#2853](https://github.com/chipi/podcast_scraper/issues/2853)).
3. **Grouping and jobs:** G1, J1 ([#2854](https://github.com/chipi/podcast_scraper/issues/2854)), G2.

Each lands as small reviewable commits with its gates and a short note per push.

**Production.** This RFC covers the code, not a production run. Anything that would rewrite rows on a
production corpus, a first identity build included, is a separate, gated migration on the platform's
side, under the corpus change method.

**Monitoring:** builds refused and why; canonical ids moved, items held and evidence dropped per
build and extension; new evidence joins.

**Success criteria:**

1. One organisation the product knows, and a person accepted, is one entity on every surface, after
   a new ingest too.
2. No merge a reviewer rejects.
3. An extension's items are listed, filtered and counted in Studio.

## Compatibility

**For a product that supplies nothing**, per item:

| Item | Byte-identical? | Why |
| --- | --- | --- |
| I1 first-build command | Yes | Nothing changes unless an operator runs it |
| I2, I3 evidence path | Yes; tested over a fixture corpus, not on a copy of a real one | No hook, or an empty one, adds no input and no decision |
| I7 held items | Yes while a build holds nothing; a build that holds items is built once more, to give them ids | An id is added to each item |
| `evidence_lost` | Yes | It can only fire on a corpus whose earlier build used evidence |
| I4 shared-identifier join | Yes on a corpus with no claims; **No** otherwise | Identifiers any type states can join |
| I5 legal-form rule | **No** | A new rule for every corpus |
| I6 operator decisions | Yes, while none is stored | To be built so that an empty store adds no input |
| W1 catalogue | **No** wherever a type other than podcasts declares it; with none, the same responses (compared over a fixture corpus of podcasts and news) | Lists and caps change |
| W2 type lists | Yes while no extension type is held (compared over the same corpus) | The new health field and the new content types appear only with one |
| W3 search rows by canonical entity | **No** | Podcast search results change |
| W4 coverage per type | Yes on a corpus of podcasts and news; **No** with another type held | Every held type is counted, news included, and the all-clear changes |
| W5 ledger view | **No**: additive | New routes and a view |
| G1 type weights with the pair minimum | **No** | The minimum changes formation |
| G2 growing corpus | Depends on the decision | |
| J1 queued-job warning | **No** | A warning or note appears |

**For a product that supplies evidence**, removing or emptying it refuses the build with
`evidence_lost` until it is withdrawn by command.

The open core gains for I2 one optional field, two helper functions, one error type and the module
`identity/evidence.py`.

## Relationship to Other RFCs

[RFC-139](RFC-139-every-entity-every-source.md) sets one identity build over every source type. This
RFC gives that build an input for what a product knows, within ADR-187's review rule.
[RFC-141](RFC-141-non-text-content-types.md) adds items with no text, whose identity comes only from
what the type knows, so it depends on the same feeder.

## Benefits

1. The graph holds what a product knows, so the product stops matching names at read time.
2. Every join states where it came from and can be withdrawn.
3. An operator can see and check an extension's content.

## Migration Path

Existing corpora keep their published builds. A corpus with a published build and an extension
installed gets valid evidence applied by the next rows build, with served ids kept; one with no build
needs the first-build command. The evidence table (section 7) and I4's claims table are corpus
migrations; I6 may need one, which the database owner decides.

## Open Questions

For confirmation, the platform's early leanings:

1. **Precedence:** a person's decision, then committed lists, then extension evidence.
2. **The first build is an explicit command**, never a side effect of serving.
3. **Catalogued-ness is declared on the content type**, not inferred. A flag on `ContentType`, or a
   small spec with the card kind, default caps and digest choice?

Open:

4. **The ADR-187 amendment** of section 2, and what precision and recall a product's alias rule must
   show.
5. **Do identifiers belong on persons?** KG 3.0 keeps them on organisations only.
6. **A partial loss of evidence** is not detected by `evidence_lost`. Should a large drop refuse?
7. **Should the hook receive the identifiers** the items state? It receives ids and labels, and no
   identifiers until this is decided.

Answered in review, and recorded above: a clash only claims show is dropped and reported, never a
refusal; every scheme holds one value per organisation, and a value two clusters claim is written to
neither; a written identifier row names its build; a keep-apart against a served join is held and
reported; the shape of persisted identifiers under the unique constraint (the claims table, I4),
where the evidence document is stored and that no basis value is added (sections 5 and 7), and that
a withdrawal which would split a served cluster is held (section 6).

## References

- **Related RFCs:** [RFC-139](RFC-139-every-entity-every-source.md),
  [RFC-141](RFC-141-non-text-content-types.md)
- **Source code:** `src/podcast_scraper/extensions.py` (`Extension`, `load_extensions`),
  `content_types.py` (`ContentType.kg_extend`, `join_scope`), `db/schema.py` (`identity_changes`,
  `entity_identifiers`), `server/catalog_cache.py` (`CATALOG_TYPE`), `search/corpus_search.py`
  (`dedupe_kg_surface_rows`)
- **Issues:** [#2847](https://github.com/chipi/podcast_scraper/issues/2847) to
  [#2854](https://github.com/chipi/podcast_scraper/issues/2854)
- **Base:** `public/b5-public` at `b0997d2d5`. The identity, catalogue and search statements were
  checked there; the Studio web files were not re-read.
