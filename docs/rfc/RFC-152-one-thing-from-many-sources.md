# RFC-152: One thing from many sources

- **Status**: Implemented; the rules are built, and their outcome and people's decisions are stored and read. Closed by [ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md), which records its decisions (operator, 2027-01-01); ADR-191 itself is Proposed.
- **Date**: 2026-12-30
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the database owner (ledger, tables, migration); the operator (the automatic name rule)
- **Related ADRs**:
  [ADR-086](../adr/ADR-086-canonical-identity-layer-and-bridge-json-cross-layer-join.md) (the canonical identity layer),
  [ADR-185](../adr/ADR-185-an-entity-is-source-agnostic.md),
  [ADR-186](../adr/ADR-186-cross-corpus-identity-is-one-build.md),
  [ADR-187](../adr/ADR-187-joins-across-scopes-are-reviewed.md)
- **Related RFCs**:
  [RFC-146](RFC-146-identity-from-several-feeders.md) (identity from several feeders),
  [RFC-148](RFC-148-typed-things-and-stored-links.md) (typed things), which leaves this open,
  [RFC-151](RFC-151-from-an-attack-to-who-is-at-risk.md) (risks)

## Abstract

The same threat group, malware or report now comes from several public sources, and each keeps its own
copy. This RFC joins them into one thing by the rules the identity ledger already has: a public number
joins, a person decides, every join names its reason and can be undone, and nothing stored is rewritten.
It adds one automatic rule on names, with the measurement that ADR-187 asks for first.

## Problem

A person who opens APT28 sees the group of ATT&CK, with a dashed line to the group of MISP, whose reports
hang on that second one. A search shows both. Counts count both.

Measured on the default sources, 2026-12-30, 36,079 things:

| | Pairs in two sources |
| --- | --- |
| joined by a public number or web address | 860, of which 560 reports, 184 techniques and tactics, 83 groups, 27 weaknesses |
| groups with one main name | 132, of which 52 also have one number |
| malware with one main name | 541, of which 1 also has one number |

## Goals

1. One group, malware, weakness, technique or report is one thing in search, details, graph, counts and risks.
2. Each source's words stay apart, with its credit and licence, and hiding a source takes its words away.
3. Every join says what it rests on, and a person can undo it for good.
4. A wrong join is worse than a missing one.

**Not in here:** people, organisations and topics, which the identity build joins; joining by a model.

## What the canonical identity layer gives, and what is new

The canonical identity layer (CIL, ADR-086) gives a thing one id that every layer uses. For a person, an
organisation or a topic the id **is** the name, brought into one form: `person:sam-altman`. So two texts with one
spelling meet by themselves, and the identity build joins the other spellings, with a ledger that says why.

A thing a dataset states is the other way round. Its id is the dataset's own key, `object:stix:intrusion-set--…`, and
never its name (RFC-148, section 3). So nothing meets by itself, not even one name in two sources, and every join
must be made on purpose.

| | CIL today | Things of datasets |
| --- | --- | --- |
| The id | the name in one form | the dataset's permanent key |
| Equal names | are one by their id | are two, until a rule joins them |
| What must be prevented | two people of one name | the same, and one name for two malwares |
| Several numbers in one group | the build refuses | the joined set falls apart, and is listed |

**Kept from the CIL and its ledger:** one ledger and one published build for the corpus; no ledger, no joins; a guard is
asked about every member and not only the nearest; a person's decision before any rule; an id is never rewritten.

## Two questions, kept apart

- **Are these two records one thing?** This RFC answers it.
- **Does this word in a text mean that thing?** It does not. ATT&CK has tools called Net, Ping and Tor, and a
  company may be called Ford. That two records named Ping are one says nothing about "ping" in a report. A text
  reaches a thing by its number, or by a name that a person or a measured rule accepted for texts.

## The rules

In this order. A join is only ever between things of one kind; malware and tools count as one kind here,
because sources differ on which is which.

1. **Kept apart:** by a person, or because a source says that one is a part of the other (Andariel and Lazarus
   Group). It is between the two things, whatever they are called, and nothing below overrules it.
2. **Joined by a person.**
3. **One public number:** a CVE, an ATT&CK number, a web address of a report. This is an identifier and not a
   name (RFC-146, section 2). A number that its publisher replaced counts as the new one. A thing that claims two
   live numbers of one scheme joins by neither: its source has put two things into one, and the numbers only propose.
4. **One main name, once in each source,** for groups, malware and tools only. The names are equal when case, spaces
   and punctuation are left out. When a source has two things of that name, none is joined by it. Malware that runs
   only on phones is not joined with malware that runs on none.
5. **Anything else only proposes:** another name the thing goes by, or an editor's word that two are similar.

**Two limits hold over the whole joined set,** not only over each pair:

- it holds no two things with numbers of one scheme and none in common;
- it has at most one member of each dataset.

A pair that a person joined is that person's to judge, and the two limits pass over it; a kept-apart pair is
never passed over. A thing that several datasets state under one id counts in each of them.

A set that breaks a limit loses its joins by name first. If it still breaks one, none of it is joined and it is
listed for a person. So the outcome does not depend on the order in which pairs are looked at.

Without the limits on the set, the number rule and the name rule together make wrong things on the present data:
one entry of the MISP galaxy bears the numbers of Lazarus Group and of APT38, another those of FIN7 and of Carbanak.

## Why the main name, and not the other names

The editors of the MISP galaxy have marked pairs as the same by hand. With the pairs that share a number, that is a
judged set made by other people: 83 pairs of malware and tools, and 187 of groups.

| Rule | Joins | Confirmed | Contradicted | Not judged |
| --- | --- | --- | --- | --- |
| **malware: one main name, once in each** | 471 | 52 | 2 | 417 |
| malware: any name in common | 699 | 76 | 18 | 605 |
| **groups: one main name, once in each** | 126 | 56 | 2 | 68 |
| groups: any name in common | 232 | 97 | 18 | 117 |

The 4 contradicted joins of the chosen rule have the same name on both sides (APT30, Charming Kitten, POWERSOURCE,
Agent.BTZ): the editors tied one of the two to another thing as well.

**The joins that nobody had judged were read, both descriptions side by side:**

| | Read | One thing | Two things | Cannot be told |
| --- | --- | --- | --- | --- |
| groups, all of them | 68 | 65 | 0 | 3 |
| malware that both sources describe, all of it | 219 | 217 | 2 | 0 |

- **LokiBot** is a banking trojan for Android in one source and a password stealer for Windows in the other. The
  limit on phones in rule 4 comes from it; on all 419 joins it stops two, this one and BadPatch.
- **Pandora** is a ransomware in one source and a rootkit in the other, both for Windows. No rule here finds that: it
  is kept apart by hand.
- **Of the groups,** Saint Bear is doubtful, because one source counts Ember Bear in with it. Two have no description
  in one source.
- **"Any name"** joins DarkComet with PoisonIvy, and Lazarus Group with Moonstone Sleet.

**How sure that is:** 2 wrong in 219 allows for up to about 3% wrong (95%) among malware of this sort. The first 32
that were read held no mistake, which was no proof: it allowed for 9%.

**What the choice costs:** the rule alone finds 63% of the judged malware pairs and 30% of the judged groups. The
rest stay apart until a number or a person joins them.

**Not covered:** some 200 malware joins where a source has no description were not read. One reader read the
others, and that reader is a model. The judged set may itself lean on names.

## What is built

- `podcast_scraper.knowledge_joins`: the rules as one pure function, `plan`, from things, the pairs of a part and its
  whole, and people's decisions to what is joined, held and proposed, with the reason for each join; `changes` between
  two plans; `evidence`, the joins as entries for the identity build. Twenty-three deliberate changes to the rules each
  fail a test.
- **The rules name no kind.** Which kinds a name may join, which kinds count as one, and what sets two apart is
  declared with each kind (`joins_by_name`, `family`, `apart_where`); with nothing declared, only numbers and people
  join. A link type says that it leads from a part to its whole (`part`), and such a pair is kept apart.
- `podcast_scraper knowledge joins` reads the loaded datasets as a reader does and prints what the rules find.
  `--evidence` prints the entries. It writes nothing.

- **Stored and applied** (`podcast_scraper.db.knowledge_same`): the outcome of the rules in `entity_same`, replaced as
  a whole at the end of every refresh, each row with the reasons for its join; a person's word in
  `entity_same_decisions`, which the rules read and which can be withdrawn. Search, the graph and the lookup by number
  read a joined set as one entity, and leave out a member whose dataset is not shown.

**Not built:** nothing reads the evidence entries: this repository's own check of evidence takes organisations only.
The joins are stored here and not by the one identity build (ADR-186); who keeps them in the end is open.

On the default sources, 2026-12-31: 35,774 things; 1,376 joined sets holding 2,781 things (767 by a number alone, 564
by a name alone, 45 by both); none held; 293 proposed. It runs in about a second.

## Design

- **A step after each load** works the joins out afresh from what the sources state now, so a source that takes a
  number back also takes its join back. It is deterministic and uses no model.
- **It says what changed:** the joins that are new, gone, or rest on another reason. One that is gone or changed is
  shown to a person, because a source that renames an entry can break a join without a word.
- **A person's decision is tied to the things' permanent keys.** When a source replaces a thing by another, it follows.
  When a key is gone with nothing in its place, the decision stays and is listed as resting on nothing.
- **It states them as evidence to the identity build** (RFC-146), which writes the one ledger. This repository works the
  joins out and says why; the build decides, stores and publishes. The database owner agreed to this on 2026-12-30,
  with conditions:
  - a new scope, `object`, never mixed with `org:` ids in one entry, and every id checked against the rows as a thing
    that a dataset states (`not_a_dataset_thing`);
  - every entry names the dataset releases its ids come from, so that undoing a release withdraws its evidence;
  - an entry of the name rule names the rule's version, so that a change of the rule is new evidence;
  - the build checks both limits again for this scope. A set that breaks one is held: its members stay apart, the build
    goes on, and the set is counted in the build's summary, listed in its report and named by a `db check-corpus` line;
  - the build never moves `entities.canonical_id` of such a thing. A reader takes the members of a thing from the
    published build's `identity_members`, in one keyed read.

### The evidence entry (proposed, for the database owner's review)

One entry for each number, each name and each person's pair: a build takes back what a withdrawn entry alone held
together.

```json
{
  "scope": "object",
  "kind": "security.group",
  "ids": ["object:misp:8672…", "object:stix:intrusion-set--8f5e…"],
  "source": "identifier",
  "identifier": {"scheme": "mitre-attack", "value": "G0003"},
  "releases": {"misp/threat-actors": "3:370", "mitre/attack-enterprise": "1:20.2"},
  "why": "both go by mitre-attack:G0003"
}
```

- `source` is `identifier`, `alias` or `reviewed`, as RFC-146 has them. An `alias` entry carries `"rule":
  "reference-joins/1"` in place of `identifier`; a `reviewed` entry will carry who and when.
- `releases` names each dataset that states one of the ids, with its current release as `ordinal:version`.
- `kind` is the kind the rules compare. Malware and tools compare as one, `software`, since catalogues differ on which
  a thing is: an entry may then hold a malware and a tool. Whether that passes "one kind for each entry" is a question
  below.
- The document's `alias_rule` carries the measurement of the name rule: precision 0.96 and recall 0.30, the lower of
  groups and software on the 399 pairs judged by others or read.

On the default sources this is 1,421 entries (812 by a number, 609 by a name), some 740 kB.

- **The thing shown** is the member of the first source in the operator's list, with the other members' names as
  other names.
- **A part stays a thing of its own** with a link to its whole, and the page of the whole may show what belongs to the
  part, marked as such.
- **What is proposed comes with its words:** both descriptions, the names, and a suggested answer with its reason.
- **Readers** (`db.knowledge`, `db.exposure`) go through one function from a thing to its members, so links of all
  members show on one. Members of a hidden source are left out before anything is read of them.
- **In Studio** the details list what each source says, why they are one, and a button "not the same". The dashed line
  stays for what is only proposed.
- **An installation without the identity build** has no ledger and so no joins, as the ledger's own rule says. The sources
  still show, each thing once for each of them, with the dashed line between. Whether the platform alone should be able
  to publish joins of such things is an open question.

An earlier draft proposed tables of its own beside the ledger. ADR-186 rejected that for news, since two builds give two
answers for one thing, and the reason holds here.

## Changes to accepted decisions

| Decision | Change |
| --- | --- |
| **ADR-187**, spelling variants join only through reviewed lists | add: "Things that datasets state join by rule 4 of RFC-152, whose precision is measured there." **Decided by the operator, 2026-12-30: yes** |
| **RFC-146**, section 4, "Evidence covers organisation ids only" | add: ids of things that datasets state, one kind for each group. The database owner decides this |
| **ADR-186**, "One build keeps every join's evidence in one ledger" (it speaks of content, not of catalogues) | the joins of catalogued entities are stored by this part, in tables of its own, until the build takes the scope `object`. **Not decided** |
| **RFC-148**, section 3, "never by looking alike" | the same exception, for two things of datasets; a text that states only a name still needs a review |

## Open questions

1. **For the database owner:** the entry's shape above, and whether an entry of `software` may hold a malware and a
   tool. Answered on 2026-12-30: the evidence may carry these ids, a set that breaks a limit is held and not refused,
   and a build leaves `canonical_id` alone.
2. **When the build runs** after the sources are loaded, and what it costs with some 36,000 more ids and 1,500 joins.
3. **An installation without the build:** no joins, or a small build of this repository for these things only.
4. **Dates on names.** A group is renamed, or splits in two from a day on. The sources here give no dates for names, so
   there is nothing to store yet; a split is two things from the start.

**Decided:** rule 4 may join by itself, for groups, malware and tools (operator, 2026-12-30).

## Testing

- Each rule and each limit, with a test that fails when it is taken out (built).
- Three things joined by a number and a name, whose set breaks a limit, in every order (built).
- A hidden source: none of its things is read (built). That none of its words is seen through a joined thing waits
  for the readers of joins.
- The judged pairs as a gate: not built. The pairs are a catalogue's own data and are not in the repository; a gate
  needs them fetched at test time or a fixture written for it.
- `knowledge refresh` twice: the second changes no join. Not built as a test; `changes` between two plans is.
