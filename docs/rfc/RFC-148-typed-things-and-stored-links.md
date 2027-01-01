# RFC-148: Typed things and stored links

- **Status**: Implemented. Closed by [ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md), which records its decisions (operator, 2027-01-01); ADR-191 itself is Proposed.
- **Date**: 2026-12-29
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator (author of RFC-141; decides the changes to accepted decisions);
  database (tables, grants, the migration and its downgrade); public (the code)
- **Related ADRs**:
  - [ADR-101](../adr/ADR-101-drop-legacy-kg-gi-shape.md),
    [ADR-104](../adr/ADR-104-enrichment-layer-boundary-vs-kg-direct.md),
    [ADR-156](../adr/ADR-156-topics-come-only-from-the-extractor.md),
    [ADR-181](../adr/ADR-181-a-content-types-own-fields.md),
    [ADR-183](../adr/ADR-183-the-graph-api.md),
    [ADR-184](../adr/ADR-184-the-corpus-schema-and-its-histories.md),
    [ADR-185](../adr/ADR-185-an-entity-is-source-agnostic.md),
    [ADR-186](../adr/ADR-186-cross-corpus-identity-is-one-build.md),
    [ADR-187](../adr/ADR-187-joins-across-scopes-are-reviewed.md),
    [ADR-190](../adr/ADR-190-a-content-type-declares-its-documents.md)
- **Related RFCs**:
  - [RFC-141](RFC-141-non-text-content-types.md): the dataset registry this RFC builds and extends
  - [RFC-146](RFC-146-identity-from-several-feeders.md): identifiers and reviewed joins
  - [RFC-139](RFC-139-every-entity-every-source.md): one entity model
  - [RFC-149](RFC-149-knowledge-packs-and-answer-keys.md): which links are collected, from where, and how
    they are measured

## Abstract

- **What:** a registry in which the platform and its modules declare types of things and links; tables
  that store a link between two things; and, on every statement of a link, where it comes from.
- **Why:** the graph can say who and what a document is about. It cannot keep "A depends on B", so no
  question that needs a link between two things can be asked.
- **How:** types are declared in code, as content types are. One row holds a link; a separate row holds
  each statement of it, in a table per origin. A corpus that declares nothing behaves as today.

> **Changed on 2026-12-31 (ADR-191, decision 3).** Types are no longer declared in code. The ontology is data in
> the database, loaded by module and version; section 1 below describes the shape of a declaration and its
> checks, which stay. See
> [where the ontology lives](../architecture/corpus/ontology-design.md#where-the-ontology-lives).

**Built so far,** on this branch only: the registry, and the reference side: datasets, releases, their
things, numbers and links (`corpus_0048`, seven of the nine tables), a reader of STIX 2.1 and of CISA's
list of exploited vulnerabilities, and a view of them on Studio's graph. The database owner has
reviewed the migration once and it was changed for it; it is not accepted yet. A thing a dataset states is
stored as an `object`; `base` and `attributes` of section 1 come with the item side. **Not built:** everything that comes from an item
(`link_quotes`, `link_decisions`, KG 3.1, a kind stated by an item), links to organisations, the sweep,
reads of a past day, and links in the graph engine's own slices: Studio reads them through
`db/knowledge.py`.

This RFC is the ground only. It does not extract typed things from text, read STIX, match names or
infer anything. Each of those gets its own RFC and builds on this one.

## What is built, and what is not (2026-12-31)

**Built:** the registry of kinds and link types, with what the platform's own readers need to know of them (an
event, a document, a link's role, a part and its whole); the dataset tables with releases, the loss guard, the undo
and the show gate with its log; `load_release` and the daily refresh; the fence that keeps a dataset's things out of
every reader of items; the search, the neighbourhood and the page of stated facts.

**Not built:** links from an item's text as section 5 describes them (`write_item_links`, `link_quotes`,
`link_decisions` and the sweep). A first attempt to keep what a text says
([RFC-150](RFC-150-facts-from-texts.md)) was withdrawn. Also not built: the removal of a dataset for good,
the declared attributes of section 1, and inferred links.

**Differs from the text below:**

- The first release can be undone. The dataset is then left with none, nothing of it is read, and a load starts it
  again: a reader's fault at the first load must have a way back. Until then the dataset is not in the list of
  datasets, and what an operator said of showing it stands, so the corrected load is shown at once. Another
  dataset's links to its things are closed at that dataset's next load, which the loss guard may refuse, and come
  back when both are loaded again.
- A thing whose `props` are over the limit loses its longest texts until it fits, counted; one held before does not
  vanish because it grew. A link over the limit, a thing without a label and a row that is not in its file's form are
  left out and counted, and the rest of the release is loaded. A file of which most rows are not in its form is
  refused.
- A load is refused for an id that a row no dataset states holds **and an item names**. One that only another
  dataset's link holds, as after an undo, is taken up again.
- What drops out of a feed of the latest takes its public numbers and its links along.

## Terms

- **Thing:** an entity: a row of `entities`.
- **Kind:** the registered type of a thing, for example `event`. Finer than `entities.type`, which stays
  `person`, `org`, `topic` or `object`.
- **Link:** a typed, directed relation from one thing to another.
- **Statement:** one source saying that a link holds. A link has one or more.
- **Origin:** what kind of source a statement is: `extracted`, `reference` or `inferred`.
- **Release:** one published state of a dataset, as loaded.

## Problem statement

1. **Everything that is not a person or an organisation is a topic or an object.** The database accepts
   four entity types (`_ENTITY_TYPES`, `db/schema.py`), and `kg.v3.schema.json` six node types. A route,
   an event and a rule cannot be told apart.
2. **A link between two things is not stored.** An item's file can carry `RELATED_TO` or `PUBLISHED_BY`;
   the importer counts them as `unstored` (`db/importers/corpus_kg.py`). The bulk import prints the
   count. The pipeline's writer discards it (`db/corpus_writer.py`, the `import_kg` call).
3. **Nothing says where a link comes from.**

**Use cases.** Each was walked by hand on real documents before this design.

| | Case | What must be stored |
| --- | --- | --- |
| 1 | A carmaker's annual report says a shortage of semiconductors can stop its production; a chip factory burns | an extracted link, with its quote; a reference link from the factory to what it makes |
| 2 | A terminal operator says it depends on a named pipeline; the pipeline is attacked | two extracted links to one thing |
| 3 | A catalogue of attack techniques is loaded, then its next release | tens of thousands of reference links, with release and licence, and what the new release dropped |
| 4 | An item names only a unit; the unit belongs to a company | a reference link; the two are never merged |
| 5 | A corpus of podcasts that declares nothing | nothing: no row, no changed byte |

## What real catalogues show

Counted on 2026-12-29 on MITRE ATT&CK's public STIX 2.1 files. They shape several decisions below.

| Finding | Numbers | What follows |
| --- | --- | --- |
| Names do not identify things | enterprise: 51 names shared by more than one live object | the id never comes from the name (§3) |
| Public numbers are reused | enterprise: 224 of 4,655 numbers are on two objects; in none of them are both live | the id comes from the permanent key; the number is an identifier of the live object only (§3) |
| Releases remove links | industrial, 18.1 to the current file: 202 of 1,373 links gone, 652 new; 16.1 to 18.1: 436 of 1,555 gone, 254 new | links have a first and an until release (§5) |
| "Modified" says little | 1,103 of the 1,171 links kept from 18.1 have a new `modified` date | compare content, not the date (§5) |
| Two datasets hold the same object | 94 things and 25 links are in both the industrial and the enterprise file | a thing and a link can be stated by several datasets (§4) |
| Hubs exist | 18 enterprise things have over 200 links, the largest 537 | the graph's cap of 200 per type will cut them, and says so (§7) |
| A truncated download looks like success | one fetch stopped at 10.6 of 55.7 MB with HTTP status 200 | a release is checked before it replaces anything (§5) |

## Goals

| # | Goal | Accepted when |
| --- | --- | --- |
| G1 | A module declares kinds of things and links | a test module's types appear in the registry; a clash or an incomplete declaration stops the load with its name |
| G2 | A link is stored once, with every statement of it | the same link from two items and one dataset is one link and three statements |
| G3 | Origins cannot be mixed | each origin has its own table with its own required columns |
| G4 | A dataset's next release is loaded without losing the last | after two releases, both states can be read; loading the same file again writes nothing |
| G5 | What may be shown is decided by the source | a link stated only by an unserved item, or a dataset not cleared for display, is not served |
| G6 | Nothing changes for a corpus that declares nothing | golden tests and a byte comparison of files, slices and responses |

## Non-goals

- **No extraction of typed things or links from text.** The tables take what a later stage writes.
- **No third party's data in the repository.** The tests use a small fixture dataset. The readers of published
  catalogues came later, with [RFC-151](RFC-151-from-an-attack-to-who-is-at-risk.md) and the
  [guide to the public sources](../guides/PUBLIC_KNOWLEDGE_SOURCES.md).
- **No matching of a name in a text to a known thing,** beyond an exact identifier. The search by name and the
  joining of things across datasets came later, with [RFC-152](RFC-152-one-thing-from-many-sources.md).
- **No inferred links.** The third origin is named so that nobody uses the other two for it. Its table
  comes with the RFC that defines rules and chains.
- **No measurements, files, places or maps:** `dataset_evidence`, `dataset_evidence_inputs` and
  `artefacts` stay with RFC-141's later phases, unchanged.
- **No change to people, organisations, topics or existing ids.**

## Constraints and assumptions

- Expand-only: the migration adds tables and one nullable column (ADR-184 decision 4).
- Only `pipeline_rw` writes corpus tables; reads use `corpus_ro`.
- An id already served never changes.
- Names of private modules and their kinds do not appear in the platform's schema or code. The security
  vocabulary (`podcast_scraper.security_knowledge`) is public and ships with the platform.
- Assumption: a reference dataset can name each of its things by a key that is stable across releases.
  A dataset that cannot is not loadable by this design.

## Design

### 1. The registry

`src/podcast_scraper/knowledge_types.py` holds two frozen dataclasses and the registry. An extension adds
its own through two new optional fields, `Extension.thing_types` and `Extension.link_types`.

```python
@dataclass(frozen=True)
class ThingType:
    name: str                     # "event"; an extension's is "<extension>.<name>"
    label: str                    # singular and plural, on screen
    plural: str
    base: str                     # entities.type it is stored under: person, org, topic, object
    definition: str               # one sentence
    is_not: str                   # the nearest thing it is confused with
    same_when: str                # how two mentions are known to be one
    origins: frozenset[str]       # which origins may state it
    attributes: Mapping[str, Attribute] = {}
    examples: tuple[str, ...] = ()          # at least two, real, with their source
    counter_examples: tuple[str, ...] = ()  # at least one

@dataclass(frozen=True)
class LinkType:
    name: str                     # "needs"
    label: str                    # "uses or needs", read from -> to
    inverse_label: str            # "is used or needed by"
    from_kinds: frozenset[str]    # kinds, or a base type for any thing under it
    to_kinds: frozenset[str]
    edge_class: str               # the ontology's class: structural, descriptive, attribution, discovery
    definition: str
    is_not: str
    origins: frozenset[str]
    attributes: Mapping[str, Attribute] = {}
    examples: tuple[str, ...] = ()
    counter_examples: tuple[str, ...] = ()
```

`Attribute` has a type (`text`, `number`, `date`, `boolean` or `enum` with its values), whether it is
required, and a one-line meaning.

**Rules, checked when the registry is built:**

- A name is lower case with underscores. An extension's name carries the extension's prefix, so two
  modules cannot clash. The platform's names have none.
- Definition, `is_not`, `same_when`, two examples and one counter-example are required.
- A link type names only kinds that exist. An unknown origin or base is refused.
- A bad declaration raises `RegistryError` naming the type, as a bad content type does today.

**The platform's own types** are declared in the same form: Person, Organization, Topic and Object as
kinds, and the stored edges of ADR-183 as link types. They describe what exists. Nothing is stored
differently because of it, and a test holds the declared list equal to the graph engine's edge list.

**The base is generic, a use case selects** (operator, 2026-12-30). The base stores what a source states,
between any kinds of things; a product chooses what it reads and narrows no definition.
[RFC-149](RFC-149-knowledge-packs-and-answer-keys.md) holds the base links, their definitions and how they are
tested. A link may end in a thing without a kind; the graph leaves such a link out by default.

**One source of truth.** The page on types in the documentation is generated from the registry, and a
test fails when it is stale. Extraction prompts take definitions from the registry when a later stage
extracts typed things.

**The database does not list types,** as it does not list document kinds (ADR-190). The writers refuse
an undeclared type, and a corpus check, `declared_types`, reports rows whose type no installed module
declares.

**When a module is uninstalled,** its rows stay. They are served with their raw type name and no
attributes, and the check reports them. Nothing is deleted because a package is missing.

### 2. A thing's kind

`entities` gains one nullable column, `kind`. NULL is every row of today. `type` keeps its four values,
its CHECK and its place in every id, so the code that reads `object` keeps working.

- **A kind is derived from statements,** so the order of imports does not decide it. An item states a kind
  on the node in its file (kept in `item_nodes`); a dataset states one in `reference_things`.
  1. A dataset's word comes first; of two datasets, the one loaded first.
  2. Else the kind that more than two thirds of the **served** items state. An item a reader may not see
     has no say.
  3. Else NULL.
- Any disagreement is reported by the `kinds_disagree` check, with each kind and who states it.
- **Who keeps the column current:** the release load and its undo, for every thing they open or close; the
  item writer, for the things of the item before and after; and whatever changes an item's `served`. A
  change of `show` and an uninstalled module change no kind.
- **A link whose end changes kind** stays stored. If its type no longer accepts that kind, it is not
  served, and the `declared_types` check reports it. An empty kind is accepted by a type that names no
  kinds, and by no other.
- **What hides a dataset's thing is not its kind.** The readers that list entities leave out a thing that a
  dataset states or ever stated; it is read through one reader, which asks the dataset's rule. A thing
  only items state is read as before, whatever its kind.
- A module's kind stores under its declared `base`, which is `object` for most.
- A kind takes no part in identity: it is in no written id and no key, and the identity build does not
  read it. Joining things that are not people, organisations or topics is left to the matching RFC.
- The column has a CHECK on its form (`event`, `security.technique`), not on a list of values. The values
  come from the installed modules, which differ between deployments, so a list in DDL would differ too:
  the reason ADR-190 rejected it for document kinds. The writers and the `declared_types` check hold the
  list. The pattern is `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)?$`.

### 3. The id of a reference thing

`object:{scheme}:{key}`, where `{key}` is the dataset's **permanent key** for the thing. For STIX it is the object's own `id`:

```text
object:stix:attack-pattern--3f886f2a-874f-4333-b794-aa6075009b1c
```

- The public number (`T1190`) is an **identifier**: a row of `reference_identifiers` (§4), scheme
  `mitre-attack`. It belongs to the live object. When a release retires the object, the row is closed.
- A text that states the number reaches the thing by that identifier. If two datasets give one number to
  two things, it reaches neither, and the case is reported.
- A text that states only a name reaches it by a reviewed join, never by looking alike (ADR-187).
- Two datasets with the same key name one thing. That is right for STIX, whose ids are global. A
  dataset with local keys uses its own provider and dataset id as the scheme.

The label is the dataset's name for the thing and may repeat.

**A dataset introduces no person, organisation or topic.** It may link an organisation the corpus already
holds, by its written id. A link that names one it does not hold yet is kept as pending, with both
written ids, and tried again by the nightly and by each load of the dataset, the same file included. A second way of
minting organisation ids would let an item bring such an id into the identity build, where its label
could join another by name. How a catalogue's vendor meets an organisation is for the matching RFC.

**A number stated by an item.** An Object node may carry `identifiers`, as an Organization node does. The
importer stores them in `entity_identifier_claims`, whose reader in the identity build takes
organisations only. The item's thing and the reference thing meet when both hold the same (`scheme`,
`value`), looked up at read time, so it does not matter which was loaded first. The reader is
`db.knowledge.neighbourhood`: from a reference thing through `reference_identifiers` to the claims of
served items, and back. It adds a `same_number` link that is never stored.

This needs three changes in the importer (`db/importers/corpus_kg.py`), which today does each for
organisations only: write the claims, drop an identifier that holds a NUL without refusing the item, and
keep `identifiers` on the node.

### 4. The tables

All in the `corpus` history, revision `corpus_0048`, the next free one (the database owner gives the number).

**`datasets`**, as RFC-141 §4 defines it, with its R12 columns from the start: `provider`, `dataset_id`,
`title`, `doi`, `landing_url`, `licence`, `licence_url`, `credit_text`, `show`, `show_basis`. Unique on
(`provider`, `dataset_id`). `show` defaults to `to_verify`; `yes` and `conditional` need a
`credit_text`. The row holds the current value.

**`dataset_show_changes`** is new, and is the log RFC-141 §4 asks for ("each write records who made it and
when").

| Column | Meaning |
| --- | --- |
| `change_id` | key |
| `provider`, `dataset_id` | the dataset, by name and not by a foreign key: the log outlives it |
| `before`, `after` | `show`, `show_basis`, `licence`, `licence_url` and `credit_text`; `before` is null for a new dataset |
| `changed_by`, `changed_at` | who and when. Who is the word of whoever ran the command, not a checked identity |

A trigger on `datasets` writes it, so a write that goes past the command is logged too, and so is the
removal of a dataset (`after` is then null). Another trigger refuses any other write to the log. Neither
stops a `TRUNCATE`: production's grants must not give one.
A load sets no licence. The operator takes on the publisher's licence by the act of showing.

**`dataset_releases`** is new:

| Column | Meaning |
| --- | --- |
| `dataset_pk`, `ordinal` | the key; `ordinal` counts the releases loaded, from 1 |
| `version` | the publisher's own version, as text |
| `released_at` | the publisher's date, null when it gives none |
| `retrieved_at` | when it was fetched |
| `source_url`, `sha256`, `size_bytes` | what was fetched |
| `state` | `current` or `superseded`; one current release per dataset, by a partial unique index |
| `counts` | things and links added, kept, changed and gone |

**`reference_things`**: what a dataset says about a thing.

| Column | Meaning |
| --- | --- |
| `entity_id` | the thing |
| `dataset_pk`, `external_key` | whose statement, under which key |
| `kind` | the kind the dataset states |
| `first_ordinal` | the first release loaded that says this |
| `until_ordinal` | the first release that no longer says it; null while it is current |
| `props` | the declared attributes, and the description |

The key is (`dataset_pk`, `external_key`, `first_ordinal`).

**Keys and limits.** Every foreign key is `RESTRICT`, so what a dataset stated is taken away only by a
command that knows the order. The two exceptions come with the item side: `link_quotes` goes with its item
by cascade, and `link_decisions` has none. A scheme holds at most 128 bytes, an identifier's value and a
thing's key 1,024.

**`reference_identifiers`**: the public identifiers a dataset gives a thing. `entity_id`, `dataset_pk`,
`scheme`, `value`, `first_ordinal`, `until_ordinal`. Among current rows, a dataset gives an identifier to
one thing, by a partial unique index; an index on (`scheme`, `value`) serves the lookup.

They are not in `entity_identifiers`, because the identity build reads every row there that no build
wrote. The rows would enter its input hash, so each release would call for a new build, and two joined
ids with different values of one scheme refuse the whole build (`identifier_clash`).

**`links`**: one row per link.

| Column | Meaning |
| --- | --- |
| `link_id` | surrogate key |
| `from_id`, `to_id` | the things, as written ids' rows, not canonical ones |
| `type` | the registered link type |

Unique on (`from_id`, `type`, `to_id`), with an index on (`to_id`, `type`). A link to itself is refused.

**`link_quotes`**: a statement of origin `extracted`. Not built. [RFC-150](RFC-150-facts-from-texts.md)
proposes to store facts from texts with their item first, and links from them later.

| Column | Meaning |
| --- | --- |
| `link_id`, `item_id`, `document_id` | the link, and the document that says it |
| `start_seq`, `start_offset`, `end_seq`, `end_offset`, `char_start`, `char_end`, `section`, `page` | the place, by the evidence contract of ADR-178, with the same checks as `evidence` |
| `text` | the quote, verbatim |
| `verdict` | `unchecked`, `supported` or `refused`: whether the quote says this link |
| `verdict_by`, `verdict_at` | the method and its version, and when; null while unchecked |
| `props` | the declared attributes of this statement |

**`link_releases`**: a statement of origin `reference`. Its columns are those of `reference_things`, with
`link_id` in place of `entity_id` and `kind`. A dataset with no key for a link uses `from|type|to`.

**When a link was true.** Both statement tables have `valid_from` and `valid_until`: of type `date`, null
unless the source states them, and in order when both are there. The dataset's reader sets them, or the
stage that reads an item, from the words of the quote. They are the source's word on the world. The releases and the item's date are our
record of who said it when. The two answer different questions (§6).

**`link_decisions`**: a named person's word on a link, in the shape of `identity_decisions`.

| Column | Meaning |
| --- | --- |
| `decision_id` | key |
| `kind` | `wrong` (never serve this link) or `right` (serve it, whatever the check of a quote said) |
| `from_id`, `type`, `to_id` | the link, by its parts, so that a decision outlives the row |
| `reviewer`, `reason`, `decided_at` | who, why, when; required |
| | `from_id` and `to_id` are written ids, as text. At most one decision on a link stands at a time |
| `withdrawn_by`, `withdrawn_at`, `withdrawn_reason` | all or none. A decision is withdrawn, never deleted |

A decision that stands wins over every later extraction and release. It is not a fourth origin: `right`
adds no source, and a link with no statement is not served. A person who knows a link that no source holds
adds it to a dataset of their own, with a version and a licence.

**A decision covers every spelling.** It is matched at read time on the canonical things at both ends, so a
"wrong" on one spelling hides the same link stated on another. Links are counted the same way: two
spellings of one link are one.

**The words of RFC-146 here:** *stated* is `extracted`, or an identifier claim; *declared* is `reference`;
*reviewed* is a decision.

**Why a table per origin.** One table with an `origin` column would need every required column to be
nullable. Here a quote cannot be stored without its place, nor a reference without its release.

**Why not `evidence`.** Its rows are an item's insight quotes, and the stage that writes insights owns
them. A link's quote in that table would depend on another writer's replacement of an item's rows.

**What is outside both.** A type that states a link from an item's metadata, with no quote, has no
extracted statement to make. It declares a dataset (its own source list, with a version and a licence)
and states a reference. Use case 4 is stored this way.

### 5. Writing

**From an item.** One function, `write_item_links(conn, item_id, links)`, in the transaction that writes
the item's graph:

1. refuse a type nobody declared, an end of the wrong kind, a missing required attribute, or a quote
   whose text is not at its place in the document; each is dropped and reported, never the whole item;
2. delete the item's `link_quotes`, then write the new ones.

A quote whose content did not change keeps its verdict; a changed one is unchecked again. A person's
decision stands either way.

**No writer deletes a link.** Two writers could meet: one finds no statement and deletes, while the other
adds one. A link with no statement is not served, so nothing is lost by waiting. A sweep, run by the
nightly and by command, deletes links with neither a statement nor a decision. It takes each row
`FOR UPDATE SKIP LOCKED` and looks again. A writer upserts the link with `ON CONFLICT DO UPDATE`, which
locks a row that exists, where `DO NOTHING` would not. The one exception is the undo of a release, which
deletes the links that release introduced and nothing else refers to, after locking them.

**From a dataset.** `load_release(conn, dataset, release)` runs under a lease per dataset, in one
transaction:

1. **Same bytes as the current release:** nothing is written.
2. **Older than the current release,** by the publisher's date: refused, unless the operator says so.
3. **Validate all of it first:** every type declared, every link's ends in the release or already in the
   corpus, every key once.
4. **Compare** with the current state by key and content, leaving out dates of modification.
5. **Guard:** if more than a third of the current things or links would go, refuse and print the counts.
   The operator can confirm. The largest real loss measured was 28%.
6. **Write:** new rows get this `ordinal` as `first_ordinal`; a gone or changed row gets it as
   `until_ordinal`, and a changed one a new row beside it. Nothing is deleted.
7. Set the release current, write its counts and bump `corpus_revision`.

A thing the publisher replaced with another keeps its row and gains a `replaced_by` link. The two are not
merged: a reader sees that one replaced the other.

**Deletion.**

| What goes | What happens |
| --- | --- |
| An item | its quotes go with it, by cascade; links left with no statement are not served, and the next sweep removes them |
| An item is withheld or not served | its quotes stay and are not served |
| A dataset is withdrawn | set `show` to `no`: nothing of it is served from the next read |
| A dataset is removed for good (not built) | an operator command deletes its statements, then reference things nobody else states; the sweep takes the links. Things an item also names stay, and get the item's label back, as after an undo |
| Two things are joined by identity | links stay on the written ids and are read under the canonical one; a link whose ends became one thing is not served |

### 6. What is served

A statement is served when its source is:

- **extracted:** the item is visible to the viewer, by the graph's one visibility rule, and the verdict
  is `supported`;
- **reference:** the dataset's `show` is `yes`, or `conditional` with the flag passed on.

A link is served when one of its statements is. A thing no item carries is served when a dataset that may
be shown states it. That is a new branch in the graph engine's `_carried`, which today answers "not
there" for a thing no visible item names.

A served link always carries its origins, and for each: the quote and its document, or the dataset,
version, date, licence and credit line.

**A quote is not served because its link is.** A stored document is not permission to show its text
(ADR-179). The quote is served only when the item's content type declares `shows_text`. Otherwise the
statement shows the item's title, publisher, date and address, and says that the text is not shown. News
is always so.

A standing `wrong` decision hides a link from every surface. A standing `right` one replaces the verdict
for its quotes, not the rules on who may see the item.

**A past day** is two questions, and each link of a chain is asked one of them:

- **Known on that day:** what a source had said by then, and we could have shown.
- **True on that day:** what we know now about that day: `valid_from` and `valid_until` cover it, whenever
  it was loaded. A statement with neither date answers "not known".

A canal is an example. That ocean freight moves through it will be loaded years after 2021. A read of what
was *known* in 2021 leaves it out. A read of what was *true* takes it in, if its source gives the dates,
and must be labelled so.

One chain can need both. A company's dependence must have been *known* by then: its report says so, and
gives no dates. The route must have been *true* then: it is loaded later, with dates. So a rule states,
for each of its links, which question it asks, and the chain shows it.

For the first question, an extracted statement counts from its item's `published_at`. A reference statement
counts from its first release's `released_at` (`retrieved_at` when there is none) until its until
release's. The columns allow both reads; the reads themselves are a later RFC.

### 7. The graph

The engine (`db/graph.py`) reads `links` as one more edge source in the same statement per step, so the
statement counts its tests assert do not change. A link's `type` is its registered name; `properties`
gains `origins`. Fan-out and budgets apply as to any edge, and `truncated` reports a cut.

By default a slice shows links only between nodes it already returns. No preset walks to a reference
thing on its own, so a loaded catalogue does not fill a graph.

### 8. The item's file

A new schema version, KG 3.1, is 3.0 plus two optional parts: `kind` and `identifiers` on an Object node,
and a top-level `links` list, each with its type, ends and quotes. The writer emits 3.1 only for an item
that has any of these, and 3.0 otherwise. The importer and the validator accept both. The export from
rows writes links back, so a file and its rows agree.

Reference data never goes into an item's file.

The pipeline's writer reports what `import_kg` could not store, as the bulk import does.

### 9. One page for facts

Decided by the operator, 2026-12-29. On screen a stated link or a stated identity is a **fact**. One page in
Studio checks and manages all of them; its look is for a UXS.

- **Each fact is one line:** from, link, to; its proof (the quote with its document and date, or the
  dataset with version and licence); what checked it, and by whom; and whether it is shown. The word says
  "this source says so", never "this is true".
- **It opens on what needs a person:** datasets at `to_verify`, quotes the check refused or was unsure of,
  kinds that disagree, pending links, names that may be one company, held joins. Each is a query over rows,
  never a line in a log.
- **What one can do:** mark wrong, confirm, undo, add with a reason, approve or hide a whole dataset. Each
  goes through the functions the commands use, asks for a reason and needs an admin.
- **A fact marked right with no source left is not shown,** and the page says why.
- **From the graph and the rail,** a fact opens there and can be marked wrong.
- **Added facts** go to one dataset per deployment, made on the first one. Its releases are the edits.

**The order proposed:** first the datasets (their data exists), then names (RFC-146 has theirs), then links
from text, when they exist.

### 10. A module's own facts

Decided by the operator, 2026-12-29: a product may show its own facts at once, and facts from outside always
wait for an operator. It amends RFC-141 §4, where every dataset waits. It holds only when all of this does:

1. The module declares the dataset as its own, with its basis and credit line. The dataset's provider is the
   module's name, so it cannot pass off another publisher's data.
2. The file ships in the module's package. A dataset fetched from an address is never a module's own.
3. The log records the module and its version as who showed it.
4. An operator's word wins and lasts: once an operator has set `show`, no later version of the module
   changes it.

### 11. Limits

Beyond a limit the writer refuses and reports; it never cuts silently.

| What | Limit | Why |
| --- | --- | --- |
| Links from one item, as offered | 1,000 | a runaway extraction |
| Links from one item, served after the check | 200 | what one document can bring to a graph |
| A quote | 1,000 characters | a quote, not a copy of the document |
| `props` of a statement | 16 KB | the largest link object measured is 8.9 KB |
| Things in a release | 100,000 | 20 times enterprise ATT&CK |
| Links in a release | 500,000 | over 20 times enterprise ATT&CK (21,993) |

They are proposals. Enterprise ATT&CK adds at most 4,882 things and 21,993 links with one statement each;
the disk size and load time are not measured and are part of the build's first step.

## Changes to accepted decisions

The operator accepted these changes on 2026-12-29. The RFC edits no ADR: each change becomes a dated note
in its document once the database owner has reviewed the schema and this RFC is accepted.

| Decision | Change |
| --- | --- |
| **RFC-141 §4**, "a dataset with no operator record keeps `show = to_verify`" | except a module's own dataset, under the four conditions of §10 |
| **RFC-141 §4** | gains the tables `dataset_releases` and `dataset_show_changes`. `dataset_evidence` and its area check stay as they are, and catalogue links never go there |
| **RFC-141 §8**, "the entity's written id comes from the place's primary name" | for a thing a dataset states, the id comes from the dataset's permanent key. Its identifiers go in `reference_identifiers`, not in `entity_identifiers`. A place in a text then joins by an identifier or a reviewed alias. RFC-141's test of an exact name (R8) changes to a reviewed one |
| **ADR-185, decision 2**, "never a kind of entity" | add: "A module may declare kinds of things and links (RFC-148). A kind belongs to the thing, not to the source that names it; every source type may name a thing of any kind." |
| **ADR-187**, "An identical written id is one entity" | kept. Add: "The written id of a thing a dataset states is its permanent key, so an equal name does not join it." |
| **ADR-101** | the accepted versions gain KG 3.1 |
| **ADR-183, decision 10** | the edge table gains "registered link types, from `links`"; decision 8's `properties` gains `origins` |

**Kept, with no change:** ADR-186 (the identity build and its keys do not know kinds); ADR-104 (a link that is walked belongs in the graph, a score does not);
ADR-156 (a typed thing is not a topic, and only the extractor makes topics); ADR-181 (no column per type
on the item table; `kind` is one column on entities for every type); ADR-190 (types are declared, not
listed in DDL).

## Migration and rollback

`corpus_0048` and the revision after it create nine tables; the first adds the nullable `entities.kind` with a partial index on it, and
backfills nothing. Grants come from the deployment's grant step.

- **Release order:** the migration; then, in a release of its own, the readers that accept KG 3.1; and only
  after that release is everywhere, a writer that emits it.
- **The first load:** no dataset is loaded in a deployment until every process that reads its corpus runs the
  code that leaves such things out.
- **Going back a release:** until the first load, the code before `corpus_0048` runs on the migrated
  database, since nothing it reads changed. After it, that code would show the labels of datasets nobody
  approved, so the way back is to the first release that leaves them out. The code before KG 3.1 refuses a 3.1 file, so once one is written the way back is to the
  release that reads it, not further.
- **Downgrade:** refuses while a dataset or a link is stored or any entity has a kind, and otherwise drops
  the tables, the log included, as `corpus_0044` to `corpus_0046` do. It is for development and rehearsal; production never
  runs one (ADR-169). ADR-184 decision 4, which says there are none, is amended by the database owner
  in a change of its own.
- **Existing tests to extend:** `test_rows_plan_stable.py` lists every time column and fails until the new
  ones are classed.
- **Undoing a bad release load:** a command makes the previous release current again: it deletes the rows
  the load opened, clears the `until_ordinal` it set and removes the release. Only the newest release can
  be undone. A thing that only that release stated and that an item also names stays, with the label the
  item gave it, or its written id when no item recorded one: the dataset's words go with its rule.
- **One load or undo at a time:** both take one advisory lock first, so two datasets that state the same
  things cannot deadlock. A change of `show` does not take it, so a dataset can be hidden at once while
  another one loads. It waits 30 seconds at most for a load or an undo of its own dataset, and says so.

Loading a dataset on a production corpus changes what is served, so it follows the
[corpus change method](../guides/CORPUS_CHANGE_METHOD.md).

**Precondition for a served corpus: a dataset's thing stands alone.** An item could name a thing by the id a
dataset gives it, and its row would then make some reader give that thing out, whatever `show` says. About
seventy places follow an entity from an item or an alias, some in private modules, so a rule in each reader
alone would miss one. The state itself is prevented instead: for what the platform's importers write,
nothing but the reference tables points at a thing a dataset states. A writer that only looks ids up can still
link to one: those are found by a check, and what reads their rows leaves the thing out.

| Way in | What stops it |
| --- | --- |
| An item writes such an id | `corpus_entities.entity_row`, which every item writer uses, refuses `object:{scheme}:{key}`. An id made from a text is `object:{slug}`, with no second colon. The loader has its own `reference_entity_row`. The item is refused whole, as for any id that is not valid |
| A statement that goes past the writers | a trigger on `entities` refuses such an id unless the transaction says that it loads a dataset. Any session can say so: it is a fence against code that does not know the rule, not a wall |
| Identity, or an operator's decision, joins it to another thing | a second trigger refuses a canonical on either side. A reviewed join between an item's thing and a dataset's is a later design, and is not made through `canonical_id` |
| A row held the id before the first load | the load is refused, and names the things and the items. There is no flag to go on. `knowledge held` lists every such id with its items, and a data migration moves the rows, from what is stored and with a dry run |
| A writer that looks an id up and links to it (groupings, assets, enrichments, quotes and speakers, private code) | not stopped, but found: the corpus check `dataset_things_stand_alone` follows every foreign key to `entities`, and the columns that hold entities without one: a chunk's speakers, a ranking's topics, an asset's owner, a decision's ids, a cluster's aliases. It does not look inside JSON, such as an enrichment's output |

**The readers that print a name leave such a thing and its aliases out as well,** in case a link got in: the
graph; labels by id, by type and for an attribution; the maps of joined ids; an item's entities, mentions and
speakers; the search index and its chunks; photos and logos; the enrichments by entity and by pair; and the
trending list. A test reads each before and after a dataset
states the thing.

- **When the graph reads datasets** (section 6), it serves such a thing if a dataset that may be shown states
  it, and only then.
- **Before this ships,** the entities with such an id are counted in production, read only. On three clones
  there were none (2026-12-30).
- **Still without a condition:** the speaker's id that a private index build stores with a quote. It is that
  module's to add.
- **Every load runs `dataset_things_stand_alone`** and is refused when it finds a row, so nobody has to
  remember it. It is one of the checks of `db check-corpus` too, which finds a link made after the load. No
  scheduled job runs those checks today.
- **Before the first load on a served corpus,** the cost of the readers' conditions is measured on a clone, with
  no dataset and with one of the size to be loaded.

## Alternatives considered

1. **Widen `entities.type` with new values.** The type is the id's prefix and is named in some 20 files
   of the code. Every one would need a rule for every new type. Rejected for `kind`.
2. **An `origin` column on one statements table.** Rejected in §4.
3. **Each module keeps its links in its own tables.** No shared read could follow a link from one module
   to another. Rejected: it is the present state.
4. **Store each release whole.** Simple, and 22,000 rows a release for one catalogue, most of them
   repeated. Rejected for ranges.
5. **Keep only the newest release.** Loses what was known on a past day, which is how a join is tested.
   Rejected.
6. **The public number as the id.** 224 numbers in one catalogue are on two objects. Rejected.
7. **Put a catalogue's links in an item's graph file.** One file of tens of thousands of edges, rewritten
   on each release, with no place for the version. Rejected.

## Testing strategy

| Goal | Test |
| --- | --- |
| G1 | `test_a_types_declaration_is_complete_or_refused`, `test_two_extensions_cannot_clash`, `test_a_modules_types_are_in_the_registry`, `test_the_shipped_vocabulary_is_accepted_and_the_tables_hold_the_same_pattern` |
| G2 | from datasets: `test_a_gone_link_is_closed_not_deleted`, `test_a_changed_thing_keeps_what_was_said_before`, `test_a_kind_follows_what_is_stated_now`. From items: not built |
| G3 | `test_the_database_refuses_a_link_to_itself_and_a_reference_without_a_release` |
| G4 | `test_every_change_of_show_is_logged_and_the_log_is_never_changed`, `test_the_same_file_twice_writes_nothing`, `test_a_truncated_release_is_refused_unless_confirmed`, `test_undo_restores_the_previous_release`, `test_a_bad_first_release_is_undone_and_the_dataset_starts_again`, `test_an_undone_thing_that_another_dataset_links_to_is_taken_up_again`, `test_a_retired_object_gives_up_its_number` |
| G5 | `test_a_dataset_nobody_cleared_serves_nothing`, `test_a_link_only_a_hidden_dataset_states_is_not_served`, `test_a_number_only_a_hidden_dataset_gives_finds_nothing`. Quotes of items: not built |
| G6 | `test_a_release_writes_no_identifier_of_the_identity_build`, and the tests of the fence in `test_db_dataset_gate.py`. Not tested: what the rows a release adds to `entities` do to an identity build's input hash; a byte comparison of item files with and without a catalogue |
| Limits | `test_a_release_is_whole_or_refused`, `test_one_thing_too_large_is_left_out_and_the_rest_is_loaded`. The limits of 100,000 things and 500,000 links have no test at the limit |

The fixture dataset is small, written for the tests, and holds each awkward case found in the real files:
a shared name, a reused number, a replaced object, an object in two datasets, a hub.

Before acceptance on real data: load enterprise ATT&CK's current file and an earlier release on the dev
engine, and record rows, size and time.

## Open questions

1. **Two thirds** as the share of items that settles a kind is a guess, to be measured on real items.
2. **The reviewed join for objects.** Reviewed lists and evidence cover people, organisations and topics
   today. A text that says "Suez Canal" needs one to reach a reference thing. It belongs to the matching
   RFC; until then only identifiers match.
3. **Is one supported quote enough** to serve a link, or should some link types need more?

## Not covered

- **Measured only on a development database** (2026-12-31: 38,497 entities, 37,881 statements of things, 72,043
  links, 157 items): the check that every load runs, 0.7 s; a search, 0.2 to 0.3 s; the list of events, 0.2 s. With
  a served corpus of production's size none of these is measured, and the check reads every table that points at an
  entity: it must be timed on a copy before the daily refresh runs there.
- **Not measured:** disk size, load time and slice speed with a catalogue loaded; how many things change
  content between two releases.
- **Not designed:** extraction and its check of a quote; the STIX reader; matching; rules, chains and
  grades; reads as of a day; what surfaces show and how; the review of a dataset's licence.
- **Not verified:** that each of the 20 or so files naming `object` is right for a thing with a kind; that the
  deployment's grant step covers the new tables, which ADR-184 states; the behaviour of a private stage
  that writes entities itself.
