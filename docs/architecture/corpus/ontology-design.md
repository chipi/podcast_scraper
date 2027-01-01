# Ontology design: the domain ontology, the knowledge base and inference

**Status:** proposed design, draft 5 of 2026-12-31. It was reviewed by two independent readers and walked by hand
on eight cases from six domains; [what the walk showed](#the-core-walked-on-eight-cases) and
[what is not settled](#not-settled) say where it stands. It is the frame for
[RFC-148](../../rfc/RFC-148-typed-things-and-stored-links.md) to
[RFC-152](../../rfc/RFC-152-one-thing-from-many-sources.md), which were written before it and use older words;
[what is built today](#what-is-built-today-and-what-differs) says where the code differs.

The [corpus ontology](ontology-v3.md) describes **content**: sources, items, and who and what an item names. This
page describes **the world that content is about**, and how the two meet.

## Purpose

The platform reads documents and keeps who and what they are about. It cannot answer "what does this have to do
with that" when the relationship is stated in neither document.

| | Without a domain ontology | With one |
| --- | --- | --- |
| Meaning | each source and each document uses its own words | every source is mapped to one set of defined terms |
| An entity | a label in one document | one instance of a defined type, with identity criteria and a permanent id |
| A relationship | has nowhere to live | an assertion with its source, its validity and its evidence |
| A new event | found by keyword, if the words match | the rules say which entities it may affect |
| "Why do you say so" | no answer | every derived statement shows the assertions and the rule behind it |
| What is not known | invisible | each vertical states what it covers and what it lacks |

## The parts

An ontology is a formal, explicit specification of how a domain is understood: its types, the relationships that
can hold between them, the constraints and the rules. It contains no particulars. Particulars are stated in its terms.

| Part | What it is | Relation to the ontology | Changes |
| --- | --- | --- | --- |
| **Ontology** | entity types, relationship types (each with the types at its ends), attributes, constraints, rules | it is the specification | by a reviewed version |
| **Knowledge base** | entities, and assertions about them | entities are **instances of** its types; assertions are made **in its terms** and are checked against its constraints | with every release of a catalogue and every accepted document |
| **Content** | documents: news, podcasts, reports | **annotated with** mentions that refer to entities | every day |
| **Inference** | derived statements | obtained by **applying its rules** to accepted assertions; each carries its derivation | computed, and kept when shown |
| **Decisions** | a person's word: these two are the same; this assertion is wrong; this event happened | recorded with who and why; they override nothing silently | when a person decides |

**The knowledge base is the one name** for the stored entities and assertions. An assertion is one source saying
one thing; sources can be wrong and can disagree, so the knowledge base holds what is **stated**, not what is true.
A **fact** is an accepted claim: one that an authoritative source asserts, that no stronger source denies, and that
no person decided wrong. "Ground truth" stays what it already is in this repository: the labels a test is scored
against.

The constraints are checks that reject (as SHACL shapes do), not axioms that infer: an assertion with the wrong
types at its ends is refused, never used to conclude a type.

```mermaid
flowchart TB
  O["ONTOLOGY<br/>entity types, relationship types, constraints, rules"]
  M["SOURCE MAPPINGS<br/>each source's own schema, read in the ontology's terms"]
  K["KNOWLEDGE BASE<br/>entities and assertions; a fact is an accepted claim"]
  C["CONTENT<br/>documents, annotated with mentions"]
  D["DECISIONS<br/>a person's word, with who and why"]
  I["INFERENCE<br/>derived statements, each with its derivation"]
  O -- "types and constraints for" --> K
  O -- "target of" --> M
  M -- "authoritative sources assert" --> K
  C -- "mentions refer to" --> K
  D -- "accept, reject, join" --> K
  O -- "rules" --> I
  K -- "facts" --> I
```

## What the ontology is used for

1. **Fusion.** Sources with different schemas (a STIX bundle, a CSV of vulnerabilities, a company's report) are
   mapped to the same types, so their statements can be combined.
2. **Identity.** Each type states when two records denote the same entity.
3. **Validation.** An assertion that breaks a constraint is refused: the wrong types at its ends, no evidence, or
   a source that has no authority for that relationship type.
4. **Reasoning.** Rules derive what no source states.
5. **Guided reading.** A relationship type and the types at its ends say what to ask of a document: a closed
   question between two known entities.
6. **Query and navigation.** Search, the graph and the detail pages are generated from the registered types.
7. **Explanation.** A derived statement is shown with its assertions and its rule.
8. **Coverage.** A vertical's inventory says what it holds and what it lacks.

## Vocabulary

| Term | Meaning | Example |
| --- | --- | --- |
| **Vertical** | a bounded domain with its own ontology module and an inventory | cybersecurity; sea freight |
| **Entity type** | a class of entities: definition, what it is not, attributes, identity criteria. Rigid: an entity never changes its type | Product; Vulnerability |
| **Role** | what an entity is in a relationship, not what it is | supplier, asset, victim, threat actor |
| **Relationship type** | a directed relation with the types at its ends, its inverse reading, and its qualifiers | Product *has condition* Vulnerability |
| **Constraint** | what an assertion must satisfy to be stored | *provides* runs from an Agent |
| **Rule** | a declared, named derivation over relationship types | "exposure" |
| **Entity** | an instance of an entity type, with a permanent id. Either an **individual** or a **kind** | the Suez Canal (individual); ocean freight (kind) |
| **Claim** | subject, relationship type and object; or entity, attribute and value | CVE-2020-10148 is a condition of SolarWinds Orion |
| **Assertion** | one source stating or denying one claim, with qualifiers, evidence and status | CISA's list, release 2026.12.30, states it |
| **Fact** | an accepted claim | see above |
| **Evidence** | what supports an assertion: a record of a dataset release, or a quote at its place in a document | a row of CISA's file; a sentence of a yearly report |
| **Source mapping** | the declared reading of one source's schema in the ontology's terms, with a version | STIX `course-of-action` → Mitigation |
| **Authority** | the declared ground on which a source may assert a relationship type | see [Authority](#authority-who-may-assert-what) |
| **Content source** | a source of documents. It asserts only what its own metadata says of the document | news, podcasts, a third party's report |
| **Mention** | an annotation by the platform: this document refers to this entity, at this place. It can be wrong and asserts nothing about the world | a report names Cobalt Strike |
| **Derived statement** | the result of a rule, with its derivation and its strength. Never stored as an assertion | this organisation is potentially affected |
| **Competency question** | a question a vertical must answer, with an expected answer on a fixture; its scope and its test | "Who depends on what this event affected?" |

Retired words, and what replaces them in code, tables, Studio and the RFCs: thing → entity; kind (of thing) → entity
type; link → relationship; statement, stated fact → assertion; proof → evidence; origin → authority; pack → vertical.
"Kind" now means only an entity that is a category (below).

## The core ontology

Verticals extend a small core. A type enters the core only when two verticals need it, when its definition holds
without either of them, when it has identity criteria, and when it is not a role.

### Core entity types

| Core type | Definition | Examples from the verticals walked |
| --- | --- | --- |
| **Agent** | a person, organisation or group that can act | Company; Regulator; a threat group; a bank |
| **Offering** | a product or service that an agent provides to others | a software product; ocean freight; claims processing; a marketed medicine |
| **Site** | a facility or piece of infrastructure at a place | a port; a canal; a plant; a data centre |
| **Material** | a substance or commodity | a drug substance; crude oil; a class of semiconductors |
| **Place** | a geographic area | a country; a region |
| **Event** | something that happens, with a time | an attack; an exploitation; a blockage; an earthquake; a rule being issued |
| **Condition** | a standing state of something that can harm it or what depends on it, with a period | a vulnerability; a shortage; a restriction in force |
| **Procedure** | a general way of doing something | an attack technique; a mitigation; rerouting |
| **Information** | a document or a dataset | an advisory; a report; a filing |

Two decisions that the types rest on:

- **Individuals and kinds.** A catalogue's concept is an entity that is a kind: a product line, a technique, a
  commodity, "ocean freight". "This organisation depends on SolarWinds Orion" means on some installation of that
  product. Kinds are linked by *kind of*, individuals to their kind by *instance of*. An assertion about a kind
  needs the qualifiers that pick the individuals out, such as a version range.
- **Roles are derived.** Nothing is stored as an Asset, a Supplier or a Victim. A port is a Site whether or not
  anybody depends on it; it is an asset of whoever does.

### Core relationship types

| Relationship type | From → to | Qualifiers | Note |
| --- | --- | --- | --- |
| *instance of* | individual → kind | | |
| *kind of* | kind → kind | | the only specialisation; a sub-technique is a kind of its technique |
| *part of* | same core type | | a component, never a specialisation |
| *located in* | Site, Agent, Event → Place | | |
| *controls* | Agent → Agent | since, until, share | ownership or control; a unit and its company |
| *provides* | Agent → Offering, Material | | makes, sells or runs it |
| *operates* | Agent → Site | since, until | |
| *depends on* | Agent, Offering, Site → Agent, Offering, Site, Material, Place | since, until, version, substitutable, how much, how strongly stated | never asserted as transitive |
| *has condition* | Offering, Site, Material, Agent, Place → Condition | since, until, version range | |
| *affects* | Event → Agent, Offering, Site, Material, Place | when | |
| *causes* | Event → Event, Condition | | an event behind another, or behind a condition |
| *attributed to* | Event, Agent → Agent | how strongly | who is said to be behind it; an attribution, not a cause. Also a group to the actor behind it |
| *uses* | Event, Agent, Offering, Procedure → Offering, Procedure | | what it was done with; also what a piece of malware does, as catalogues state it |
| *counters* | Procedure, Offering → Condition, Procedure, Offering, Event | | |
| *about* | Information → any | | what a document or dataset covers |
| *issued by* | Information → Agent | | whose document it is |

A vertical's relationship type **may** be declared as a sub-type of a core one; then the core rules read it. One
that has no core parent is read only by the vertical's own rules.

### The core rule: exposure

*An Event affects an entity, or realises a Condition that the entity has. Whoever depends on that entity is
potentially affected.* It is a recursive derivation into a separate relationship, **potentially affects**, and
never into *affects*:

```text
exposed(X, E, direct)   :- affects(E, X).
exposed(X, E, direct)   :- has_condition(X, C), realises(E, C).
exposed(A, E, step(L))  :- depends_on(A, X), exposed(X, E, L), holds_at(depends_on, time(E)).
```

What makes it implementable:

- **Time.** Every premise must hold at the time of the event. A premise with no stated validity still counts, and
  the result is marked undated. A dependence stated in a report of one year and an event of another are joined only
  if nothing says the dependence ended, and the gap is shown.
- **Versions.** Where a condition or an event names versions, a dependence on another version is excluded; on an
  unknown version it counts and is marked.
- **Denial.** An authoritative denial ("not affected") blocks the path. A disputed premise still fires, marked as
  disputed.
- **Levels, not numbers.** Each path has a level: *direct*; *dependent*, one step of *depends on*; and weaker named
  levels when the path goes through *provides* (the dependence names only the provider, so it may be another
  offering), through *kind of* (only the kind is named), through a dependence marked substitutable, or through
  *located in* (same place only). A path's level is its weakest step. Several paths give the strongest of them,
  never a sum: the sources are not independent.
- **Limits.** A depth limit, a cycle guard, and a cap on hubs: a path through an entity that very many depend on,
  or through a whole country, is the weakest level and is not listed by default.
- **Identity on the path.** Where two records are taken as one entity, that join is a step of the derivation, shown
  with its reason.

A second, simpler core rule covers structure: **what mentions a part is context for the whole** (*controls*, *part
of*), shown as such and never merged.

## Assertions and facts

The claim is kept apart from each source's statement of it, as Wikidata keeps a statement's value apart from its
references and rank.

| Part | Content |
| --- | --- |
| **Claim** | subject, relationship type, object; or entity, attribute, value. With its key qualifiers, such as a version range |
| **Assertion** | one source and one claim: **polarity** (states or denies), **rank** (preferred, normal, deprecated), how strongly the source says it (its own words, kept), and the qualifiers of the relationship type |
| **Two times** | *valid*: when it holds in the world. *Recorded*: when the platform held it. "As of a day" names which one is asked |
| **Evidence** | one or more: dataset, release and record; or document, quote and place ([the evidence contract](ontology-v3.md)) |
| **How it came** | the mapping or reading method and its version, the ontology version, and who or what accepted it |
| **Why it ended** | *retracted* (it was an error), *superseded* (a newer statement replaced it), *expired* (its validity ended), *dropped* (no longer in a feed that keeps only the latest) |
| **Decision** | a person's "wrong" or "right" on the claim, with who and why |

Nothing is overwritten. Two sources that contradict each other are both kept; a rule reads the preferred one and
marks the result disputed. A relationship type that allows only one object at a time is declared so, which is what
makes a contradiction detectable. A relationship among more than two entities (a shipment; a restriction on goods
to a destination) is an entity with role relationships, not a claim with many qualifiers.

The tables `claims` and `assertions` already have this shape for datasets: the first is the claim, the second one
source's statement of it. The design extends them; it does not replace them.

## Authority: who may assert what

Declared for each source and each relationship type, and enforced as a constraint. Authority is a rule of
admission. It is not trust: how reliable a source is, and how credible one statement, are graded separately.

| Ground | Who | May assert | Example |
| --- | --- | --- | --- |
| **Self-report** | an organisation's own document | claims whose **subject** is that organisation or what it provides; the object may be anybody | a company's report: what it depends on; a vendor: which of its versions are not affected |
| **Designated curator** | a catalogue that a vertical names for given relationship types | what it publishes, within its scope | ATT&CK for *attributed to* and *uses*; CISA's list for known exploitation |
| **Own records** | whoever runs the platform | claims about what they care about: what they run, whom they buy from, what the organisations they follow are known to use. A short list of their own, not a catalogue | an asset list; a software bill of materials; a watchlist |
| **Attestation** | a named person, citing evidence | a claim no catalogue holds, as *reported* until confirmed | "the canal is blocked", from the authority's notice |
| none | news, podcasts, a third party's report | nothing about the world; only what their own metadata says of the document | |

Consequences:

- Most events have no catalogue. They enter by attestation or from an official source that the vertical lists; a
  result that rests on a reported event says so.
- A reader that derives a relationship (a group's name found in a report's title) is not the publisher stating it.
  Such an assertion names the reader as its method and is not a curator's statement.
- Whose document a document is (its subject) is set by the transport, from the source's own metadata, never by a
  model.
- Cases this does not settle: a parent speaking for a subsidiary; a statement naming a customer; two curators that
  disagree on an attribution (both kept, ranked by the vertical); a compromised source.

## Entities, content and identity

- **An entity can exist because content names it.** People, organisations and topics come from documents and are
  entities with one id and one page, whatever names them
  ([ADR-185](../../adr/ADR-185-an-entity-is-source-agnostic.md)). Only assertions about the world need an
  authoritative source; existence does not.
- **A topic is what a document is about.** It stays a first-class entity and is not an untyped stand-in for a
  domain entity. An `Object` named in a text may turn out to be a typed entity, by identity.
- **Identity criteria are stated per type:**

| Type | The same when |
| --- | --- |
| Vulnerability | the same CVE number |
| Technique, threat group, software | the same number of the catalogue that numbers them; else a reviewed decision |
| Product | the same publisher identifier (CPE, package URL); a vendor and product name is a candidate only |
| Organisation | the same registered identifier (LEI, a registry number, a domain); else a reviewed decision |
| Port, country | UN/LOCODE; ISO 3166 |

- **Same, close, related are three things.** Only *same* joins; a close match is shown as a suggestion.
- **Who stores it.** Two catalogues' records of one entity are joined by the rules of
  [RFC-152](../../rfc/RFC-152-one-thing-from-many-sources.md): a shared identifier, the main name for the types
  that declare it, or a person's word. The outcome is stored (`entity_same`), with the reason for each join, and
  replaced as a whole whenever the catalogues are refreshed; a person's word (`entity_same_decisions`) is kept
  with who gave it and can be taken back. Every reader applies it: one search result, one node, the
  relationships of every member. The one identity build
  ([ADR-186](../../adr/ADR-186-cross-corpus-identity-is-one-build.md)) joins the corpus's own entities; whether it
  also takes these over is not settled.
- **A name that any catalogue uses twice joins nothing.** Where one catalogue has two entries called Medusa,
  the name names more than one thing somewhere: it does not say that two other catalogues' Medusa are one.
  Such pairs are proposed.
- **What is only proposed can be checked by reading.** Two entries that share another name, or an ambiguous
  one, are proposed and not joined. `knowledge same check` puts each such pair to the language model of the
  configured provider, through the platform's own `summarize`, and keeps the answer (`entity_same_checks`):
  `same`, `apart` or `cannot_tell`, with a reason, the model, and a hash of everything it read. The same
  question is not asked twice; a changed description is asked again.
- **The rule it is given is the module's.** What makes two entries of a kind one entity for a reader is
  declared with the kind (`same_by_reading`); kinds compared as one kind state one rule. A kind that
  states none is never checked. What each catalogue says is put in the words the module declares for
  each property. The question itself names no vertical.
- **A `same` is evidence, behind the limits.** It joins a pair only when the set it makes still has no
  two entries of one catalogue and no two different numbers. The answers are taken together: those that
  would make one set are tried as that set, and when it breaks a limit, or holds two entries that the
  checker itself called apart, none of them is taken. So answers that cannot all be right join nothing. A
  refused pair stays proposed and takes nothing apart. A pair that no answer could join is not asked.
- **It never breaks a join**, and a person's decision stands above it.
- **Only entries that describe themselves are asked.** Where one of the two states no text, the answer
  is `cannot_tell` without asking: the model answers `same` to a bare name.
- **No join rests on an old answer.** A kept answer stands only for the question it answered: the same
  texts, the same rule, the same model and the same version of the question. When any of these has changed,
  or the rules no longer propose the pair, the answer is taken away before anything is asked.
- **A reply that is not the answer asked for is counted**, and never taken as an answer.
- **Measured, 2027-01-01, on the development data** (security vertical, the DGX's Qwen3-30B): 127 pairs
  asked, 114 called the same. Of the proposed pairs that two Claude models had labelled alike, 80 were
  joined and none of them was two things; 29 more got a `same` that the limits refused, and 4 that are one
  thing were called apart. In an earlier trial, on pairs where a join would have put two entries of one
  catalogue into a set, 16 of 42 `same` were wrong: those are never asked. The labels are models' and not
  a person's.
- **A module says which pairs it knows.** What reading settled once is data of the module (`known_pairs`):
  two ids, `same` or `apart`, and why. `apart` is read as a person's decision is; `same` as a checker's is,
  behind the limits. A person's decision on the pair stands above it.
- **An entity that a text names** is not joined to a catalogue's by a rule. It is offered the catalogue's
  entity of the same name and a fitting type, as a suggestion that nothing stores.
- **A join can be undone.** Assertions stay on the source's own id; the joined view is recomputed.

## How an assertion comes to exist

```mermaid
flowchart LR
  S["A source publishes<br/>a record or a document"] --> A{"Has it authority for<br/>this relationship type?"}
  A -- no --> X["No assertion.<br/>At most a mention."]
  A -- yes --> M["Its mapping, or the reading,<br/>states a claim in the ontology's terms"]
  M --> V{"Constraints hold?<br/>types, identity, evidence"}
  V -- no --> R["Refused and counted"]
  V -- yes --> F["An assertion; accepted,<br/>it makes a fact"]
```

**From a catalogue:** the mapping reads each record; nobody accepts, the publisher stands for it. The mapping has a
version, stored with each release, so that a change of the mapping is not taken for a change by the publisher.

**From the installation's own records:** the same path, with no model. An asset list or a software bill of
materials (CycloneDX, SPDX) is a dataset like any other, and it is the first source of *depends on*.

**From an authoritative document,** in this order, each step measured on its own:

1. **Subject.** Whose document it is, from the transport.
2. **Candidates.** Which known entities the document names. This is identity, not reading: by an identifier or a
   reviewed name. It is the step that failed when it was left to a model, and it bounds how much can be read.
3. **The closed question,** for each candidate and each relationship type the source has authority for: "what is X
   to this organisation, by these words?" The answers include *not stated*, *denied*, *planned*, *in the past* and
   *the other way round*, and only the one answer makes a claim.
4. **The quote is checked by code:** word for word, at its place.
5. **Acceptance.** A person accepts each one until that relationship type, from that source type, by that method
   version, has passed a bar that was set before the run (RFC-149: 80 of 100 right, at most 2 of 100 wrong joins).
   After that it is accepted by the method, a sample is still read by a person, and falling below the bar returns
   it to a person. Every assertion records which of the two accepted it, so that a faulty method's assertions can
   be withdrawn as a set.

An open "find the facts in this text" is not a step and is not used: measured on a local model it was right 3
times in 10. The closed question was right 23 times in 26 on yearly reports, which is too few to count as passing.

## How the knowledge base starts and grows

**It starts** with the core ontology, each covered vertical's module, the source mappings, and the catalogues
loaded through them, before any document is read. Which verticals an installation runs is a setting.

**It is never complete, and is not meant to be.** A vertical is entered with its module and its sources, and each
one entered adds types, sources and assertions. Nobody loads the world: an installation holds the verticals it
covers and, of dependence, what its user cares about.

**It grows** by a new release of a catalogue; by the installation's own records; by an accepted assertion from an
authoritative document; by an attestation; and by a person's decision. Content adds mentions and entities that
only content names. It adds no assertion about the world.

**The ontology grows** by a reviewed version of a module: a type, a relationship type or a rule, each justified by a
competency question. The version is loaded into the database, which keeps every version whole
([where the ontology lives](#where-the-ontology-lives)). Every assertion carries the ontology and mapping versions
it was made under. A replaced type
is deprecated with what replaces it, its name is never used again, and a migration writes new assertions without
editing old ones.

## From knowledge to action: a user's own records

The knowledge base says what happened and what it bears on. It becomes useful to a person when it is held against
what is theirs. That is the source of *depends on* for whoever runs the platform, and the reason the exposure rule
exists.

**What a user records.** A short description of their own world, in the ontology's terms:

| A person | A company | In the ontology |
| --- | --- | --- |
| the computers and phones they use, with operating system and version | a CMDB or a software bill of materials, with versions | *depends on* an Offering, with a version |
| where they live, a second home | sites, plants, offices | *located in* a Place, or *operates* a Site at a point |
| their email addresses and accounts | domains, tenants, accounts | an identifier of an Agent, held at an Offering |
| the services and suppliers they rely on | vendors and providers | *depends on* an Agent or an Offering |

**How it turns into an answer.**

```mermaid
flowchart LR
  P["RECORD<br/>what is mine"] --> R["RESOLVE<br/>each record to a known entity,<br/>by an identifier"]
  R --> W["WATCH<br/>the exposure rule, at each<br/>new release and event"]
  W --> A["TELL<br/>what happened, why it concerns me,<br/>how sure, what to do"]
  A --> D["DECIDE<br/>done, not affected,<br/>not mine"]
  D --> W
```

1. **Record.** Typed in, or imported from a file. Authority: own records.
2. **Resolve.** Each record is matched to an entity of the knowledge base by an identifier: a product and version
   to its publisher's identifier, an address to a point, an account to the service that holds it. What cannot be
   matched is listed as not watched; it is never matched by a guess.
3. **Watch.** At every release and every new event, the exposure rule runs against the records: an exploited
   vulnerability of a product in the recorded version; an earthquake or a storm within reach of a recorded point;
   a breach of a service that holds a recorded account.
4. **Tell.** Each result says what happened, the path that makes it the user's concern, its level, and what its
   sources say to do (the fixed version, the mitigation, the authority's advice), with every source.
5. **Decide.** The user closes it: done, not affected, or not mine. A "not affected" is the user's own denial and
   blocks that path from then on.

**What it requires that is not held today.**

| For | Needed |
| --- | --- |
| software | the affected versions of a vulnerability and the publisher's product identifiers, from the vulnerability records |
| places | an event's own area: a point with a reach, or a warning's outline; places finer than a country |
| accounts | a source of known breaches, asked in a way that does not give the address away |
| all of it | the records are the most private data the platform holds: they stay in the installation, are shown to their owner only, and are never sent to an outside service or model |

## The core, walked on eight cases

Each case was written out by hand: the question, the entities, each assertion with its source and the ground of its
authority, and the path of the rule.

| Case | Domain | Holds | What it needed of the core |
| --- | --- | --- | --- |
| A canal is blocked; who ships through it | sea freight | yes, at the weakest level | dependence on a kind ("ocean freight"); *substitutable*; an attested event; a reference assertion that no dataset states ("this lane passes the canal") |
| A vulnerability is exploited; who runs the product | cybersecurity | yes | Vulnerability as a Condition; version as a key qualifier; the publisher's product identifier |
| A vendor is attacked; who depends on it | cybersecurity | yes | *depends on* and *affects* ending in an Agent; *provides* and *kind of* as weaker levels |
| A medicine is in shortage; who needs it | medicine | yes | a shortage as a Condition with a period |
| Exports of some goods to a country are restricted; who is hit | trade rules | **no** | a restriction concerns goods **and** a destination: a chain through either alone over-reaches. It is an entity with role relationships, and the vertical declares its own rule with both premises |
| A drought or an earthquake strikes; what lies there | natural disasters | weakly | *located in*, *operates*; the hub cap; places finer than a country |
| A bank fails; who holds deposits there | finance | yes | *depends on* between Agents; "how much" as a qualifier |
| An item names a unit; whose unit is it | company structure | yes, by the second rule | *controls*, with dates |

Three findings:

- **The core rule serves six of the eight.** One needs a rule of its own, and one is of little use until places are
  finer. The rule is a chain; a vertical whose question joins two premises declares its own.
- **The same assertions are missing everywhere:** who depends on what. No public catalogue states it in any domain
  walked. It comes from an organisation's own report or from the installation's own records.
- **Most events have no catalogue,** so attestation is not an edge case.

## A worked example from the cybersecurity vertical

Read from a development database on 2026-12-31, loaded from the public sources of the
[guide](../../guides/PUBLIC_KNOWLEDGE_SOURCES.md). Two separate stories that share a product name are kept apart on
purpose: the campaign trojanised Orion's updates; CVE-2020-10148 is another fault of the same product, used to
install other malware. Nothing in the data joins them, and nothing should.

**Story 1: a campaign (reference assertions by a designated curator)**

| Claim | Source and release |
| --- | --- |
| SolarWinds Compromise (Event) *attributed to* APT29 (Agent) | MITRE ATT&CK, 20.2 |
| SolarWinds Compromise *uses* 83 techniques and software | MITRE ATT&CK, 20.2 |
| Mitigations *counter* those techniques | MITRE ATT&CK, 20.2 |

ATT&CK says in prose that the campaign went through Orion's updates. It states no relationship to a product, so
the knowledge base holds none.

**Story 2: an exploited vulnerability**

| Claim | Source and release |
| --- | --- |
| SolarWinds Orion (Offering, a kind) *has condition* CVE-2020-10148 | CISA known exploited vulnerabilities, 2026.12.30. The versions are in the CVE record and are not read today |
| its exploitation is known (Event), listed on 2021-11-03 | the same; the day is when it was listed, not when it began |

**Identity**

| Entity | Stated by | Same because |
| --- | --- | --- |
| APT29 | ATT&CK (`G0016`) and MISP (synonym `G0016`) | the shared number. ATT&CK's entry is an intrusion set, a cluster of activity; the agent behind it is a separate notion that this mapping does not yet keep apart |
| Cobalt Strike | ATT&CK (`S0154`) and Malpedia (`win.cobalt_strike`) | one main name in each catalogue (RFC-152, rule 4): a stored join, by name |
| SolarWinds Orion | CISA's list, under a key made of its vendor and product words | no publisher identifier yet |

**A mention.** A threat analysis names Cobalt Strike. The platform annotates that the analysis refers to it. Nothing
about Cobalt Strike follows.

**Derived, by a declared rule**

- **Exposure, story 2.** If the installation's records state that an organisation depends on SolarWinds Orion in an
  affected version, on a day the exploitation is known: that organisation is potentially affected, level
  *dependent*. Today the rule finds nobody: no *depends on* is loaded.

**Queries over facts, not inferences**

- **Coverage.** Which mitigations counter the most techniques seen in story 1: Privileged Account Management and
  User Account Management 21 each, Audit 16, Multi-factor Authentication 15. A count of coverage, not a statement
  that they would have stopped it.
- **Shared tools.** Other groups that use Cobalt Strike. The tool is very widely used, so this says little, and it
  is never read as attribution.

**Inventory of the vertical**

| Competency question | Today |
| --- | --- |
| What does this exploited vulnerability bear on? | answered from CISA's lists; versions not read |
| Who is said to be behind this campaign, and what did it use? | answered from ATT&CK, CISA's advisories, MISP |
| What counters its techniques? | answered as a coverage query |
| Where is it documented? | answered from Malpedia and ORKL |
| What did this campaign go through? | not answered: stated in prose only |
| Who depends on what was affected? | not answered: no *depends on* is loaded |

"Answered" means that data is held. Whether an answer is complete is measured only against a fixture with expected
answers, which does not exist yet.

## How the knowledge graph of an item fits

Each item's `kg.json` ([KG 3.0](ontology-v3.md)) is the content part, and nothing in it changes.

| In the item's graph | In this design |
| --- | --- |
| `Source`, `ContentItem` | the document and where it is from. They are not rows of the entity table, and are joined to a catalogue's record of the same document by its address |
| `Person`, `Organization`, `Topic` | entities that content names, each with one id |
| `Object` | an entity that content names; it may be found to be a typed entity, by identity |
| the edge `MENTIONS` | a mention |
| `PUBLISHED_BY`, and other fields the transport reads from the source's own metadata | what a content source is authoritative for |
| who took part, as a model worked it out | an annotation |
| insights, quotes, summaries, themes and storylines | what a document says and what is made of it: content, never an assertion about the world |

## What it asks of sources and content types

| Declared | For | Exists today |
| --- | --- | --- |
| publisher, licence and terms, credit | showing where a statement is from | yes |
| release and date | the two times | yes for datasets; item times for content |
| **mapping**, with a version | fusion; telling a mapping change from a publisher's | data in the database, one per reader, with a version that each release records beside the reader's. The three readers of STIX and the codes of GDACS and Malpedia read their mapping; the other readers name their types in code and are held to the list their mapping declares |
| **authority**: the ground, and the relationship types | whether a source yields assertions or mentions | no |
| **scope**: what it covers and leaves out | the vertical's inventory | in the guide's text only |
| **subject**, for a document | self-report | no |

A source that declares no authority is a content source.

## Alignment with existing standards

The design reuses identifiers and vocabularies and does not invent them. An export in a standard form comes later.

| Area | Aligned with |
| --- | --- |
| Cybersecurity types and relationships | STIX 2.1; MITRE ATT&CK; D3FEND for countermeasures |
| Products and versions | CPE; package URL |
| "Affected" and "not affected" | CSAF and VEX |
| What an installation runs | CycloneDX; SPDX |
| Organisations; places; goods | LEI; ISO 3166, UN/LOCODE; HS commodity codes |
| Provenance | W3C PROV-O: release or document, mapping or reading, publisher |
| Hierarchies and matches between catalogues | SKOS (exact and close match) |

## Where the ontology lives

The ontology is data in the database. No program file declares a type.

| Part | Where | What it holds |
| --- | --- | --- |
| a **module** | `ontology_modules` | its name, version and title: the core, the platform's own types, one per vertical |
| every loaded **version** | `ontology_versions` | the module whole, as it was loaded, by whom and when |
| the **core** | `ontology_core_types`, `ontology_core_relationships` | the nine core entity types, with which of them can harm; the sixteen core relationship types, with the core types at their ends and the end that harms |
| **entity types** and **relationship types** | `ontology_entity_types`, `ontology_relationship_types` | every field of a type's definition, and the core type or core parent it extends |
| **competency questions** | `ontology_questions` | each question a module must answer, with the test that proves it or what is missing |
| **known pairs** | `ontology_known_pairs` | the pairs of entities a module knows to be one or two, by their ids, with why |
| **looks** | `ontology_looks` | how the entities of a type are drawn: a colour, a shape, a size and an icon, whose file is held here; and the looks by what an id begins with |
| **properties** | `ontology_properties` | what a source may say of an entity or of a relationship of a type: the property's name, the words for it, the kind of its value and a definition |

The platform reads these tables: the registry that every load, read and rule asks is built from them. Code holds
the shape of a declaration, the checks it must pass, and what follows from the core. Which entity types can harm,
and which relationship types lead from what harms to what it bears on, are worked out from the core's two flags; a
module cannot state them.

An empty installation is filled from the modules the package ships, as YAML files a person can read and review:
the core and the platform's own types (`src/podcast_scraper/ontology/`), and for each installed vertical the
file its module brings (`src/podcast_scraper/modules/<module>/ontology.yaml`). A vertical's module brings its
mappings and its sources the same way. Filling happens before every command that writes reference knowledge, or
by `podcast_scraper knowledge ontology fill`. After that the database is the installation's own:

- `knowledge ontology show` lists the modules it holds.
- `knowledge ontology load <file> --by <who>` puts one module in, in place of the version there was. An
  installation loads a vertical of its own this way; an installed extension brings its module as a file.
- `knowledge ontology remove <module>` takes one out. A shipped module comes back with the next fill.
- A version is whole numbers with dots between (`2`, `"1.10"`). A person's changed module carries a new
  version, and the same text again writes nothing. Every text that was loaded is kept.
- A change is checked as a whole. A module that does not hold together with the others is refused, and so is
  one that takes away a type which a dataset states something of today. A fill that changes several modules
  puts them in together.
- What a person loaded is theirs. A new build never replaces it, whatever version it ships, and a fill says
  which it kept. `knowledge ontology reset <module>` gives a module back to the build.
- An ontology must also hold every type that a mapping maps to: a module that takes one away is refused until
  the mapping no longer names it.
- Each release of a dataset records the version of every module it was read under
  (`core/1 platform/1 event/1 security/1`), and every loaded version is kept.

**Properties.** A type is explained in full only with what a source may say of it. A module declares the
properties of its own types in its ontology file (`properties:`), each with the type it is of, the words for
it and the kind of its value (text, day, number, yes or no, list, link, links; and point, proof, ranges and
groups, each shown in a way of its own). `security.*` declares one for every type of the module. The core
declares eighteen that any type may carry and that the platform itself reads, each with what it is used for:
`number` and `aliases` are how search finds an entity, `where` is how the map places an event, `versions` is what
a finding compares an asset's version with. The platform's code reads no other property by name, and a test
holds it to that. A property may also say what the platform reads it as: `role: event_day` marks a day that an
event of the type is dated by ("listed on"), so that no page names a module's property to date its events.

Surfaces read these declarations and keep no list of their own. The details of an entity show every declared
property that has a value, and so do the details of a relationship. An event's page has one part for everything
else that is stated of the event: each relationship that its other parts do not read, in the type's own words,
with its properties and its sources. So a type that extends no core relationship, such as the security
module's *exploits*, is on the page with no word of it in the page's code.

A property that a source states and no type declares is kept in the database and shown nowhere. A load counts
such properties by type and name (`undeclared`), and so it counts values that are not of their property's kind,
such as a word where a day is declared (`unfit`). `knowledge assess` lists both against the ontology as it is
now. So a publisher's new field is seen and declared, and never stops an update.

**Looks.** How a type is drawn is declared with the type too (`looks:`): a colour, a border, a shape, a size
and an icon. The icon is a file beside the module's file (a PNG or an SVG of at most 256 KB, with its licence
in the same folder); it is read into the module, so the database holds it and a module's hash covers it. An
icon says its form: complete in itself, lines that a surface draws in white on the type's colour, or a
drawing that is laid on a disc. A look may also be for the entities whose id begins with a given text,
whatever their type: a source has types of its own, finer than ours, and its publisher has an icon for each
(an entity read from STIX shows the icon OASIS has for its STIX type). `GET /api/knowledge/types` gives the
looks, and `GET /api/knowledge/icons/<id>` the file of an icon by the hash of its content. Studio keeps no
table of looks and no folder of icons; a type that declares no look gets a spare colour and shows its letter.

What holds for a look:

- **An icon is a file, never text in the module.** The platform reads the file, works out its media type
  and its hash, and refuses a module that writes `icon_data`, `icon_media` or `icon_sha` itself. Whatever
  way a module reaches the registry, an icon that is not a PNG or an SVG of the allowed weight, named by the
  hash of its own content, is refused: the platform gives icons out under the stored media type and name.
- **A look by the beginning of an id is for a catalogue's own entities.** The beginning starts with
  `object:<catalogue>:`, so a module cannot redraw a person, a topic or any other node of the graph. Such a
  look is an icon, and may say a shape; the colour and the size are the type's.
- **A size is from 1 to 200.** `icon_disc` is the middle of a drawing laid on a disc, and is said only for
  that form.
- **Only a drawing (SVG) is shown as lines or on a disc.** Lines are drawn for a box of 24 by 24, as Tabler's
  are. A drawing laid on a disc is square, begins at 0, and is made of `path` elements.
- **An icon says whose it is** (`icon_credit`): the maker and the licence. Studio says it in the details of
  an entity that shows the icon, which is what a licence such as CC BY-SA asks for where a picture is shown.

**How a process reads it.** A process reads the ontology again every 30 seconds, so a running server sees a
loaded module after at most that long. A command that writes names the ontology it checked against, and
everything it calls reads that one. A database that is there and cannot be read does not swap an installation's
ontology for the shipped one: what was read last is kept, and the fault is logged. A process with no database,
such as a unit test or a docs build, reads the shipped modules.

### The list of sources

The list of sources is data in the same way (`knowledge_sources`): where each dataset is fetched from, which
reader reads it, its ground of authority, the relationship types it may assert, what it covers and lacks, and what
its publisher allows. An installation is filled from the shipped list and from a file of its own; a person adds,
changes, enables and disables sources by command, and a fill leaves a person's word as it is. Every change is
logged with who made it. A key is never stored: a header names the variable that holds it. The
[guide to the sources](../../guides/PUBLIC_KNOWLEDGE_SOURCES.md) has the commands.

### The mappings

A **source mapping** is data too (`knowledge_mappings`, one per reader). It says what a source's own words are in
the ontology's terms:

| In a mapping | Example, from the mapping `stix` |
| --- | --- |
| a source's kind of object → an entity type | `course-of-action` → `security.mitigation` |
| a relationship word → a relationship type | `subtechnique-of` → `kind_of` |
| a field that refers to another object → a relationship type | `object_refs` → `security.covers` |
| a source's name for a numbering → an identifier scheme | `mitre-ics-attack` → `mitre-attack` |
| a code of the source → the word that stands for it | GDACS `EQ` → Earthquake |
| what an unknown relationship word is stored as | `security.related_to`, with the word kept |
| every type the reader may state at all | `states` |

The reader is code: it knows the file format. What the file's words mean is the mapping. A reader that states a
type its mapping does not declare is refused before anything is loaded, so a mapping is the whole truth about what
a source can put into the knowledge base. A mapping has a version, every loaded version is kept, and each release
records the reader's version and the mapping's (`1+2`). An installation loads a mapping of its own, or its own
version of a shipped one, by `knowledge mappings load`: a STIX feed with object types of its own is read so from
the next file on, with no change of code. A load replaces the whole mapping; what a person loaded is theirs and
no build replaces it. A mapping that maps to a type the ontology does not hold, or to one that no dataset may
state, is refused. The reader and the check of what it stated read one and the same mappings, those of the
database that is written to.

### The rule, the reference lists and the settings

What else the platform reads is data in the same way:

| What | Where | What it holds |
| --- | --- | --- |
| the **rule** *exposure* | `ontology_rules`, declared in the module `core` | what it derives, the words it is said in ("potentially affects"), how many steps it follows, and its levels, the most direct first, each with the core relationship it follows |
| **reference lists** | `knowledge_reference` | `countries` (codes, and the names publishers write them by), `country-outlines`, `expected-security` (what the vertical is expected to answer) |
| **settings** | `knowledge_settings` | values a person may change, such as how many kilometres from a recorded place an event still counts as near |

Of the rule, a module says the order of its levels, which core relationship each follows, and the words a derived
statement is told in. The code knows the rule, its three levels and its one step by name, and a module that
declares another rule, another level or more steps is refused: nothing would work it out. A list is loaded whole,
with a version, and is checked against its form: a name that is written for two countries, or an outline that is
no ring of points, is refused. A setting is checked against its kind and its bounds when it is set.

For all of them what a person loaded or set is theirs: a fill leaves it, and a `reset` gives it back to the
build. One exception: where a new build narrows a setting's bounds past a person's value, the value goes back to
the default. Every text that was loaded under a version is kept, with who loaded it and when. A person picks a
new number for a changed text; the build's own fill is never refused over a number, since that would stop every
write.

**What stays code,** by its nature: the readers, which know a file format; the functions that query; the check
that a rule's level exists; and the kind and bounds of a setting.

## Documenting the ontology

Generated from the registry, the one definition that code, prompts, database and documents read: a page for the
core; a page for each vertical with its types (definition, what each is not, identity criteria, two examples), its
rules, its competency questions with their fixtures, its sources with mapping, authority and scope, and its
inventory; and a machine-readable export of the same.

The pages are [the cybersecurity vertical](verticals/security.md) and
[the world-events vocabulary](verticals/event.md). Each is written by `podcast_scraper knowledge describe <module>`
from the module, and a test fails when the page and the shipped module differ. Its inventory is counted on
a loaded platform and kept beside it. A page for the core, and the machine-readable export, are not built.

Four things are measured, each against its own labelled set: whether a mapping reads a source faithfully; whether
identity joins are right; whether document reading is right; and whether a rule finds those it should and no
others.

## What it means for search and the graph

**Search.** An entity is one result with its type, found by any of its names and identifiers across sources.
Results can be filtered by entity type and vertical, and asked as of a day. Content is also reached through the
entities it mentions, marked as reached by a relationship and not by the words.

**Graph.** Every node has a type. An edge shows what it is: a fact with its source, a mention, or a derived
statement with its path. A path between two nodes reads as an explanation, each step naming its source, and a
step that rests on an identity join or a disputed assertion says so.

## What is built today, and what differs

| This design | Built today |
| --- | --- |
| the names of this page | in code, tables, the API and Studio. RFC-148 to RFC-152 still say thing, kind and link |
| a registry of types with definitions | built, and read from the database: the ontology is data, loaded by module and version. A replaced type is not marked as deprecated yet, and the rule *exposure* is still code. Each entity type names its core type and whether its entities are kinds; each relationship type may name its core parent, and a declaration that the core does not allow is refused. A stated relationship is checked against the core when it is loaded, also where its type declares no ends: "kind of" only between two kinds of one core type. A module has a version; a type has no attributes yet; 5 of 22 relationship types take any type at either end, by their meaning |
| core relationship types | built as data, in the module `core`: the readers of events go by the core parent, never by a vertical's name. Qualifiers are not declared yet |
| core entity types; Condition; individuals and kinds | built as data, in the module `core`: a vulnerability and a shortage are conditions, malware and tools are offerings, a sub-technique is a kind of its technique. Roles are not derived yet, and an export rule is still read as affecting goods and countries separately |
| claims and assertions with releases and supersession | built for datasets. No polarity, rank or reason for ending; an undo deletes rows |
| assertions from documents, in the same store | not built. The separate table of statements a model found in talk, and its page, were removed |
| declared mapping version, authority, scope and subject | built for datasets, and the list of sources is data in the database: a source states its ground of authority and the relationship types it may assert, what it covers and leaves out, and each release records the mapping's and the ontology's version. A relationship that a reader works out says so. The subject of a document is not built |
| one entity across sources | built for catalogues: the rules' outcome and people's decisions are stored, and search, the graph and the rule over events read a joined set as one entity. A text's entity is offered a catalogue's by name, as a suggestion |
| a mention that refers to a catalogue's entity | not stored: a check refuses an item's row that points at one. An event's page lists the served items whose text names an entity of the page, by the exact name and a fitting type, and says that it is by the name alone |
| the exposure rule with levels, time and limits | one step of dependence over stored relationships, at the levels dependent, provider and kind. Each answer carries its path, and every step the datasets and releases that state it; joined entities are read as one. Who is behind an event, what counters its methods, who provides what it affects and where it is documented are plain queries with their sources. An event can be read as its catalogues stood on a past day, by the releases of that day; which records are one entity is stored only as it is now, and is read so for any day, through the record that existed then. The graph shows the catalogues as they are now only. No validity period on a relationship, no versions, no denial, no chains |
| the installation's own records | not built |
| attestation; decisions on assertions | not built |
| competency questions with fixtures; an inventory for each vertical | built: cybersecurity declares six questions, four proven on a fixture and two that say what is missing; the world-events vocabulary declares five, three proven and two open. Twenty-two expected answers on real cybersecurity entities are checked by `knowledge expect` on a loaded platform; the world-events sources change by the day and have no such list. Each page with its inventory is generated |
| the model is asked through the platform's providers | nothing in this part asks a model today |
| verticals chosen by a setting | no: three vocabularies are always loaded |

## Not settled

- How a parent's report speaks for a subsidiary, and how two disagreeing curators are ranked.
- Whether derived statements are stored per event or only snapshotted when shown.
- Whether the one identity build (ADR-186) takes over the joins of catalogued entities, which are stored here.
- One installation is one tenant: assertions from own records have no owner or audience of their own.

## Sources

- T. Gruber, "A translation approach to portable ontology specifications" (1993): an ontology as an explicit
  specification of a conceptualisation.
- Description logic's schema level and assertion level: <https://en.wikipedia.org/wiki/Abox>
- M. Grüninger and M. Fox, "Methodology for the design and evaluation of ontologies" (1995), and the TOVE method:
  <https://eil.mie.utoronto.ca/theory/enterprise-modelling/entmethod>
- C. M. Keet and Z. Khan, "Discerning and characterising types of competency questions for ontologies":
  <https://arxiv.org/abs/2412.13688>
- Basic Formal Ontology, ISO/IEC 21838-2, and the Common Core Ontologies: <https://arxiv.org/abs/2404.17758>
- The Wikibase data model (statements, qualifiers, references, ranks):
  <https://www.mediawiki.org/wiki/Wikibase/DataModel/Primer>
- W3C SHACL, constraints as validation: <https://www.w3.org/TR/shacl/>
- W3C PROV-O, the provenance ontology: <https://www.w3.org/TR/prov-o/>
- W3C SKOS, concept schemes and matches: <https://www.w3.org/TR/skos-reference/>
- Palantir Foundry, the Ontology's core concepts: <https://www.palantir.com/docs/foundry/ontology/core-concepts>
- MITRE D3FEND, a knowledge graph of countermeasures: <https://d3fend.mitre.org/about>
- OASIS STIX 2.1: <https://docs.oasis-open.org/cti/stix/v2.1/os/stix-v2.1-os.html>
- MITRE ATT&CK, campaign C0024: <https://attack.mitre.org/campaigns/C0024/>
- CERT/CC on CVE-2020-10148: <https://kb.cert.org/vuls/id/843464>
- OpenVEX, statements of "affected" and "not affected": <https://github.com/openvex/spec>
