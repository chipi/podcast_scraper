# Ontology design: the domain ontology, ground truth and inference

**Status:** proposed design, 2026-12-31. It is the frame for
[RFC-148](../../rfc/RFC-148-typed-things-and-stored-links.md) to
[RFC-152](../../rfc/RFC-152-one-thing-from-many-sources.md), which were written before it and use older words.
[What is built today](#what-is-built-today-and-what-differs) says where the code differs.

The [corpus ontology](ontology-v3.md) describes **content**: sources, items, and who and what an item names. This
page describes **the world that content is about**, and how the two meet.

## Purpose

The platform reads documents and keeps who and what they are about. It cannot answer "what does this have to do
with that" when the relationship is stated in neither document.

| | Without a domain ontology | With one |
| --- | --- | --- |
| Meaning | each source and each document uses its own words | every source is mapped to one set of defined terms |
| An entity | a label in one document | one instance of a defined type, with identity criteria and a permanent id |
| A topic | whatever is no person and no organisation | an instance of Product, Vulnerability, Route or Event |
| A relationship | has nowhere to live | a fact with its source, its validity and its evidence |
| A new event | found by keyword, if the words match | the rules say which entities it affects |
| "Why do you say so" | no answer | every derived statement shows the facts and the rule behind it |
| What is not known | invisible | each vertical states what it covers and what it lacks |

## The four parts

An ontology is a formal, explicit specification of how a domain is understood: its types, the relationships that
can hold between them, the constraints and the rules. It contains no particulars. Particulars are stated in its terms.

| Part | What it is | Relation to the ontology | Changes |
| --- | --- | --- | --- |
| **Ontology** | entity types, relationship types (each with the types it may hold between), attributes, constraints, rules | it is the specification | by a reviewed version |
| **Ground truth** | entities and facts | entities are **instances of** its types; facts are **assertions in** its terms and satisfy its constraints | with every release of a catalogue and every authoritative document |
| **Content** | documents: news, podcasts, reports | **annotated with** mentions that refer to entities; it asserts nothing | every day |
| **Inference** | derived statements | obtained by **applying its rules** to facts; each carries its derivation | computed when asked |

Ground truth is the one name for the set of entities and facts that authoritative sources state and have not
withdrawn, as of a day. It has two parts that differ in source and pace, not in form:

- **Reference knowledge:** lasting particulars that catalogues publish. "T1190 is a technique for the tactic
  Initial Access."
- **Situational facts:** what holds for particular actors at a time. "Organisation X uses product Y, as of its
  report of 2026."

```mermaid
flowchart TB
  O["ONTOLOGY<br/>entity types, relationship types, constraints, rules"]
  M["SOURCE MAPPINGS<br/>each source's own schema, read in the ontology's terms"]
  G["GROUND TRUTH<br/>entities and facts: reference knowledge, situational facts"]
  C["CONTENT<br/>documents, annotated with mentions"]
  I["INFERENCE<br/>derived statements, each with its derivation"]
  O -- "types and constraints for" --> G
  O -- "target of" --> M
  M -- "authoritative sources assert" --> G
  C -- "mentions refer to" --> G
  O -- "rules" --> I
  G -- "facts" --> I
```

## What the ontology is used for

1. **Fusion.** Sources with different schemas (a STIX bundle, a CSV of vulnerabilities, a company's report) are
   mapped to the same types, so their statements can be combined.
2. **Identity.** Each type states when two records denote the same entity: a shared identifier, or a reviewed
   decision ([ADR-187](../../adr/ADR-187-joins-across-scopes-are-reviewed.md)).
3. **Validation.** A fact that breaks a constraint is rejected at the door: the wrong types at its ends, no source,
   or a source that is not authoritative for that relationship type.
4. **Reasoning.** Rules derive what no source states.
5. **Guided reading.** A relationship type and the types at its ends tell a reader what to ask of a document: a
   closed question between two known entities.
6. **Query and navigation.** Search, the graph and the detail pages are generated from the registered types.
7. **Explanation.** A derived statement is shown with its facts and its rule.
8. **Coverage.** A vertical's inventory says what it holds and what it lacks.

## Vocabulary

| Term | Meaning | Example |
| --- | --- | --- |
| **Vertical** | a bounded domain with its own ontology module and an inventory | cybersecurity; sea freight |
| **Entity type** | a class of entities: definition, what it is not, attributes, identity criteria | Product; Vulnerability; Threat actor |
| **Relationship type** | a directed relation with the entity types it may hold between, and its inverse reading | Vulnerability *affects* Product |
| **Constraint** | what a fact must satisfy to be accepted | *affects* runs from an Occurrence to an Asset |
| **Rule** | a general statement over types from which new statements are derived | "what affects an asset may affect whoever depends on it" |
| **Entity** | an instance of an entity type, with a permanent id | SolarWinds Orion; CVE-2020-10148 |
| **Fact** | an assertion about entities by an authoritative source: claim, qualifiers, evidence, source, status | "CVE-2020-10148 affects SolarWinds Orion", CISA, release 2026.12.30 |
| **Evidence** | what supports a fact: a record of a dataset release, or a quote at its place in a document | a row of CISA's file; a sentence of a yearly report |
| **Source mapping** | the declared reading of one source's schema in the ontology's terms | STIX `intrusion-set` → Threat actor |
| **Authoritative source** | a source declared as allowed to assert given relationship types | a catalogue; a company's own report, about itself |
| **Content source** | a source of documents; it asserts nothing | news, podcasts, a third party's report |
| **Mention** | an annotation: this document refers to this entity, at this place | a report names Cobalt Strike |
| **Inference** | a derived statement with its derivation and its strength; never stored as a fact | attack → affected product ← depended on by an organisation |
| **Competency question** | a question a vertical must answer; its scope and its acceptance test | "Which organisations depend on what this attack affected?" |

## The core ontology

Verticals extend a small core. A type enters the core only when two verticals need it. The core follows the split
that upper ontologies make: what persists, what occurs, and information about either.

| Core type | Definition | Cybersecurity extends it with | Sea freight extends it with |
| --- | --- | --- | --- |
| **Actor** | who acts or is affected | Threat actor; Organisation | Company; Carrier |
| **Asset** | what an actor makes, uses or depends on | Product; System | Route; Commodity; Port; Canal |
| **Place** | a location | Country | Country; Region |
| **Occurrence** | what happens, with a time | Attack; exploited Vulnerability | Blockage; Storm |
| **Method** | a general way something is done | Technique; Mitigation | Shipping mode |
| **Information** | a document or dataset about the above | Advisory; Report | Filing; Report |

A vertical's relationship types are declared as sub-types of the core ones:

| Core relationship type | From → to | Cybersecurity | Sea freight |
| --- | --- | --- | --- |
| **affects** | Occurrence → Asset | Vulnerability affects Product | Blockage affects Canal |
| **depends on** | Actor or Asset → Asset | Organisation uses Product | Company depends on Route; Route passes through Canal |
| **caused by** | Occurrence → Actor or Method | Attack attributed to Threat actor; Attack uses Technique | Blockage caused by a grounding |
| **counters** | Method → Method | Mitigation counters Technique | rerouting counters a blockage |
| **part of** | same type | sub-technique of a Technique | Port in a Country |
| **about** | Information → any | Report covers Malware | Filing of a Company |

**The core rule.** An Occurrence affects an Asset; every Actor that depends on that Asset, directly or through a
chain of *depends on*, is potentially affected. The derivation is the path, and its strength falls with each step.
Both verticals run on this rule with only their sub-types differing. If they cannot, the core is wrong.

## A fact, exactly

Modelled as Wikidata models a statement, which keeps a claim, its context and its support apart.

| Part | Content |
| --- | --- |
| **Claim** | subject entity, relationship type, object entity; or entity, attribute, value |
| **Qualifiers** | valid from, valid until; how strongly it is stated |
| **Evidence** | one or more: dataset, release and record; or document, quote and place |
| **Source** | who asserts it. Several sources may assert one claim, and may contradict each other |
| **Status** | current, superseded or withdrawn, each dated |

A fact is never overwritten; contradicting sources are both kept and shown; and any question can be asked as of a
past day.

### How a fact comes to exist

A fact does not come from "a source" as such. It comes from an **authoritative source, through its mapping, past
the constraints**:

```mermaid
flowchart LR
  S["A source publishes<br/>a record or a document"] --> A{"Is the source authoritative<br/>for this relationship type?"}
  A -- no --> X["No fact.<br/>At most a mention."]
  A -- yes --> M["Its mapping reads the record<br/>in the ontology's terms"]
  M --> V{"Constraints hold?<br/>types at both ends, identity, evidence"}
  V -- no --> R["Rejected and counted"]
  V -- yes --> F["A fact: claim, qualifiers,<br/>evidence, source, status"]
```

| Step | A catalogue | An authoritative document |
| --- | --- | --- |
| What the source gives | a record: `CVE-2020-10148`, vendor `SolarWinds`, product `Orion` | a sentence: "we use SolarWinds Orion to monitor our network" |
| Mapping | columns to types: a Vulnerability, a Product, and *affects* between them | a closed question between two known entities: "what is SolarWinds Orion to this organisation, by these words?" |
| Constraints | *affects* runs from an Occurrence to an Asset; the product's key is the publisher's own | the document is the organisation's own; the answer is *depends on*; the quote stands at its place |
| Evidence | the dataset, its release, the record | the document, the quote, its place |
| Who accepts | nobody: the publisher stands for it | a person, until that relationship type from that source type has passed a measured bar |

Three things follow. A news article or a podcast never produces a fact, whatever it says. A model never writes a
fact by itself: it can only answer a closed question, and the answer passes the constraints and the acceptance
above. And a fact can always be traced to the record or the sentence it rests on.

## Authority: who may assert what

Declared for each source and each relationship type, and enforced as a constraint.

| Source | Authoritative for | Not for |
| --- | --- | --- |
| A catalogue or dataset | what its publisher states, within its scope | anything outside its scope |
| An organisation's own report | that organisation: what it makes, uses, depends on, where it operates | other organisations; forecasts |
| The installation's own records | its own assets, suppliers and decisions | anything else |
| News, podcasts, a third party's report | nothing | they yield mentions, and can point a person at an event to verify |

## How ground truth starts and grows

**Ground zero:** the core ontology, each covered vertical's module, the source mappings, and the catalogues loaded
through them. It exists before any document is read.

It then changes in three ways only:

1. **A new release of a catalogue.** Facts the publisher dropped are superseded, never deleted.
2. **An authoritative document** adds situational facts, as in the table above.
3. **A new version of the ontology:** a type, a relationship type or a rule, each justified by a competency question.

Content changes nothing in ground truth. A mention is an annotation.

## A worked example from the cybersecurity vertical

Every value below was read from a development database on 2026-12-31, loaded from the public sources of the
[guide](../../guides/PUBLIC_KNOWLEDGE_SOURCES.md).

### Ontology (the cyber module)

| Entity type | Core type | Mapped from |
| --- | --- | --- |
| Threat actor | Actor | STIX `intrusion-set`, `threat-actor`; a MISP galaxy cluster |
| Campaign | Occurrence | STIX `campaign` |
| Vulnerability | Occurrence, once it is known to be exploited | a row of CISA's list |
| Product | Asset | the vendor and product words of CISA's list |
| Malware, Tool | Method | STIX `malware`, `tool`; a Malpedia family |
| Technique, Mitigation | Method | STIX `attack-pattern`, `course-of-action` |
| Report | Information | STIX `report`; a library entry |

### Entities, and their identity across sources

| Entity | Stated by | Its id there | Same entity because |
| --- | --- | --- | --- |
| APT29 (Threat actor) | MITRE ATT&CK, release 20.2 | `intrusion-set--899ce53f…`, number `G0016` | the two share the number `G0016` |
| | MISP threat actors, release 370 | cluster `b2056ff0…`, synonym `G0016` | |
| Cobalt Strike (Malware) | MITRE ATT&CK, release 20.2 | `malware--a7881f21…`, number `S0154` | one main name, once in each catalogue ([RFC-152](../../rfc/RFC-152-one-thing-from-many-sources.md), rule 4) |
| | Malpedia, release 26928 | `win.cobalt_strike` | |
| SolarWinds Orion (Product) | CISA known exploited vulnerabilities, release 2026.12.30 | `solarwinds\|orion` | one catalogue only |

### Facts (reference knowledge)

| Claim | Source and release | Evidence |
| --- | --- | --- |
| CVE-2020-10148 *affects* SolarWinds Orion | CISA known exploited vulnerabilities, 2026.12.30 | the row, listed on 2021-11-03 |
| SolarWinds Compromise *attributed to* APT29 | MITRE ATT&CK, 20.2 | the STIX relationship |
| SolarWinds Compromise *uses* 83 techniques, malware and tools | MITRE ATT&CK, 20.2 | 83 STIX relationships |
| Mitigations *counter* those techniques | MITRE ATT&CK, 20.2 | the STIX relationships |

### A mention (content)

A threat report, "One Exploit, Many Actors: Inside the First 34 Hours of …", names Cobalt Strike. That is a mention:
the report refers to the entity Cobalt Strike. It asserts nothing about it.

### Inferences

Each is derived when asked, and shown with its path.

1. **What counters this attack?** SolarWinds Compromise *uses* Technique; Mitigation *counters* Technique. Derived:
   Privileged Account Management and User Account Management each counter 21 of its techniques, Audit 16,
   Multi-factor Authentication 15. No source states "these mitigations help against the SolarWinds Compromise".
2. **Who else works this way?** SolarWinds Compromise *uses* Cobalt Strike; other Threat actors *use* Cobalt Strike.
   Derived: actors that share a tool with this attack. A weak inference, shown as such.
3. **Who is potentially affected?** CVE-2020-10148 *affects* SolarWinds Orion; an organisation *depends on*
   SolarWinds Orion. Derived by the core rule: that organisation is potentially affected, by one step. **The second
   fact is missing today:** no public cyber catalogue asserts who depends on a product. It is a situational fact, from
   an organisation's own report or from the installation's own records.

### Inventory

| Competency question | Answered | From |
| --- | --- | --- |
| What does this exploited vulnerability affect? | yes | CISA's lists: 3,113 vulnerabilities, 1,662 products |
| Who is behind this attack, and how was it done? | yes | ATT&CK, CISA advisories, MISP: 1,403 actors, 2,193 techniques, 4,850 malware |
| What counters it? | yes, by inference | ATT&CK: 1,258 mitigations |
| Where is it documented? | yes | Malpedia, ORKL: 16,769 reports |
| Which product did this attack go through? | no | ATT&CK names no product for a campaign |
| Who depends on what it affected? | no | no catalogue asserts *depends on* |

## How the knowledge graph of an item fits

Each item's `kg.json` ([KG 3.0](ontology-v3.md)) is the **content** part. Nothing in it changes; it gains a meaning:

| In the item's graph | In this design |
| --- | --- |
| `Source`, `ContentItem` | entities of the core type Information |
| `Person`, `Organization` | mentions of Actors |
| `Object`, `Topic` | mentions that are not yet typed |
| the edge `MENTIONS` | a mention |
| `PUBLISHED_BY`, `PARTICIPATES_IN` | facts about the content itself, which the source is authoritative for |
| insights and quotes ([the GI layer](../gi/ontology.md)) | what a document says, kept as said, with its place: never a fact about the world |

An `Object` or a `Topic` becomes a typed entity only by identity: an identifier it carries, or a reviewed decision.
"Cobalt Strike" in a report is then the entity that ATT&CK and Malpedia state, and the report is reached from the
attack. One that matches nothing stays what it is, and is counted in the vertical's inventory as not yet covered.

## What it asks of sources and content types

Every source and content type declares the same few things, because the constraints read them:

| Declared | For | Exists today |
| --- | --- | --- |
| publisher, licence and terms, credit | showing where a statement is from | yes: datasets, feeds, the publisher registry |
| release and date | "as of" | yes for datasets; item times for content |
| **mapping** to entity types and relationship types | fusion | as code in each reader, not declared |
| **authority**: which relationship types it may assert, and about whom | whether it yields facts or mentions | no |
| **scope**: what it covers and what it leaves out | the vertical's inventory | in the guide's text only |
| **subject**, for a document: the entity it is the own word of | "about itself" | no |

So a catalogue reader becomes a mapping plus a declaration, and a content type gains two fields, authority and
subject. A source that declares no authority is a content source.

## Documenting and evolving the ontology

**Documentation is generated from the registry,** which is the single definition that code, prompts, database and
documents read:

- one page per vertical: its entity types and relationship types with definition, what each is not, identity
  criteria and two examples; its rules; its competency questions; its sources with mapping and authority; and its
  inventory;
- one page for the core;
- a machine-readable export of the same, for tools.

**It evolves by versions,** like a schema:

1. A change starts from a competency question that cannot be answered, or from a type that sources disagree on.
2. It is proposed with its definition, examples and counter-examples, and the facts it would add or move.
3. It enters the core only if two verticals need it; otherwise the vertical's module.
4. A version is additive where it can be. A type that is replaced is deprecated with what replaces it; its facts
   are migrated by a recorded step, and old ids keep resolving.
5. Every version runs the competency questions of every vertical before it is released.

## What it means for search and the graph

**Search**

- An entity is found by any of its names and identifiers, across sources, as one result with its type.
- Results can be filtered by entity type and vertical, and asked as of a past day.
- Content is found through the entities it mentions: a search for an attack also offers the reports that mention its
  malware, marked as reached by a relationship and not by the words.
- Untyped labels stop crowding the results: a label that resolves to an entity is that entity.

**Graph**

- Every node has a type, with its icon and shape; loose topic nodes become typed entities or stay marked as untyped.
- An edge shows what it is: a fact (solid, with its source), a mention (thin), or an inference (dashed, with its path).
- A path between two nodes is an explanation that can be read aloud: each step names its source.
- Layers can be switched: ground truth alone, content alone, or both.

## What is built today, and what differs

| This design | Built today |
| --- | --- |
| entity, entity type, relationship | called thing, kind and link in code, tables, Studio and RFC-148 to RFC-152 |
| a registry of types with definitions | built; it also holds what readers need to know of a type (an event, a document, a role) |
| the core types and core relationship types | not built: cyber types sit beside a few built-in ones |
| declared mappings, authority, scope and subject | not built: mappings are reader code; authority is not declared |
| reference knowledge with releases, supersession and licence | built |
| situational facts in the same store, with qualifiers and status | not built: a separate table holds statements read from texts |
| mentions resolved to entities by identity | by identifier only; the joining rules of RFC-152 read and report, and store nothing |
| the core rule, with its path and strength | not built: the page of events matches names as text |
| competency questions as tests; an inventory for each vertical | not built |
| "as of a past day" | stored for datasets; no reader asks it |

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
- Palantir Foundry, the Ontology's core concepts: <https://www.palantir.com/docs/foundry/ontology/core-concepts>
- MITRE D3FEND, a knowledge graph of countermeasures: <https://d3fend.mitre.org/about>
- W3C PROV-O, the provenance ontology: <https://www.w3.org/TR/prov-o/>
- OASIS STIX 2.1: <https://docs.oasis-open.org/cti/stix/v2.1/stix-v2.1.html>
- MITRE ATT&CK: <https://attack.mitre.org>
