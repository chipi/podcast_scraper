# ADR-191: Reference knowledge is datasets, read through a declared ontology; nothing in it is guessed

- **Status**: Proposed (written after the code, on the finding of an architecture audit of 2026-12-31 that
  these decisions were built without a record; the operator has not accepted it)
- **Date**: 2026-12-31
- **Authors**: Marko Dragoljevic
- **Related RFCs**: [RFC-148](../rfc/RFC-148-typed-things-and-stored-links.md),
  [RFC-149](../rfc/RFC-149-knowledge-packs-and-answer-keys.md),
  [RFC-151](../rfc/RFC-151-from-an-attack-to-who-is-at-risk.md),
  [RFC-152](../rfc/RFC-152-one-thing-from-many-sources.md); RFC-150 is withdrawn
- **Related ADRs**: [ADR-168](ADR-168-installed-extensions.md),
  [ADR-169](ADR-169-the-database-is-the-source-of-truth.md),
  [ADR-177](ADR-177-content-types-and-transports-are-seams.md),
  [ADR-183](ADR-183-the-graph-api.md),
  [ADR-186](ADR-186-cross-corpus-identity-is-one-build.md),
  [ADR-187](ADR-187-joins-across-scopes-are-reviewed.md)
- **Design**: [Ontology design](../architecture/corpus/ontology-design.md)

The number is the next free one on this branch. It is confirmed, or changed, when the branch is rebased.

## Context & Problem Statement

The platform reads podcasts and news and builds a graph of what they mention. It had no place for what is
*known*: the public catalogues of a field (attack techniques, exploited vulnerabilities, threat groups, disasters,
shortages, trade rules), which say how things relate and who stands for the statement. Without them an event in
the news is a name among names.

A first attempt let a language model read talk and propose such statements. Measured on our own material it was
right 3 times in 10, and it mixed two things that must stay apart: what a source states, and what a reader of a
text thinks it heard. That road was removed, and RFC-150 withdrawn.

The work that replaced it made nine decisions. None had an ADR.

## Decision

1. **Reference knowledge is datasets with releases.** A source is loaded as a dataset; each load is a release;
   every entity and every relationship is stated from one release until another, so that what was stated on a
   past day can be read again. Entities of datasets carry ids that only a dataset may state
   (`object:<scheme>:<key>`); an item's row may not point at one. Nine tables in the corpus schema hold this
   (`corpus_0048`).
2. **A claim is kept apart from each source's statement of it.** One claim (subject, relationship type,
   object), any number of assertions, each with its dataset and release.
3. **Every type is declared, and extends a small core.** Nine core entity types and sixteen core relationship
   types; a vocabulary's type names its core type or core parent, and a declaration or a stated relationship
   that the core does not allow is refused. Rules read the core, never a vocabulary's names.
   **The declarations are data in the database, not code.** A module (the core, the platform's own types, one
   per vertical) is a file that is loaded, with a version; the database keeps every loaded version, and the
   platform reads the ontology from it. An empty installation is filled from the modules the package ships.
4. **A source asserts only on a stated ground.** Each source declares its authority (a curator, a self-report,
   own records, an attestation) and may name the relationship types it asserts. What it may not assert is not
   stored. Each release records the version of the mapping and of the ontology it was read under.
5. **What may be shown is decided per dataset, and terms are notes.** A dataset is served only when its `show`
   says so. The platform shows a source's terms and never holds a source back for them: how the data is used is
   for whoever runs the platform.
6. **Nothing is guessed.** No relationship is stored that no source states. The one rule, *exposure*, derives
   "potentially affects" from stated relationships and never "affects"; each derived statement carries its path,
   and is computed when asked, not stored. A name in a text is matched to a catalogued entity only as a
   suggestion on screen.
7. **Vocabularies ship in the public tree.** The readers of cybersecurity, world events and the report
   libraries register through the extension interface (`EXTENSION`, `_IN_TREE`), as an installed package would;
   their types ship as modules of the ontology (decision 3), and an extension brings its own as a file.
   An installation that wants none of the readers installs a build without them; an installed package of the
   same name wins. The types are in the installation's database either way, and state nothing by themselves.
8. **A threat analysis is the security module's content type,** not a built-in of the platform (operator,
   2027-01-01; first written here as "a third built-in type"). The module brings it through the extension
   interface, with the kind of its sources; its text goes through the same pipeline stages and the same
   providers as an episode's or an article's. ADR-177, decision 5, stands as it was: the built-in types are the
   podcast episode and the news article. The word is "analysis", not "report": a report sums up after the
   fact, and this is finished intelligence made for a reader.
9. **Joins among catalogued entities are stored with the datasets.** Which entities of different datasets are
   one is worked out by the rules of RFC-152 and stored in `entity_same`; a person's word in
   `entity_same_decisions`. **ADR-186 did not foresee this.** It decides one build over the served items of
   every source type and says "One build keeps every join's evidence in one ledger"; it speaks of content
   and says nothing of catalogues. Proposed amendment to ADR-186: the one build joins the corpus's own entities; joins among dataset
   entities are stored beside the datasets, until the build takes the scope `object`.
10. **The reference graph is a layer of the graph engine, and a module's edges are data** (operator,
    2027-01-01). The engine of ADR-183 serves a catalogued entity with what datasets state of it as the
    preset `slice.reference`, in the shape `graph-slice/1`. The layer is one, in core, and holds no edge in
    code: an edge's type is a relationship type of the ontology, with the class that type declares. The
    relationships specific to a module are declared by that module in its ontology file; the general ones
    are the platform's. So a module's part of the graph is there when its ontology module is loaded, and a
    module writes no graph code. The layer has a catalogue of its own, `GET /api/graph/reference/catalogue`,
    which lists these types as the database holds them; the engine's open catalogue names the preset and
    nothing of the ontology. The layer keeps the show rule of a dataset and reads joined entities as one.
    Asked `with: derived`, the layer also works out the rule *exposure* for an event and gives its
    statements as edges of the class `derived`, in the rule's own words, with the level and the path and
    no source: Studio asks for them and derives nothing itself.
    The preset and its catalogue are an admin's, as `/api/knowledge` is. The preset is computed for each
    request, because what it reads changes without the corpus revision moving. This extends ADR-183, decision 2, with a layer inside the corpus
    schema.

## Rationale

- Decisions 1 to 4 are what makes an answer checkable: for every statement the page can say which catalogue
  states it and in which release.
- Decision 6 is what the removed road taught. A statement that is right 3 times in 10 is worse than none,
  because it reads like the others.
- Decision 5 follows the operator's ruling of 2026-12-31: the platform is shipped empty, redistributes nothing,
  and its user decides on use.
- Decision 9 is the one made for speed. The identity build does not take dataset entities yet, and waiting for
  it would have left the same group as two results.

## Alternatives Considered

- **Types declared in code,** as content types are (RFC-148 as first written, and this branch until
  2026-12-31). Rejected by the operator: the ontology is knowledge about the world, an installation must be able
  to read, extend and version it without a build, and a release must be able to say which version it was read
  under and find that version again. Code keeps the checks, not the content.

- **A model reads documents and proposes relationships.** Rejected for talk (decision 6). For a report whose
  publisher has authority over what it says, a gated reading with a quote check and a person's acceptance is
  described in the ontology design and is not built.
- **Catalogues as ordinary content items.** Rejected: an item is something published once; a catalogue is
  restated whole at every release, and its statements end.
- **Verticals as installed packages only.** Not rejected. Decision 7 puts three in the tree because the platform
  is otherwise empty of any; moving one out is a change of `_IN_TREE` and a package.
- **The joins in the identity build now.** Not possible on this branch alone; see decision 9.

## Consequences

- **Positive.** An event's page answers from stated relationships, each with its source and release. The same
  entity in two catalogues is one. A new vocabulary is a module of declarations and readers.
- **Negative.** Two places decide that two records are one (decision 9) until ADR-186 is amended or the build
  takes over. The reference layer of the graph is not joined to the content graph yet: an entity that an
  episode or an article names is not the catalogued entity of the same name until a person says so
  (decision 9 and RFC-152). The routes return untyped answers.
- **Neutral.** Who depends on what is in no public catalogue. It comes from an installation's own records, which
  is the next piece of work and will need its own decision.

## Open, for the operator

| # | Question |
| --- | --- |
| 1 | Accept decision 9 with the amendment to ADR-186, or move the joins to the identity build before this lands |
| 2 | ~~Accept a third built-in content type, or make it an extension's type~~ Decided 2027-01-01: the security module's type (decision 8) |
| 3 | ~~The reference graph: stay on its own routes, or be read by the graph engine~~ Decided 2027-01-01: one reference layer in the graph engine; the edges specific to a module are declared by that module, as relationship types of its ontology. Built as decision 10 |
| 4 | ~~Whether RFC-148, RFC-149, RFC-151 and RFC-152 are closed by this ADR~~ Decided 2027-01-01: yes |

## References

- [Ontology design](../architecture/corpus/ontology-design.md), "What is built today, and what differs"
- [The cybersecurity vertical](../architecture/corpus/verticals/security.md) and
  [the world-events vocabulary](../architecture/corpus/verticals/event.md): generated from the declarations
- [Public knowledge sources](../guides/PUBLIC_KNOWLEDGE_SOURCES.md)
