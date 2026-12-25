# ADR-185: An entity is source-agnostic; source types contribute appearances to it

- **Status**: Accepted (the operator, 2026-12-11)
- **Date**: 2026-12-11
- **Authors**: Marko Dragoljevic
- **Related RFCs**: [RFC-139](../rfc/RFC-139-every-entity-every-source.md) (the origin of this
  decision), [RFC-134](../rfc/RFC-134-news-as-the-second-content-type.md)
- **Related ADRs**: [ADR-178](ADR-178-ontology-v3-in-two-halves.md) (ontology v3),
  [ADR-186](ADR-186-cross-corpus-identity-is-one-build.md),
  [ADR-188](ADR-188-settings-filter-what-is-shown.md)

## Context & Problem Statement

Ontology v3 models a corpus of sources, items and the entities items name, with nothing
podcast-specific in the entity nodes. The code built on it is source-specific: identity reads
podcast items only, the enrichers read podcasts with a separate news read beside them, and themes
and storylines form from podcast topics with articles attached after (RFC-139, problem statement).
An entity therefore behaves differently depending on which source named it, and each new source type
would add another set of special cases.

## Decision

1. **People, organisations, topics, objects, themes and storylines are source-agnostic.** An entity
   has one canonical id, one label, one page and one record whatever sources name it.
2. **A source type contributes appearances,** never a kind of entity. An appearance is an item naming
   an entity, with a role.

   > **2026-12-25:** what a type contributes to search is its declared `index_spec`; its topics
   > get vectors whatever it declares ([ADR-190](ADR-190-a-content-type-declares-its-documents.md)).

3. **Counts are per source type,** never one mixed count ("12 episodes · 30 articles"), as Common
   CRFC-005 designed them. The table as built (public `db/schema.py`, `entity_item_counts`) holds
   one count across types; adding the type is a corpus migration (RFC-139 §1, Rollout). A card
   carries them as one map keyed by source type.
4. **Every reader of entities takes all their appearances through one reader:** the entity index
   and cards, identity, enrichment, trends, themes and storylines. None reads a source type by name.
   A per-type parameter is allowed only as a declared input of one rule (a weight per type).
5. **No source-specific category of entity** exists in code, docs or reports. "Named only in
   articles" is a query over counts, used to size work, never a branch.
6. **Themes and storylines form from the topics of every source type.** This supersedes their
   podcast-only formation (RFC-134 §11, 2026-11-18; Common RFC-128, "News in themes and
   storylines"), in part: the 2026-11-18 decision already foresaw news forming storylines once an
   article's weight is set. One rule forms and sustains them, with a weight declared per source
   type, applied in formation and lifecycle alike; articles start below episodes, and the weight is
   chosen by the operator from a table measured on a prod snapshot at two or three candidates
   (RFC-139 §4, O2, decided 2026-12-11). A weight of zero would reproduce podcast-only formation.
7. **Item surfaces stay per type:** a show's episode list, the catalog and a player list items of
   one type (RFC-134 goal 3 and ADR-177 decision 8 still hold for them); entity surfaces read every
   type (RFC-139 §7 rows 1 and 1a, confirmed by the operator 2026-12-11).
8. **Frequency counts every item the same,** whatever its source type (RFC-139 O1; ADR-186).

## Rationale

- The operator's rule (2026-12-11): podcasts and news are sources into people, organisations,
  topics, themes and storylines, and in the future more; there is nothing "only in" one source.
- One reader means a third source type needs no change in any entity reader; per-source branches
  would multiply with every type.
- Counts per type keep what a listener reads honest ("2 episodes · 3 articles") without making the
  type part of the entity.

## Alternatives Considered

1. **Add each new source type beside the podcast path** (what batch 3's W3 built, Common 3adf168c):
   rejected. It keeps podcasts as the base and every other type as an add-on, and each enricher
   grows a branch per type.
2. **Keep separate entities per source type and link them:** rejected. One person would have one
   page per type, and follows, bios and counts would split.
3. **One mixed count:** rejected. "42 appearances" hides whether a person was heard or written about.

## Consequences

- **Positive:** one page per entity; a new type flows through every entity surface; the rules are
  stated once.
- **Negative:** code built per source is reworked (Common's enrichers after 3adf168c, the theme
  and storyline builders, the entity index where it branches); themes and storylines change when
  articles' topics take part in forming them, which is a change to served groupings, measured
  before it ships.
- **Neutral:** item surfaces are unchanged.

## Implementation Notes

- **Where:** Common `intelligence/enrichers/*`, `intelligence/search/topic_clusters.py`,
  `intelligence/enrichers/topic_theme_clusters.py`; public `server/kg_index.py`, `relational_view.py`.
- **Check:** a static check fails on a content-type literal in entity code outside the type
  registry (RFC-139 §8).

## References

- [RFC-139](../rfc/RFC-139-every-entity-every-source.md) §1, §4, §7
- [Ontology v3](../architecture/corpus/ontology-v3.md)
