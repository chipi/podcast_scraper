# ADR-188: A listener's source settings filter what is shown, never what exists

- **Status**: Accepted (the operator, 2026-12-11)
- **Date**: 2026-12-11
- **Authors**: Marko Dragoljevic
- **Related RFCs**: [RFC-139](../rfc/RFC-139-every-entity-every-source.md) (the origin of this
  decision); Player RFC-138 (shows in review)
- **Related ADRs**: [ADR-185](ADR-185-an-entity-is-source-agnostic.md)

## Context & Problem Statement

A listener can turn news off (Show news). Batch 3's entity pages (item 3, W1 and W2) treat that
setting as deciding whether an entity exists: an entity named only in articles is not found for a
listener with Show news off. Under ADR-185 an entity has no source type, so a setting about a
source type cannot decide whether the entity exists.

## Decision

1. **A source setting is a read-time filter on appearances.** With Show news off, articles and
   their counts are not shown; the entity, its identity, its enrichment and its groupings are the
   same for every listener.
2. **Nothing upstream of the read reads a listener's setting:** not identity, not enrichment, not
   grouping, not the search index.
3. **A page whose every appearance is hidden still exists:** it shows the entity and a line such
   as "3 articles, hidden by your Show news setting"; never not found (RFC-139 O3, decided
   2026-12-11). The page offers no control to show them: the setting is the listener's, changed in
   Settings (the operator, 2026-12-11). The card always carries the entity's counts per source
   type, whatever the setting, so it can say what is hidden; it is never empty for an entity with
   any appearance. Theme and storyline pages follow the same rule; Home's and Discover's theme and
   storyline rails leave out one whose every appearance the setting hides (the operator,
   2026-12-11).
4. **Source settings exist in Player only** (the operator, 2026-12-11). On Player's entity pages the
   articles section follows Show news, as it does today; Player has no type chip there, and adding
   one is new Player UX for the operator to decide. The operator's surfaces (the Workbench and
   other operator tools) have no source settings and show every source type; the Workbench's
   entity-rail chip defaults to every type. Item surfaces keep their Podcasts default (RFC-139 §7
   row 10a).
5. **Lookup is existence; interest search is shown** (the operator, 2026-12-11). Lookup
   (`resolve_entity`) resolves an entity whatever the settings; the server ignores a `news`
   parameter on it, and Player stops sending one. Interest search leaves out an entity whose every
   appearance the settings hide; its page is reached by link or follow.
6. **A deployment without news is not a setting** (the operator, 2026-12-11). Where news is off for
   the whole deployment, the listener has no Show news switch and news is not part of what that
   deployment serves: counts leave articles out, and an entity named only in articles is not
   found. With Player's server flag `PLAYER_FEATURE_NEWS` off, the server answers such an entity
   as an unknown id. A build made with `VITE_NEWS=0` is not visible to the server (it only never
   asks for news), so Player applies the rule itself: a card whose appearances are all articles is
   shown as not found, and the counts it shows leave articles out. The "hidden by your setting"
   line appears only where the listener has the switch.
7. **Audience is not this filter** (the operator, 2026-12-11, keeping Player RFC-138). For a
   listener, an entity that appears only in review shows is the same 404 as an unknown id, with no
   line and no control, since a hidden line would reveal the show. Identity joins the people and
   organisations of review items, so the operator sees a review show's guest as the same person as
   in public shows (RFC-138 §8's overlap); review items do not count toward the canonical pick, so
   they never move a public entity's label, and a listener sees only entities some public item
   carries. The aggregates (themes, storylines, trends, topic clusters, co-appearance) and the
   enrichment reader read public shows only (RFC-138 §4). Publishing a show needs no identity
   rebuild: its joins already exist, and the next identity build counts its items.

## Rationale

- An entity's existence follows from the corpus, not from one listener's view of it; otherwise
  follows, links and shared pages break when a setting changes.

## Alternatives Considered

1. **The setting decides existence** (batch 3's W1 and W2 as built): rejected. It makes the source
   type part of the entity, against ADR-185.

## Consequences

- **Positive:** one entity for every listener; a link or follow never depends on a setting.
- **Negative:** the W1 and W2 404 behaviour and UXS-019's entity-rail chip default change (Player
  and public work). The cards today return nothing for an entity with no episode when news is off
  (public `server/relational_view.py`), and their "byte for byte the old card without news"
  promise (public `server/schemas.py`) ends: a Player API contract change with its own version,
  shipped by public first and read in both shapes by Player while it moves (RFC-139 Rollout).

## References

- [RFC-139](../rfc/RFC-139-every-entity-every-source.md) §6, §7 rows 10 and 10a, §9
