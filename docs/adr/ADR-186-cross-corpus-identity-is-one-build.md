# ADR-186: Cross-corpus identity is one build over every source type; each type declares its join scope

- **Status**: Accepted (the operator, 2026-12-11)
- **Date**: 2026-12-11
- **Authors**: Marko Dragoljevic
- **Related RFCs**: [RFC-139](../rfc/RFC-139-every-entity-every-source.md) (the origin of this
  decision); Common RFC-131 (person identity, one home)
- **Related ADRs**: [ADR-185](ADR-185-an-entity-is-source-agnostic.md),
  [ADR-187](ADR-187-joins-across-scopes-are-reviewed.md),
  [ADR-180](ADR-180-bylines-join-within-their-publisher.md); Common ADR-166 (the identity ledger)
  and ADR-167 (guards inside the join)

## Context & Problem Statement

The identity build that sets each entity's canonical id reads podcast items only (Common
`identity/db/ledger_inputs.py:147`, `PODCAST_ONLY`), and joins a spelling variant only to a cluster
it shares a show with (`stages/kg/entity_clusters.py:345-363`). On prod's corpus of 2026-12-11,
building it over every item with the rule unchanged joins none of the 11,883 people and
organisations seen only in articles, because an article has no show; and counting articles in the
frequency moves 8 podcast member ids to a different cluster, with the served canonicals held
(RFC-139). Common's identity documents speak of
"cross-episode" identity (RFC-131, ADR-166, ADR-167), and the merge rule deferred a news build
(Common `identity-merge-rule.md` §8, 2026-11-25).

## Decision

1. **Cross-corpus identity is one build over the served items of every source type,** including
   the items of shows in review, which join but do not count toward the canonical pick (ADR-188
   decision 7), through one
   input reader. The candidate and evidence collectors take the registered source types, never
   `PODCAST_ONLY`.
2. **Each source type declares its join scope:** the unit within which the same-scope rule joins
   spelling variants.
   - podcasts: the show;
   - news: the publisher, from the item's KG `PUBLISHED_BY` edge (the operator, 2026-12-11:
     "Publisher to news is what show is to podcast"); an item with no publisher has no scope;
   - a later type declares its own in its module.
3. **One set of rules for every type:** the candidate rules, the guards and the cautious-split
   principle of ADR-167 apply to items of any type. Wherever Common's identity documents say
   "episode", read "item of any source type".
4. **A served canonical id stays its cluster's canonical when another type joins it** (the ledger
   build's `keep_canonical`, Common `stages/identity/ledger.py`; identity-merge-rule §4). This holds the canonical ids, not which cluster a member joins.
5. **Frequency** (the seeding order and the canonical pick) counts every item the same, whatever
   its source type (RFC-139 O1, decided 2026-12-11); items of shows in review do not count. The member ids whose cluster changes are
   listed in the change's outcome table, and those that land on a different person become
   reviewed `apart` entries before the build ships.
6. **Joins across scopes** are ADR-187's.
7. **The change ships under the corpus change method** (Common change record 0069, assigned, not
   yet written): measured on a prod
   snapshot clone, with receipts and undo, and the operator's go.

## Rationale

- The scope is what makes the same-show rule safe for podcasts: two names in one show are far more
  likely one person than two names anywhere. A publisher is meant to play the same part for
  articles; that is an analogy until it is measured, since a publisher names far more people than
  a show (see Consequences).
- Making the scope a declared property of each type generalises the operator's "a publisher counts
  as a show" (2026-12-11), which was put on hold with the operator's other decisions that day and
  confirmed later that day (RFC-139 §7 row 11, O5).
- One build keeps every join's evidence in one ledger, as ADR-166 requires.

## Alternatives Considered

1. **Widen the inputs and keep the show-only scope:** measured, rejected. It joins nothing from
   articles (0 of 11,883 candidates seen only in articles has a scope). The 8 podcast member ids
   that change cluster are decision 5's frequency effect and move under either scope.
2. **A separate news identity build:** rejected. Two builds give two answers for one person, the
   inconsistency this ADR removes.
3. **Drop the scope rule for articles:** rejected for now. That is a join across scopes on name
   evidence alone, ADR-167's stated residual risk; ADR-187 handles it with review.

## Consequences

- **Positive:** variants within one publication join as variants within one show do; one ledger
  for the corpus.
- **Negative:** the build reads about twice the items (6,869 against 3,844 on the snapshot;
  measured 40 s against 39 s for the ledger); news guard evidence can block joins podcasts make
  today, which the change's measurement must count. A publisher is a far wider scope than a show,
  so a within-publisher join is riskier than a within-show one; the change measures it on a
  labelled sample of new within-scope joins (RFC-139 §8 check 5) before it ships.
- **Neutral:** items with no publisher (an aggregator's links) join only through review.

## Implementation Notes

- **Module:** Common `identity/db/ledger_inputs.py`, `stages/kg/entity_clusters.py`,
  `stages/identity/guards.py`, `identity/merge_rule.py`.
- **Not built yet:** byline authors are still read as candidates; RFC-139 §5 leaves them out by role.

## References

- [RFC-139](../rfc/RFC-139-every-entity-every-source.md) §2, §7 rows 2, 6, 7, 11
