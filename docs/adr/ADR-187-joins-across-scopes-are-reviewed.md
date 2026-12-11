# ADR-187: Joins across scopes are reviewed; an automatic rule comes only behind a labelled eval set

- **Status**: Accepted (the operator, 2026-12-11)
- **Date**: 2026-12-11
- **Authors**: Marko Dragoljevic
- **Related RFCs**: [RFC-139](../rfc/RFC-139-every-entity-every-source.md) (the origin of this
  decision)
- **Related ADRs**: [ADR-186](ADR-186-cross-corpus-identity-is-one-build.md); Common ADR-167
  (guards inside the join: a cautious split is acceptable, a wrong merge is not)

## Context & Problem Statement

The same-scope rule (ADR-186) joins spelling variants within one show or one publisher. Variants in
different scopes stay apart: "Sergei Lavrov" on one show and "Sergey Lavrov" on another, or in an
article. (The same spelling is already one entity everywhere, since the id is the normalised name.)
Common ADR-167 names the residual no guard reaches: two different people who never share an item.
A join across scopes on name evidence alone is exactly that case. On prod's corpus of 2026-12-11,
surname plus first initial pairs 342 people seen in articles only with a person in episodes, mostly
different people (Barry and Bradley Williams), so no loose name rule is safe.

## Decision

**An identical written id is one entity across every scope,** as accepted by the operator at E06
(2026-11-25, "Accept, list them"; Common `identity-merge-rule.md` §8 decision 1): a name join with
no guard, kept, and listed by the census. The decisions below are for spelling variants only.

1. **Spelling variants in different scopes join only through the reviewed lists:** Common's
   reviewed `groups` and `apart`, and the topic groups for topics. The identity build applies them
   as human decisions, as it does today.
2. **A committed script proposes the pairs,** across scopes of every source type (two shows, a show
   and a publisher, two publishers): distinct canonical entities of one kind whose labels are equal
   after folding case, accents and punctuation, or after removing a leading title. Its output lists
   each pair with its kinds, scopes, counts per type and a sample item each side.
3. **The operator accepts or rejects each pair.** Both outcomes are kept.
4. **The accepted and rejected pairs are the labelled set.** An automatic rule for joins across
   scopes is proposed only with its precision and recall on that set, and ships under the corpus
   change method like any identity change.

## Rationale

- "Guards veto; a human decision beats a scorer" (Common CRFC-007 §3.3, today's rules being
  scorer 0), and the reviewed lists already carry
  human decisions through the build with their own basis.
- The set the review produces is the evidence the later rule needs; without it, any threshold is a
  guess.

## Alternatives Considered

1. **An automatic cross-scope rule now** (spelling distance, surname and initial): rejected. No
   labelled set exists, and the one measured rule is mostly wrong.
2. **Never join across scopes:** rejected. One person on two shows would stay two entities, against
   RFC-139 goal 1.

## Consequences

- **Positive:** no automatic wrong merge across scopes; a labelled set grows with each review.
- **Negative:** the operator's review time; variants wait for review.
- **Neutral:** the proposal script is read-only.

## Implementation Notes

- **Lists:** Common `stages/upgrade/lists/s5d_reviewed_fuzzy_joins.json` (people, organisations)
  and `e06_topic_groups.json` (topics), read by `identity/merge_rule.py`,
  `stages/identity/guards.py` and `stages/identity/near_joins.py`.

## References

- [RFC-139](../rfc/RFC-139-every-entity-every-source.md) §3
