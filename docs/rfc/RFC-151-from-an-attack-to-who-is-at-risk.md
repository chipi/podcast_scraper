# RFC-151: From an attack to who is at risk

- **Status**: Implemented; revised on 2026-12-31 by [the ontology design](../architecture/corpus/ontology-design.md). Closed by [ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md), which records its decisions (operator, 2027-01-01); ADR-191 itself is Proposed.
- **Date**: 2026-12-30
- **Authors**: Marko Dragoljevic
- **Stakeholders**: the operator (what the page says); database (one table); public (the code)
- **Related RFCs**: [RFC-148](RFC-148-typed-things-and-stored-links.md) (things and links),
  [RFC-149](RFC-149-knowledge-packs-and-answer-keys.md) (packs), [RFC-150](RFC-150-facts-from-texts.md) (facts)

## Revised on 2026-12-31

The page now reads stored relationships only. Removed: the matching of a name in a text to a product or its maker,
the table of a person's decisions on such names (`name_decisions`), and statements a model found in talk as a
source of who depends on what. What remains is one step over relationships that shown datasets state with
evidence, at three levels: on the entity itself, on who provides it, on the kind it is of. Sections 1 and 2 below
describe what was removed and are kept as the record. Who depends on what comes from a user's own records and from
authoritative documents, as the design page says.

## Abstract

- **What:** a page that starts from an attack and says who may be hurt by it, by which of their own words, what they
  say it would do to them, and what to do.
- **Why:** facts are the proof, not the way in (operator, 2026-12-30). A person comes with an event and asks who it
  touches.
- **How:** an attack names what it struck; texts say who uses or needs what; the two meet at the thing, its maker or its
  kind.

## Goals

| # | Goal | Accepted when |
| --- | --- | --- |
| G1 | It starts from the event | the page opens on the latest attack that touches somebody |
| G2 | It says how sure it is | every line says whether the thing, its maker or its kind was named |
| G3 | Every line has its words | a quote, its source and its date stand under each name |
| G4 | It claims no more than that | the page says that it shows who depends on a thing, not who was attacked |
| G5 | The same way in serves other events | nothing but the kinds of events is about security |

## Non-goals

A score of risk; alerts; guessing from what similar companies use; and looking further than one step from who needs
the thing.

## Design

### 1. How a name in a text meets a thing

| Level | Somebody named | What it is worth |
| --- | --- | --- |
| `dependent` | the struck thing itself | they depend on it |
| `provider` | only who makes it | it may be another product |
| `kind` | only the kind of thing | it may be another maker's |

Each is `sure` or not. **Not sure** is a name that holds the maker's name with general words ("Cisco security devices")
or that shares a word with the struck thing ("Microsoft Azure cloud", for a fault in Azure API Management). **A name of
another product of the maker does not count:** Azure is not touched by a fault in Windows. Without this rule every
user of anything by a large maker was at risk by each of its faults.

### 2. A person settles what is not sure

`name_decisions` (corpus_0050) keeps `same` or `different` for a name and a target, which is a thing or a maker. It
holds for every attack and every text. It is withdrawn, never deleted. A thing is named by its written id
(`thing:object:cisa-kev:...`), never by its row: an undo and a load give the thing another row, and the word must
still hold.

**Nothing here names a vocabulary.** Which links say who depends on what, who makes what, who did it, what with and
what works against that is declared with each link type (its `role`), and which kinds are events or names that must
stand whole with each kind. A new use case declares its own and the page reads them.

### 3. What is asked of the data

- Events: `security.weakness` and `security.campaign`. What they struck: `security.weakness_in` and
  `security.went_through`, a link that this RFC adds.
- `makes` and `kind_of`, two links for every area, stated by datasets only.
- Who needs what: links with a proof from shown datasets, and served facts from texts.

Everything is worked out when it is read. On 9,800 things, 1,900 events and 260 needs the list takes 0.15 seconds. It
reads all needs each time, so it has to keep an index before there are many thousands.

### 4. The page

"Risks" in Studio, for an admin: the events on the left, the latest first; the chosen one on the right, with who is at
risk by level, their words and how long before the event they were written, what they say it would do, what to do and
how it was done. "All facts" (RFC-150) is its second view.

## What it was tried on

Three attacks, joined by hand from public pages, and 18 named products that two readers found in company reports:

| Attack | Who | Level |
| --- | --- | --- |
| SolarWinds, December 2020 | IBEX, in a report of October 2020 | maker |
| Colonial Pipeline, May 2021 | five fuel companies, in reports of February and March 2021 | product |
| CDK, June 2024 | Asbury and Penske, in reports of February 2024 | kind |

This shows that the chain holds. It does not show how often it finds those it should: that needs an answer key.

## Open questions

1. **How old may words be?** The page shows the age. Reports of 2020 are listed under faults of 2026.
2. **Who names what an attack struck?** CISA's list does for weaknesses. For campaigns it is text, and was joined by
   hand.
3. **Which event comes next,** to show that G5 holds: a closed factory, a port, a drought?

## Not covered

Names that differ in spelling, but for a maker's last word left off ("Palo Alto"); a second step (who needs those
who are at risk); measured recall; and any use outside Studio.
