# RFC-153: The asset inventory and its findings

- **Status**: Draft. An MVP of phase A (software) is built, to prove the line end to end: see "The MVP" below
- **Date**: 2026-12-31
- **Authors**: Marko Dragoljevic
- **Product**: [PRD-049](../prd/PRD-049-asset-inventory-and-findings.md)
- **Related ADRs**:
  [ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md) (reference knowledge),
  [ADR-169](../adr/ADR-169-the-database-is-the-source-of-truth.md) (the database, its planes and roles),
  [ADR-168](../adr/ADR-168-installed-extensions.md) (the extension interface)
- **Related RFCs**: [RFC-151](RFC-151-from-an-attack-to-who-is-at-risk.md) (the exposure rule),
  [RFC-152](RFC-152-one-thing-from-many-sources.md) (one entity across catalogues)
- **Design**: [Ontology design](../architecture/corpus/ontology-design.md), "From knowledge to action"

The number is the next free one on this branch. It is confirmed, or changed, when the branch is rebased.

## The MVP: what is built, and what it decided (2026-12-31)

On the operator's word: not the real feature, a simplified version that proves everything end to end. It runs on
real data in Studio: a file of twelve assets gives 25 findings, each with its path and sources; a person picks
the entry for the asset that carries no identifier; answers are stored with who gave them.

| This RFC | In the MVP |
| --- | --- |
| the NVD source, with identifiers and version ranges | built (`nvd-exploited`; 1,883 vulnerabilities, 3,807 products, 11,942 statements), and it keeps two things this RFC did not name: "no version stated" and "only together with" |
| version comparison: plain dotted numbers, else "check by hand" | built as written |
| five tables with history, imports, restore | **two tables**: assets (with the picked match on the row) and statuses. No history, no restore: an asset that is removed is gone, an answer that is replaced is gone |
| a match by identifier is stored | **not stored**: it is worked out at every read, so it follows the catalogues. Only a person's pick is stored |
| import with a preview | built: a table with a `name` column, or CycloneDX |
| ten routes | **seven**: list, add, remove, import, match, findings, status. No edit, no VEX export, no history |
| three screens | **one**: "My assets" in the Risks tab, inventory on the left, findings on the right |
| planes: operator | the tables are in both planes, because the local Studio server runs as the player plane; the routes mount on the operator's serve only |

**The six open questions, as the MVP answered them:**

| # | Question | Decision | Why |
| --- | --- | --- | --- |
| 1 | Tenants | One inventory per installation, admins only | Nothing in the MVP needs more, and the design's question of tenants is still open |
| 2 | Product names | Plain names made from the identifier's words ("Apache Activemq") | They are readable enough to pick from, and titles would cost thousands of requests |
| 3 | PURL | Not used. A component without a CPE is "not watched: it has no identifier" | No catalogue we load is keyed by PURL. In the big example 150 of 166 components are not watched for this reason, which is the honest picture of an SBOM of packages |
| 4 | Two records of one product | Left apart | Measured: of CISA's 785 products named by words, 236 (30%) have an NVD product of the same name that shares a vulnerability, and one name meets two NVD products. A rule would cover under a third, and an automatic join needs a labelled check first (ADR-187). Cost seen in the MVP: the picker and an event's page show both records; picking CISA's gives findings marked "versions not stated" |
| 5 | Where in Studio | A part of the Risks tab | It sits beside the events it is held against |
| 6 | ADR-191's four questions | Not answered here | They do not touch this feature. They are to be answered before the work goes to main |

**What the MVP showed that the RFC did not say:**

- An inventory of software packages (an SBOM) is almost wholly unwatched without a catalogue keyed by package
  name. Question 3 is therefore the next source to look at, before places and accounts.
- "Check by hand" is real: Citrix firmware versions (`13.0-47.24`) meet ranges written the same way. Five of the
  small example's 25 findings are of this kind.
- The first run in a browser on the real data caught a fault in the reader that no test on the cut had: a
  Redis vulnerability shown as "affected by version" that is a fault of one system's package. The NVD writes a
  version as `-` when it states none, which is not "every version" (`*`), and it names some products only
  together with others (a package on certain systems, firmware on certain hardware). The reader had taken
  4,947 of the 11,942 statements (41%) for "every version"; the NVD says that of 110. It states no version for
  4,541, and 4,723 hold only together with something else. Both are now kept as said: a finding with no stated
  version is "versions not stated", and a finding says "the source states this only together with: …".
  Of the 1,883 vulnerabilities, 1,540 (82%) give a range or an exact version for every product they name.
- The fixed version is named only where a range ends with an excluded version. A range that ends with an
  included one, and an exact version, name none: the page then shows the range and the source's required action.

## Abstract

An installation keeps an **asset inventory**: software with versions, places, accounts. Each asset is matched to
an entry of the loaded catalogues, by an identifier or by a person. **Findings** are worked out when asked: the
conditions and events that catalogues state of those entries, held against the asset's version or place. The
person answers each finding with a VEX **status**. The inventory is app state in the operator plane; the
catalogues stay in the corpus; nothing is guessed and no model is asked.

This RFC covers phase A, software. Places and accounts (phases B and C) are outlined and get their own review.

## Problem Statement

The exposure rule ([RFC-151](RFC-151-from-an-attack-to-who-is-at-risk.md)) finds who is stated to depend on what
an event affects. On real data it finds nobody, because no public catalogue states who depends on what. The
missing statements are each installation's own. Two more things are missing for software:

- **A product identifier and affected versions.** Today a vulnerability's product is the vendor and product
  words of CISA's list. "You run this product" cannot become "you run an affected version".
- **Versions in the rule.** Without them every version of a product would be flagged.

## What was measured before this was written (2026-12-31)

On the 1,883 vulnerabilities that CISA lists as exploited:

| Source | Carries a product identifier (CPE) | Carries a usable version | Names the first fixed version |
| --- | --- | --- | --- |
| The public CVE records (a fixed sample of 150) | 14 of 150 (9%) | 71 of 150 with an upper bound (47%) | not counted |
| The US National Vulnerability Database (all 1,883, one request, 20 MB, 2.2 s) | 1,883 (100%) | 1,810 with an upper bound or an exact version (96%) | 1,136 (60%) |

In the CVE sample, 52 of 150 records are free text only: no structured product, version or identifier. So the
NVD is the source; the CVE records alone are too thin.

How the NVD writes versions, which decides what can be compared safely:

| Of 1,883 vulnerabilities | Count |
| --- | --- |
| every stated version is a plain dotted number (`5.15.16`) | 1,311 (70%) |
| at least one plain dotted number | 1,612 (86%) |
| only other forms (`12.2(15)zj3`, `r1.2`, a name) | 198 (11%) |
| "every version", no bound at all | 73 (4%) |

The NVD's records name 3,807 distinct products of 426 vendors.

Terms, read on their own pages:

| Source | What it asks |
| --- | --- |
| NVD | Services that use the API "are asked to display the following notice prominently": "This product uses the NVD API but is not endorsed or certified by the NVD." Content that was modified may not be attributed to the NVD. Without a key: 5 requests in a rolling 30 seconds; updates no more than once every two hours |
| CVE | MITRE grants a "perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright license to reproduce, prepare derivative works of, publicly display, publicly perform, sublicense, and distribute" CVE, "provided that you reproduce MITRE's copyright designation and this license in any such copy" |

Standards, read on their own pages: OpenVEX 0.2.0 has the statuses `not_affected`, `affected`, `fixed`,
`under_investigation`, and requires of `not_affected` "either a status justification or an impact_statement".
CycloneDX is at version 1.7 and is published as ECMA-424.

## Goals

1. Load a source that gives each exploited vulnerability its products by identifier, with affected versions.
2. Keep an inventory that people edit, with import, history and restore.
3. Match assets to catalogue entries without guessing.
4. Work out findings with versions, each with its path and sources.
5. Keep the person's statuses, and export them.
6. Follow the platform's architecture as the audit of step 3 named it: typed routes in the API reference, an
   extension through the interface, the planes' roles, a browser spec, and the decisions on record.

## Constraints & Assumptions

- No model call anywhere in this feature.
- The API process reads the corpus as `corpus_ro` and writes the operator plane as `operator_rw`. No statement
  joins the two schemas; findings are joined in code.
- An extension's tables are named `<module>_…`, carry no schema, have their own migration history, and may
  reference `users` only ([ADR-172](../adr/ADR-172-module-migration-histories-and-readiness.md)). A catalogue entry is therefore held by
  its written id, as text, with no foreign key.
- One installation is one organisation. The routes are behind the admin gate.
- Derived statements are not stored ([ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md),
  decision 6). Findings are computed; only matches and statuses are stored.

## Design & Implementation

### 1. The source: NVD records of exploited vulnerabilities

- **One request** (`/rest/json/cves/2.0?hasKev`) returns every record that CISA lists. It is a listed source
  like the others: authority `curator`, kept up to date by the refresh job, its notice shown as its credit.
- **A vulnerability** is the entity its CVE number names, so it is the same entity that CISA's list states. No
  join is needed.
- **A product** is a new entity per CPE vendor and product, with the identifier scheme `cpe`
  (`cpe:2.3:a:apache:activemq`). Its label is made from the identifier's words, since the record carries no
  title. (Open question 2.)
- **The relationship** "is a weakness in" (core: *has condition*) gains qualifiers: the affected version ranges
  as the record gives them (start and end, each including or excluding; or one exact version), and the first
  fixed version where the range's end is excluding.
- A relationship that a record states of "every version" is kept and says so.

### 2. Versions

A declared function compares an asset's version with a stated range and returns one of four answers:

| Answer | When |
| --- | --- |
| inside | both are plain dotted numbers and the asset's lies in the range; or the asset's equals an exact stated version, as text |
| outside | both are plain dotted numbers and it does not |
| unknown | the asset has no version |
| cannot compare | either side is not a plain dotted number and they are not equal as text |

"Cannot compare" is shown as "check by hand", with the stated range as the source wrote it. By the measurement
above this is at most 30% of the vulnerabilities, and fewer of the findings, since it arises only where the
asset's product is one of those. No heuristic for other version forms is part of this RFC.

### 3. The inventory: an in-tree extension with tables in the operator plane

The extension `assets` registers through the interface (`EXTENSION`, `_IN_TREE`) with `Extension.database`, plane
`operator`, and its own migration history.

| Table | Holds | Main columns |
| --- | --- | --- |
| `assets_asset` | one row per asset | type (software, place, account); name; version; identifiers (scheme and value); a point; a note; a group label; how it came (typed, or the import it came with); created and updated (who, when); deleted (who, when) |
| `assets_match` | which catalogue entry an asset means | the asset; the entry's written id; how (identifier, picked); who; when; withdrawn (who, when) |
| `assets_status` | a person's answer to a finding | the asset; the vulnerability's or event's written id; status; justification; the person's words; who; when; withdrawn (who, when) |
| `assets_change` | the history | who; when; what (asset, match, status; created, changed, deleted, restored, imported); before and after |
| `assets_import` | one row per import | the file's name and hash; the format; who; when; counts |

Nothing is deleted: an asset, a match and a status are ended, with who and when, and can be restored.

### 4. Matching

1. **By identifier.** An asset with a CPE vendor and product that a catalogue holds is matched at once, and
   recorded as "by identifier".
2. **By a person.** Otherwise Studio offers a search over catalogued products. The platform may list entries
   whose name equals the asset's as suggestions; none is applied without the person.
3. **Not watched.** An asset with no match is listed with the reason: no catalogue holds such a product, or
   nothing was picked.

A PURL is stored and shown, and matches nothing in phase A: no catalogue we load is keyed by it. (Open
question 3.)

### 5. Findings

Worked out per request, in three steps:

1. Read the assets and their current matches (operator plane).
2. Ask the corpus for every condition and event that a shown dataset states of the matched entries, each with
   its qualifiers, its dataset and its release. Entities that are one (stored joins) are read as one, as
   everywhere else.
3. For each pair, apply the version function, then lay the current status over it.

| Level | Meaning |
| --- | --- |
| affected by version | inside a stated range, or the source states every version |
| version unknown | the asset has no version |
| check by hand | cannot compare |
| not affected by version | outside; not listed, counted |

A finding carries its path: the asset, the match (who made it and how), the relationship with its qualifiers,
the vulnerability, and where a source lists it as exploited, with the dataset and release of each catalogue
step. It carries what the sources say to do: the first fixed version, and CISA's required action.

### 6. Status

The four OpenVEX statuses. `not_affected` needs one of the five standard justifications or the person's own
words. A status is on the pair of asset and vulnerability, so that the same vulnerability on another asset is
answered by itself. Export writes an OpenVEX document; the asset is the product, named by its identifier where
it has one.

### 7. The API

Typed answers (models in `server/schemas.py`), in the API reference, behind the admin gate, every write in the
audit log as the gate already does.

| Method and path | Does |
| --- | --- |
| `GET /api/assets` | the inventory, with each asset's match and open findings count; filters; deleted ones on request |
| `POST /api/assets`, `PUT /api/assets/{id}`, `DELETE /api/assets/{id}`, `POST /api/assets/{id}/restore` | create, change, end, restore |
| `POST /api/assets/import` | read a file and answer what it would add, change and leave; with `apply`, do it |
| `PUT /api/assets/{id}/match`, `DELETE /api/assets/{id}/match` | set or withdraw the match |
| `GET /api/assets/findings` | the findings; filters by status, level, asset, new since a day |
| `PUT /api/assets/findings/status` | set or withdraw a status |
| `GET /api/assets/export/vex` | the statuses as OpenVEX |
| `GET /api/assets/changes` | the history |

### 8. Studio

A part of the Risks tab, "My assets", with three screens: the inventory (list, add, edit, delete, restore,
import with a preview, the match picker, "not watched"); the findings (list, filters, one finding with its path,
sources and the status buttons); the history. Each with component tests and one browser spec.

### 9. Files

| Format | In | Out |
| --- | --- | --- |
| a simple table (CSV): type, name, version, identifier, group | yes | yes |
| CycloneDX JSON, versions 1.4 to 1.7: components with name, version, `cpe`, `purl` | yes | no |
| OpenVEX JSON | no | yes |

### 10. Two example inventories

Both imaginary, every entry real, the expected findings written before the first run. They are the fixtures of
the competency tests and the demo.

| | Small | Big |
| --- | --- | --- |
| Shape | about 20 assets, typed, as CSV | about 300 components, as CycloneDX |
| Chosen so that | every level and every "not watched" reason appears at least once | most components match nothing, some match by identifier, a few need a person |

A public SBOM of an open-source project is run as a third input, with no expected answers: it shows how real
names and versions match.

## Key Decisions

| # | Decision | Why |
| --- | --- | --- |
| 1 | The inventory is app state in the operator plane, not a dataset in the corpus | People edit it on screen; the corpus is written by pipeline jobs only |
| 2 | The NVD is the source of identifiers and versions | Measured: 100% and 96% against 9% and 47% |
| 3 | A match is by identifier or by a person, never by name | A wrong match is a wrong finding that looks like a right one |
| 4 | Plain dotted versions are compared; anything else is "check by hand" | 70% of vulnerabilities are fully plain; a heuristic on the rest would guess |
| 5 | Findings are computed, statuses are stored | A new release changes findings with no action; a person's word must not change by itself |
| 6 | Statuses use the OpenVEX words | They can be exported and read by other tools |

## Alternatives Considered

- **The inventory as a dataset in the corpus.** History, undo and "as of a day" would come for free. Rejected:
  every edit on screen would write the corpus as the pipeline does, against the planes' roles.
- **Matching by name.** Rejected (decision 3). Names are offered as suggestions only.
- **The whole CPE dictionary as a catalogue** (over a million entries), so that any product can be matched.
  Not now: a product that no loaded vulnerability names can have no finding. It is listed as "not watched".
- **A library for version comparison.** No new dependency without the operator's approval; and the forms it
  would add (Cisco's, letters) are where a wrong order is easy.
- **A model to match assets or to read versions.** Rejected by the rule that nothing here is guessed.

## Testing Strategy

- **Version function:** a table of pairs for each answer, with the odd forms measured above.
- **Reader:** fixtures cut from real records; a count on the live source, written down, as for the other
  sources.
- **Store and API:** create, change, end, restore, import preview and apply, match, status, history; the admin
  gate; that no route returns an asset to a non-admin.
- **Findings:** the two example inventories with their expected findings; a catalogue release that changes a
  range changes the finding; a hidden dataset says nothing; joined entities count once.
- **Competency questions** of the use case, declared with the extension and proven on the fixtures.
- **Studio:** component tests; one browser spec with mocked answers.
- **Privacy:** a test that fails if a request to an outside host carries an asset's field.
- **An independent review** before the phase is called done.

## Rollout & Monitoring

- The extension's tables come with `db upgrade --plane operator`; an installation without the extension has
  none.
- The NVD source is a listed source: an installation that does not want it leaves it out of its list.
- Speed is measured on the big example and on ten times its size before the phase is called done.

## Phases B and C, in outline

| Phase | Source needed | New in the rule | Not verified yet |
| --- | --- | --- | --- |
| B: places | events already loaded give a point; a gazetteer to pick a town offline | a level "within reach": a distance, stated as a distance | which gazetteer, and its terms; what reach a publisher states |
| C: accounts | a public list of breached services | none: a breach affects the service, the account depends on it | which list may be used without a key, and its terms |

## Open Questions

1. **Tenants.** One installation, one inventory. A person-by-person inventory needs the design's open question
   on tenants answered first.
2. **Product names.** The NVD record gives identifiers, not titles. A label made from the identifier's words
   reads "apache activemq". Fetching titles for 3,807 products is thousands of requests at the NVD's rate. Do we
   accept the plain labels for phase A?
3. **PURL.** SBOMs of software projects name packages by PURL, which no catalogue we load uses. A source keyed
   by PURL would be a further source.
4. **Two records of one product.** CISA's list names "Apache ActiveMQ" by words; the NVD by identifier. They
   are two entities joined only through the vulnerability. Whether the joining rules should propose them as
   one is open.
5. **Where in Studio.** A part of the Risks tab, or a tab of its own.
6. **Who stores what the operator decided about joins** (ADR-191, question 1) does not block this, and should
   be answered before it lands on main.

## References

- [Ontology design](../architecture/corpus/ontology-design.md)
- NVD developers' pages (terms of use; getting started), read 2026-12-31
- CVE Program terms of use, read 2026-12-31
- OpenVEX specification 0.2.0; CycloneDX specification overview (1.7, ECMA-424), read 2026-12-31
