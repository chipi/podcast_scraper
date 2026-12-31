# PRD-049: Asset inventory and findings: what concerns me

- **Status**: Draft. An MVP of the software line is built to prove it end to end (RFC-153, "The MVP"); the full
  feature of this PRD is not
- **Date**: 2026-12-31
- **Technical design**: [RFC-153](../rfc/RFC-153-asset-inventory-and-findings.md)
- **Related**: [Ontology design](../architecture/corpus/ontology-design.md) ("From knowledge to action"),
  [ADR-191](../adr/ADR-191-reference-knowledge-is-datasets-read-through-an-ontology.md),
  [the cybersecurity vertical](../architecture/corpus/verticals/security.md)

The number is the next free one on this branch. It is confirmed, or changed, when the branch is rebased.

## Summary

The platform knows what public catalogues state: which vulnerabilities are exploited, which products they are
in, what happened where. It does not know what is *yours*. This feature lets a person or a company keep an
**asset inventory** (the software they run, the places they are, the accounts they hold) and shows
**findings**: the known events that concern those assets, each with the reason, how sure it is, what its sources
say to do, and every source. The person answers each finding with a standard status. No model is asked, nothing
is guessed, and the inventory never leaves the installation.

## Background & Context

- The cybersecurity question "who depends on what was affected?" is open because no public catalogue states who
  depends on what. The answer is each installation's own records.
- The exposure rule, the catalogues with their sources and releases, and stored identity exist (step 1 of the
  ontology work). What they find on real data today is nobody, because nobody's assets are recorded.
- The industry already has words and formats for this. We use them, so that a company's existing export loads
  and its answers can be read by other tools.

| Our word | Industry term | Meaning |
| --- | --- | --- |
| asset inventory | asset inventory; in IT service management a CMDB | the list of what an organisation has and relies on |
| asset | asset; configuration item | one entry of that list |
| software list | SBOM, software bill of materials (CycloneDX, SPDX) | software components with versions |
| product identifier | CPE; PURL | the standard name of a product or a package |
| finding | finding; exposure | an event or condition that concerns an asset, with the path |
| status | VEX status | affected, not affected, fixed, under investigation |

## Goals

- A person can record what is theirs in minutes, by hand or from a file, and see what concerns them.
- Every finding can be checked: it names the asset, the catalogue entry it was matched to, the event, the path
  between them, and the dataset and release behind each step.
- Nothing is matched by a guess. What is not matched is listed as not watched.
- The person's answers are kept, with who and when, and can be exported in a standard format.
- A standard Studio feature: screens, an API, tables, import and export, tests, documentation.

## Non-Goals

- **Scanning.** The platform does not look into machines or networks. The inventory is what the person records
  or imports.
- **Reading a company's documents for dependences.** That is a separate, later piece of work.
- **Severity scores of our own.** A finding shows what its sources state (exploited, the fixed version, the
  required action), not a number we compute.
- **Alerts by e-mail or push.** Findings are a page first.
- **Several tenants in one installation.** One installation is one organisation; its admins see the inventory.
- **A security operations tool.** No ticketing, no remediation workflow beyond the status.

## Personas

- **A person who runs the platform for themselves.** Has a laptop, a phone, a few applications, a home and
  perhaps a second one, some online accounts. Wants to know: does a known exploited vulnerability concern what I
  run; was there an earthquake or a storm near my places; was a service I use breached.
- **A security or continuity lead of a company.** Has an inventory or an SBOM with hundreds of entries, and
  sites. Wants the same answers at that size, with a record of what was decided and why.
- **The admin of the installation.** Loads the catalogues, decides what is shown, and is the only one who sees
  the inventory.

## User Stories

- *As a person, I can add "Apache ActiveMQ 5.15.3" to my inventory, pick the catalogue entry it means, and see
  that an exploited vulnerability affects that version, which version fixes it, and who says so.*
- *As a person, I can see which of my assets are not watched, and why, so that I do not take silence for
  safety.*
- *As a company's security lead, I can import an SBOM file and get the same findings for a few hundred
  components, without typing them.*
- *As a person, I can mark a finding "not affected", with the reason, and it stays answered until I take that
  back.*
- *As a company's security lead, I can export my statuses as VEX, so that another tool or a customer can read
  them.*
- *As a person, I can see what changed in my inventory and in my answers, and who changed it.*
- *Later: as a person, I can record a place and see an earthquake or a storm near it; and record that I hold an
  account at a service and see a breach of that service.*

## Functional Requirements

### FR1: The inventory

- **FR1.1** Create, read, update and delete an asset. An asset has a type (software, place, account), a name,
  and by type: a version; an identifier (CPE, PURL); a point; a service.
- **FR1.2** Import assets from a file: a simple table (CSV) and a CycloneDX SBOM. An import shows what it will
  add, change and leave, before it is applied.
- **FR1.3** A deleted asset is kept as deleted, with who and when, and can be restored.
- **FR1.4** Every change is recorded: who, when, what.

### FR2: Matching an asset to a catalogue entry

- **FR2.1** An asset that carries an identifier the catalogues know is matched by it.
- **FR2.2** Otherwise the person picks the catalogue entry from a search. The platform may suggest entries of
  the same name; a suggestion is never applied by itself.
- **FR2.3** A match records who made it and how (by identifier, or picked).
- **FR2.4** Assets with no match are listed as "not watched", with the reason (no catalogue we hold lists it; no
  entry picked yet).

### FR3: Findings

- **FR3.1** A finding exists when a catalogue states a condition or an event that bears on the entry an asset
  is matched to.
- **FR3.2** For software, the asset's version is held against the affected versions the catalogue states:
  affected by version; not affected by version (not listed, but counted); version unknown (listed, and marked);
  versions that cannot be compared (listed, and marked, never decided by a guess).
- **FR3.3** A finding shows: what happened; the path from the asset to it, each step with its dataset and
  release; the level; what the sources say to do (the fixed version, the required action); the day it was listed.
- **FR3.4** Findings are worked out when asked, from the current catalogues. A new release of a catalogue
  changes them without any action of the person.
- **FR3.5** The list can be filtered by status, by asset and by level, and shows what is new since a day.

### FR4: Status

- **FR4.1** The person sets a status on a finding: affected, not affected, fixed, under investigation.
- **FR4.2** "Not affected" needs a reason: one of the standard justifications, or the person's own words.
- **FR4.3** A status records who and when, and can be taken back; what was decided stays on record.
- **FR4.4** A "not affected" hides the finding from the open list and is shown as the reason wherever the
  finding appears.
- **FR4.5** Statuses can be exported as VEX.

### FR5: Privacy

- **FR5.1** The inventory, the matches and the statuses are stored in the installation and shown to its admins
  only.
- **FR5.2** Nothing of the inventory is sent to an outside service, a model, or the catalogues' publishers.
  The catalogues are fetched whole; no request names an asset.

### FR6: Places and accounts (after software)

- **FR6.1** A place asset is a point. A finding states the distance from an event's point, as a distance and
  not as harm.
- **FR6.2** An account asset names the service, not the address. A finding states a breach of that service
  after the account was opened.

## Success Metrics

| Measure | Target |
| --- | --- |
| Competency questions of the use case, proven on two example inventories with the expected findings written first | all pass |
| The small example (about 20 assets, typed) from an empty platform to its findings | under 10 minutes of a person's time |
| The big example (a few hundred components, one SBOM file) | imported in one step; findings in under 2 seconds |
| Findings whose every step names its dataset and release | 100% |
| Assets matched without a person or an identifier | 0 |
| Requests to an outside service that carry an asset's name, version or place | 0 |

## Dependencies

- The ontology work of step 1: declared types, sources with authority, the exposure rule, stored identity.
- A source of affected versions and product identifiers. Measured on 2026-12-31 on the 1,883 known exploited
  vulnerabilities (RFC-153 has the numbers): the US National Vulnerability Database gives a product identifier
  for all of them and a usable version for 96%; the public CVE records alone give an identifier for 9%.
- The platform's extension interface for an in-tree extension that owns tables in the operator plane.

## Constraints & Assumptions

- No model reads or proposes anything in this feature.
- A match is made by an identifier or by a person. Never by a name alone.
- Version comparison is a declared, tested function. Where it cannot compare, it says so.
- The NVD asks that a product using its API shows the notice "This product uses the NVD API but is not endorsed
  or certified by the NVD", and that content which was modified is not attributed to it. The platform shows the
  notice with the source and keeps what it reads unchanged.
- One installation is one organisation.

## Design Considerations

### Where the inventory lives

A list that people edit on screen is app state. The platform keeps app state in the operator part of the
database, written by the Studio API; the catalogues are in the corpus, written by pipeline jobs only. The
inventory is therefore tables of the operator part, owned by an in-tree extension, and findings join it to the
catalogues when asked. (An earlier draft loaded the inventory as a catalogue; that would have had every edit on
screen write the corpus.)

### Two example organisations, both imaginary

A small one (about 20 assets, typed by hand) and a big one (a few hundred components in an SBOM file). Every
entry is a real product and version, a real town, a real service, chosen so that each case appears: affected,
fixed, version unknown, not comparable, not listed by any catalogue. The companies are invented; no real
company's inventory is made up. A public SBOM of an open-source project is a second check that real names
match.

### What is never done

A finding never says that somebody was attacked or harmed. It says that a source states a condition of a
product in a version the person recorded, or an event at a distance from a place the person recorded.

## Example Output

```text
Apache ActiveMQ 5.15.3   (your asset "Message broker, warehouse")
  matched to   Apache ActiveMQ  (picked by ann, 2027-01-04)
  finding      CVE-2023-46604, listed as exploited on 2023-11-02
  level        affected by version: yours is inside the affected range
  to do        the source names the first fixed version of that range
  sources      CISA known exploited vulnerabilities, release 2026.12.30
               National Vulnerability Database, record of CVE-2023-46604
  status       open
```

The listing day is from our data. The range and the fixed version are left out here on purpose: they come from
the record once the source is loaded.

## Related Work

- [RFC-151](../rfc/RFC-151-from-an-attack-to-who-is-at-risk.md): the exposure rule and the event page.
- [RFC-152](../rfc/RFC-152-one-thing-from-many-sources.md): one entity across catalogues.
- Standards: CycloneDX 1.7 (ECMA-424) for SBOMs; OpenVEX for statuses; CPE and PURL for product names.

## Release Checklist

- [ ] The operator has reviewed this PRD and RFC-153
- [ ] Phase A (software) built, with both example inventories and their expected findings
- [ ] A browser spec for the screens; the page map and the API reference updated
- [ ] An independent review of the phase
- [ ] Phases B (places) and C (accounts) planned in their own review
