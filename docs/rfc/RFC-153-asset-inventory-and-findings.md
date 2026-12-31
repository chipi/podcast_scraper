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
| the NVD source, with identifiers and version ranges | built (`nvd-exploited`; 1,883 vulnerabilities, 3,807 products, 11,942 statements), and each stated range keeps what the record says beside its bounds, which this RFC did not name (see below) |
| version comparison: plain dotted numbers, else "check by hand" | built as written, and "not reached" is said only when every stated range could be compared |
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

**From an event to my assets.** The use case starts from the event, so the event's own page answers for the
inventory too, and the list of events can show only those that concern an asset. This needed no new route: the
page joins the findings it already has with the event it shows, by the id of the event or of what the event
bears on (a campaign that goes through a vulnerability reaches an asset through that vulnerability). Beside a
past day the inventory is not shown: it is as it is now.

**The walk, on real data (2026-12-31, both example inventories loaded, 178 assets):**

| Step | What the screen says |
| --- | --- |
| Open Risks | "29 events that concern your assets, latest first". No source names anybody at risk, so the list opens on these |
| The second row | "Apache ActiveMQ Improper Input Validation Vulnerability · Weakness · 2026-04-16 · CVE-2026-34197 · concerns 2 of your assets" |
| Its page, "What has it" | Four products, each with its source: CISA's list, CISA's advisories on industrial equipment, the NVD |
| Its page, "Your assets" | "Apache ActiveMQ 5.15.3 · affected by version · first version not affected: 5.19.4"; the same for 5.18.2; "Not reached, by version: Apache ActiveMQ 6.2.3"; "156 of your 178 assets are not watched: this says nothing of them" |
| "Open My assets" | The finding with its two steps (the match by identifier, and the NVD's statement with its release), the ranges as the NVD states them, CISA's required action, and the person's answer |

Other events, to see the edges: CVE-2022-0543 says of Redis 7.2.4 "the source states no versions" and
"only together with: Canonical Ubuntu Linux, Debian Linux"; CVE-2020-10148 says of SolarWinds Orion 2020.2.1
"compare the version by hand", because the record names "2020.2.1 hotfix1", and of Orion 2023.4 "not reached";
CVE-2024-3400 (PAN-OS) says "None of the assets you recorded is matched to what this event bears on".

**A campaign that "targets" a vulnerability.** In the ontology "targets" is not a relationship from an event to
what it bears on, so a campaign's page never led to a product through a vulnerability. Nothing of the ontology
was changed for it. The page shows the two statements as they are, each with its source, and says what is not
stated. Walked on real data with two Microsoft Office assets added: the page of the campaign "admin@338" says
"Microsoft Office 2010 · affected by version (CVE-2012-0158)", "admin@338 targets CVE-2012-0158 (Example
report: Poison Ivy …). That it affects whoever has it is not stated", "only for: x86", and "Not reached, by
version: Microsoft Office 2019". Whether "an event exploits a condition" should be a core relationship, and
part of the exposure rule, is a question for the design.

**What the MVP showed that the RFC did not say:**

- An inventory of software packages (an SBOM) is almost wholly unwatched without a catalogue keyed by package
  name. Question 3 is therefore the next source to look at, before places and accounts.
- "Check by hand" is real: Citrix firmware versions (`13.0-47.24`) meet ranges written the same way. Five of the
  small example's 25 findings are of this kind.
- **A record's conditions belong to each range, not to the product.** The first run in a browser on the real
  data showed a Redis vulnerability as "affected by version" that is a fault of one system's package: the reader
  had taken a version written `-` (none stated) for "every version" (`*`), for 41% of all statements. Two
  independent reviews, and one more look at a real record, then found more of the same kind, each a way to say
  more or less than the record: a condition of one range spread over the others, or dropped; "no version
  stated" lost beside a real range, which read as "not reached"; the update of a version dropped ("2019.4
  hotfix5" read as "2019.4", and "every version, service pack 4" read as "every version"); the edition and
  the language dropped; a statement cut at 400 ranges read as "not reached" for a version in the part that was
  cut; a list of "only together with" cut at twelve names with no word of it; and two products that the record
  names as both at fault, and only together (DirectX on Windows), each read as at fault alone. The cause was
  one: what the record says beside the bounds was flattened onto the product. Now every stated range keeps
  its own: every version, no version, the update, the edition, language or platform, and what the product is
  named only together with (the other side of the record's "AND", vulnerable itself or not). Measured on the
  11,942 statements (34,679 ranges): 115 ranges state every version; 5,250 state no version; 10,916 name an
  update; 3,185 an edition, language or platform; 7,491 hold only together with something else, and for 1,688
  of them the names beyond twelve are counted ("and 22 more"); 4 statements are cut short and say so. The
  NVD's "AND" comes in one shape in this set: two nodes, in 2 of 5,015 with both sides at fault, never nested
  or negated.
- **The reading is held against the records, read a second time and another way.** A test reads the records
  without the reader's code and compares the whole answer, range by range. On the real set, 11,938 statements
  are the same as the records and the 4 that are cut keep only what the record has. The second reading is by
  the same author, so it shares his understanding of the format: it catches what is merged, moved or left out,
  not a wrong idea of what a field means.
- **"Outside" is the last answer, never a default.** A wrong "not reached" hides a finding. A version is "not
  reached" only when every stated range could be compared and none holds it. Anything else is a finding: "check
  by hand" (a form that is not ordered by a guess, an update the version does not tell, a statement that was
  cut) or "versions not stated".
  The same holds on the asset's side: an identifier that names a release candidate or a service pack keeps it
  in the version ("1.0 rc1"), so it is not compared as the plain release. And a fixed version is named only
  when the whole statement leaves it outside: none when another range holds it, cannot be compared with it,
  states no version, or the statement was cut. On the two examples, 20 of 33 "affected" findings name one.
- **Two people at once.** Two files added at the same moment doubled the inventory, and two answers to one
  finding made one of them fail. Every change to the inventory now waits for the one before it (one lock: one
  inventory, few writers), and an asset that is there already is not added again.
- **The check on real data.** `knowledge expect` can ask where a version stands. Nine rows were written from
  the vendors' advisories for vulnerabilities that had not been looked at; two failed, and both were the
  expectation: the NVD states "before 2023.0.2" for MOVEit Transfer where the vendor's fix was remembered as
  2023.0.1 (not checked on the vendor's page), and it names Exchange 2019 itself beside its cumulative updates.
  The rows say what was corrected and why. 33 of 33 hold.
- **The store refuses a statement over 16,384 bytes whole.** With a condition on every range, 11 statements
  grew past that and were dropped at the load, which reads as "nothing known". The names a product is stated
  together with are now kept once per statement, and a statement that is still too large is cut and marked,
  never dropped.
- The fixed version is named only where a range ends with an excluded version. A range that ends with an
  included one, and an exact version, name none: the page then shows the range and the source's required action.

## The second use case in the MVP: places and physical events (2026-12-31)

The same inventory, findings, event page and answers, with a second kind of asset. It is the test of whether
the design holds outside software: nothing of the first use case was rebuilt.

**What a place is.** A name, a country, and its coordinates when the person has them. In the words of the
ontology it is a *site* of one's own. Nothing looks an address up: an asset's data never leaves the
installation, so there is no geocoding.

**How an event concerns a place.** Two ways, and each says which it is:

| Level | It rests on | Stated or worked out |
| --- | --- | --- |
| Near the point a source gives | The source of the event gives a point, and the place is within 300 km of it, whatever country the source names | The point is stated. The distance is worked out here, and the finding says so |
| In a country a source names | The source of the event names the country of the place | Stated. Not which part of the country |

No source we load says how far an event reached, and every finding of a place says that.

**Decisions of this MVP, taken to be able to prove it:**

| Question | Decision | Why |
| --- | --- | --- |
| What identifies a place | Its country, by ISO 3166 code (a name is taken too) | The sources state events by country. It is an identifier, so nothing is matched by a guess |
| A place near an event in another country | Told by the point alone | The Erciş earthquake is 114 km from Khoy in Iran, and its source names Turkey only: by country it would be a silent miss |
| How near is near | 300 km, one number for every event | It is ours, not a source's, and is shown with every finding. A person's own distance per place is the real feature |
| The "box" in the disasters feed | Not used | It is the event's point with four degrees each way, not the area the event reached |
| Events that are over | No finding, and counted | The sources' own retention says until when an event matters |
| Answers | The same four as for software | Enough to prove the line; "fixed" does not fit a place |
| A place whose country nothing is stated of | Watched, with no finding | The event sources cover the world. It is "not watched" only when no catalogue of events by place is loaded |

**The proof, on the real events of 2026-12-31.** The expected findings were written down before the run, from
the sources' records and distances worked out by hand, and the run gave the same:

| Inventory | Near a stated point | By country only | Of these, trade rules |
| --- | --- | --- | --- |
| A person: home in Berlin, weekend house in Nemuro, parents in Malang | 2 (181 km and 183 km) | 9 | 8 |
| A company: plant in Van, office in Jakarta, depot in Khoy, supplier in Shenzhen, headquarters in Berlin | 2 (55 km; 114 km in Iran, which no source names) | 49 | 45 |

In a browser: the places are added from a file and by hand, and the page of the Erciş earthquake says of the
plant in Van "about 55 km from the point its source gives (worked out here), its source names the country",
and of the depot in Khoy "about 114 km … its source does not name the country of the place".

**What it showed:**

- **The design held.** A second vertical needed one new kind of asset, two levels, and one question to the
  catalogues ("which events give a point"). The path, the sources, the answers, the event's own page and the
  list of "my events" worked as they were.
- **A country is too coarse, and too wide.** 45 of the company's 51 findings are trade rules that name a
  country. A rule on trade with China matters to who buys there, not to who lives there. What is missing is
  the kind of interest a person has in a place (lives there, makes there, buys from there): in the ontology
  these are different relationships, and the inventory has one.
- **A point is not an area.** A drought is "at" one point of a region of 860,000 km². Near and far mean little
  for it; the country does the work there, and the point for an earthquake.

**What an independent review of this part found, each fixed with a test that failed first:**

- **A typed country was stored as another country.** Any text that held a country's name was taken for it:
  "South Georgia" as Georgia, "Guinea Bissau" as Guinea, "Mexico City" as Mexico. A place then got the findings
  of the wrong country and none of its own. A country is now what is written as a whole, its name or its code.
- **A source's place name was read as a country it does not name.** "New Ireland region, Papua New Guinea" named
  Ireland; "South Georgia Island region" named Georgia; "New Mexico" named Mexico. The country list now holds
  the places whose name holds a country's name, each with the country it is in, or none (a sea, a ridge). Held
  against a month of the earthquake list's own place names (450 earthquakes): one more was wrong ("West Chile
  Rise", an ocean ridge, read as Chile) and three territories were not recognised under the name the source
  uses. "Georgia" is both a country and a state of the United States: the source's own point tells them apart.
- **Coordinates that were not numbers were dropped in silence** ("52,52" with a decimal comma). The place was
  recorded without them, watched by its country alone, and an event near it would have been missed. The form
  refuses them.
- **A table lost what it said of a place**: a row with a country and no word that it is a place was stored as
  software. It is refused with the reason.
- **Tropical storms concerned no place**: their reader kept the position only in a sentence. It keeps the point.
- **"N more events are over" counted pairs of place and event**, not events.

**Not decided by this MVP, and a limit to know:** a source that writes "south of the Fiji Islands" or "Japan
region" names the country as a region around it, and the reading takes that for the country. With coordinates
the point decides; without them the finding may be of an event off the coast.

**Cut:** a distance of one's own per place; areas (a storm's path, a flood's extent, a shake map); an address
looked up; the kind of interest in a place; answers that fit a place; places from a file other than a table.

## Three more parts of the MVP: packages, areas, and a map (2026-12-31)

**Packages, so that an SBOM is watched.** The first run showed that an SBOM of packages was almost blind: 150
of 166 components had no identifier a catalogue lists. A new source, `osv-exploited`, reads the vulnerability
records of eight package ecosystems (Maven, PyPI, Go, NuGet, RubyGems, crates.io, Packagist, npm) and keeps
those about a vulnerability CISA lists as exploited: 156 vulnerabilities in 232 packages, 313 statements. A component
is matched by its package identifier (PURL), written the one way its ecosystem compares names.

| Decision | Why |
| --- | --- |
| The whole file of each ecosystem is fetched, and nothing is asked about one's own packages | Asking a service "is this package affected" would tell it what one runs. The inventory never leaves the installation |
| Only the exploited set is kept | The same choice as for the NVD: the first set that matters, and small. All records of these ecosystems are some 64,000 |
| npm is read, and its notices of malicious packages are passed over unread | npm was left out at first for the size of its file (215 MB), which was a poor reason: it is fetched in seconds, and 226,000 of its 235,000 records are such notices, which are no vulnerabilities. 19 records about exploited vulnerabilities remain, in 66 packages |
| A version that a record lists one by one is affected, whatever its form | "5.2.19.RELEASE" cannot be put in order by a guess, and the record names it itself |
| One bound that can be compared decides | "From 2.0-beta9, before 2.3.1": 2.14.1 is not before 2.3.1, whatever beta9 means. Without this, a fixed version could not be named beside such a range |
| An asset with both identifiers is watched as the product | One vulnerability stated of a product and of its package is one finding, not two |

The proof: the example SBOM got real package identifiers and four packages of exploited vulnerabilities. Written
down from the records before the run: 10 findings "affected by version" (spring-beans 1, struts2-core 3,
activemq-client 1, langflow 5) with their fixed versions, and 4 "not reached". The run gave the same, and one
more that was not predicted: starlette 0.36.3, one of the SBOM's 150 ordinary libraries, is in a listed
exploited vulnerability.

**Areas: "I want to watch the Netherlands".** A third kind of asset, a whole country. An event concerns it in
two ways:

| Level | It rests on | Stated or worked out |
| --- | --- | --- |
| In a country a source names | The source of the event names the country | Stated |
| A point inside an area you watch | The source names no country and gives a point; the point lies inside the country's outline | The point is stated. "Inside the outline" is worked out here, by a coarse outline, and the finding says so |

The outlines are data the platform ships: Natural Earth at 1:50 million, in the public domain, 240 outlines
with coordinates rounded to about one kilometre. They are coarse at coasts and borders, and 13 small
territories have none: such an area is watched by its name alone, and says so. On today's events nothing names
the Netherlands and no point lies inside it, and that is what the screen says.

**A map.** One view in the Risks tab: the places with their 300 km circle, every event that gives a point, a
line from a place to an event near it, the areas that are watched, and the countries a source names. It is
drawn here from the shipped outlines, as a plain map with longitude and latitude as its two axes.

| Decision | Why |
| --- | --- |
| No map service, and no map library | A map service is sent the part of the world one looks at, which gives away where one's places are. Checked in a browser: opening and using the map asks nothing outside the installation. A plain map needs no library, so none was added |
| An event is one point | That is what its source gives. No area is drawn that no source gives, and the map says so under it |
| What is not on the map is listed beside it | A place without coordinates, an area, an event without a point: said, not left out |

**What an independent review of these three parts found** (no blocker; each fixed with a test that failed
first):

- **A fixed version could be named although the source lists that very version as affected**, where two
  records of one vulnerability are read as one. A version that is listed is never named as the fix.
- **An asset with both a product and a package identifier was held against one catalogue only**, so what only
  the other states was missed without a word. It is held against both; what both state is one finding.
- **The outlines follow who holds the land, not the ISO codes.** A watcher of Somalia, Cyprus or Ukraine would
  have missed a point in Somaliland, northern Cyprus or Crimea. The first two are read as part of their
  country. A point on Crimea is told to whoever watches Ukraine or Russia: missing it for one of them is the
  worse error, and the choice is ours to make and to say.
- **A Go module of a later major version is another module** (`…/argo-cd/v2`). Some tools write that version
  after the `#` of the identifier, where it was dropped: the fixed 2.9.17 was then read against the first
  major version, which is never fixed.
- **The map said "concerns none of yours" of an event that is over.** Such an event is held against nothing:
  that is what is said of it now.
- **The pointer's place on the map was off where the map does not fill its frame**, so zooming drifted. It is
  read from the drawing's own transform, and a browser test checks that a place stays under the pointer.
- Smaller: a few packages of npm came in through records of several ecosystems and made npm look watched
  (entries of an ecosystem that is not read are left out and counted); event sequences that no real record has
  today (brought in twice, a limit, an end with no beginning) are read as they are written; a table's row of
  an area needs no name of its own; the outlines are sent as the file they are, for a browser to keep.

**Limits to know:** the outlines are coarse: Monaco, Hong Kong and the Vatican are not told apart from what
surrounds them. Thirteen small territories have no outline. For a Go module the tools do not agree on how the
major version is written; both ways that are known are read.

**Cut:** notices of malicious packages; ranges by commits; an area other than a whole country (a region drawn by hand, a distance from a
border); a finer outline; a map projection that keeps areas true; a way from the map to the event's own page.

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
