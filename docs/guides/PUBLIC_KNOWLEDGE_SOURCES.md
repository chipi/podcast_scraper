# Public knowledge sources

How the platform is filled with published data, such as MITRE ATT&CK or FDA's drug shortages, how it is kept up to date,
and how to add a source: ours, or your own. The design is in
[RFC-148](../rfc/RFC-148-typed-things-and-stored-links.md) and
[RFC-151](../rfc/RFC-151-from-an-attack-to-who-is-at-risk.md).

## Fill an empty platform

```bash
export PODCAST_KNOWLEDGE_SHOW="agreed by <who>, <date>"   # you read the terms below and agree to show them
podcast_scraper knowledge refresh
```

It fetches every default source and loads it. Nothing is asked of a model, and no key is needed.

**That one line covers every source.** What you do with the data, commercially or not, is yours to decide, and the
platform holds nothing back for a licence. It tells you what to read: the run reports what the list notes of each
source's terms (`terms_notes`), and the table below has them. Malpedia's licence does not allow commercial use; for
ORKL, the export rules and GDACS nobody could say from their pages what is allowed.

## The default sources

Each module brings its sources in a file of its own (`src/podcast_scraper/modules/<module>/sources.yaml`). Each row says what its publisher allows, in the publisher's own
words, and when somebody last read them.

| Name | What it brings | Kind of event |
| --- | --- | --- |
| `attack-enterprise`, `attack-ics`, `attack-mobile` | groups, campaigns, malware, techniques, measures | attacks |
| `atlas` | attacks on AI systems | |
| `capec` | patterns of attack; last released in January 2023 | |
| `cisa-kev` | weaknesses in use, each with its product | weaknesses |
| `nvd-exploited` | the same weaknesses, with the products they are in by identifier (CPE) and the affected versions | weaknesses, products |
| `osv-exploited` | the same weaknesses where they are in a package of eight ecosystems (npm among them), by package identifier (PURL), with the affected versions | weaknesses, packages |
| `cisa-advisories` | every advisory on CISA's list that has a STIX file | |
| `cisa-aa23-353a` | one older advisory | |
| `cisa-ics` | weaknesses in the equipment of plants, grids and hospitals, with how likely each is to be attacked (EPSS) | weaknesses |
| `misp-actors` | 1,145 threat groups, with the many names each goes by | |
| `attack-flow` | 40 known attacks, taken apart step by step | attacks |
| `ransomware-vulnerabilities` | 73 ransomware groups and the 165 vulnerabilities they were reported to exploit | |
| `malpedia` | malware families, the groups that use them and the reports on both; **not for commercial use** | |
| `orkl` | threat reports of the last year: title, publisher, day and address | |
| `fda-shortages` | medicines that are short, with their makers and reasons | shortages |
| `us-export-rules` | rules of the United States on what may be sold to whom, such as chips | trade rules |
| `usgs-earthquakes` | earthquakes of magnitude 6 and more, or with damage expected | disasters |
| `gdacs` | floods, droughts, storms, fires and eruptions rated orange or red | disasters |
| `nhc-storms` | active tropical storms near the Americas; empty out of season | disasters |

## Keep them up to date

Add the job to the jobs worker's schedule file, and give the worker `pipeline_rw`:

```yaml
data_jobs:
  - name: knowledge-daily
    cron: "30 5 * * *"
    kind: knowledge
    enabled: true
```

A worker whose schedule does not name the job does not have it. What a run does:

- What says the same writes nothing. A changed file, or a better reader, makes a new release.
- What is gone from a file is closed, not deleted. A source with `keeps: true` holds only the latest, and what drops out
  of it stays, for `keep_days` when given. After `matters_days` an event is no longer shown first.
- A file that is older or much smaller than the one held is refused, and the one held stays.
- One source that fails does not stop the others. The run then ends as failed and names it.
- A new source is hidden until somebody agrees: for all of them by `PODCAST_KNOWLEDGE_SHOW`, for your own by
  `show: true`, or for one by `podcast_scraper knowledge show <name> yes --by <who>`. One set to `no` stays hidden.
- One row that is not in its file's form is left out and counted in the load's report (`skipped`), and the rest is
  loaded. A thing too large to store loses its longest texts until it fits, counted too. A file of which most rows
  cannot be read is refused.
- A key in `headers` is sent to the source's own host only.
- A source asserts relationships only on a stated ground: `authority: curator` for a catalogue that a publisher
  stands for, `own_records` for a list of your own. Without one its entities are loaded and its relationships are
  left out and counted. `asserts` narrows it to the relationship types named; left out, it may assert all that its
  reader can state. `covers` and `lacks` say what it holds and what it is known to leave out.
- Every release records the version of the mapping that read it and of the ontology it was read under, so a change of
  either is not taken for a change by the publisher.
- A load that went wrong is taken back with `podcast_scraper knowledge undo <name>`, the first one too.

## Read the analyses themselves

The source `orkl` above knows a publication by its title. The security module brings a content type for the
publication itself, the **threat analysis** (`threat_analysis`): what a publisher worked out and wrote about a
threat, concise and made for a reader. It is taken in with its text, as a podcast episode or an article is, and
Studio lists it in the Library and the Digest. The libraries and STIX call such a publication a "report"; here
it is an analysis, and the mapping translates their word. Add the library to your `feeds.spec.yaml`:

```yaml
feeds:
  - url: https://orkl.eu/api/v1/library/entries
    audience: review
    content_type: threat_analysis
```

A run takes up to 50 analyses that are at most a year old: at first the newest, then what came in since. The text
is kept to be read and searched, and Studio never shows it: an analysis belongs to its publisher, and the reader
leads there.

## Check what the platform answers

| Command | What it does |
| --- | --- |
| `podcast_scraper knowledge expect` | asks the loaded platform thirty-three questions about real entities, with the answers their publishers give, and says which hold. Exit 1 when one does not: a finding about a source or a mapping. `--file` takes expectations of your own |
| `podcast_scraper knowledge describe security` | prints the [page of the vertical](../architecture/corpus/verticals/security.md) from the ontology; `describe event` prints [the world-events page](../architecture/corpus/verticals/event.md). `--count` counts what is loaded |

## The ontology the sources are read under

The types a source may state are data in the database, not code
([where the ontology lives](../architecture/corpus/ontology-design.md#where-the-ontology-lives)). An empty
installation is filled from the modules the package ships before the first command that writes.

| Command | What it does |
| --- | --- |
| `podcast_scraper knowledge ontology show` | lists the modules the database holds, with their version and what they hold |
| `podcast_scraper knowledge ontology fill` | loads the shipped modules where the database has none, or an earlier version |
| `podcast_scraper knowledge ontology load my.yaml --by <who>` | puts a module of your own in, or a new version of one. Refused when it does not hold together with the others, or takes away a type that a dataset states something of today |
| `podcast_scraper knowledge ontology remove <module>` | takes a module out, under the same two checks |
| `podcast_scraper knowledge ontology reset <module>` | gives a module you loaded back to the build. What you loaded is yours until then: no build replaces it |

## See which things are one

Several sources state the same group or malware, each under its own id. The rules of
[RFC-152](../rfc/RFC-152-one-thing-from-many-sources.md) say which of them are one entity, and `knowledge refresh`
stores that at the end of every run: search then gives one result with every catalogue behind it, and the graph one
node with the relationships of them all.

| Command | What it does |
| --- | --- |
| `podcast_scraper knowledge joins` | prints what the rules join, hold back and only propose, with examples. Reads only |
| `podcast_scraper knowledge same rebuild` | works the joins out and stores them, as a refresh does |
| `podcast_scraper knowledge same join <id> <id> --by <who>` | records your word that two entities are one |
| `podcast_scraper knowledge same apart <id> <id> --by <who>` | records your word that two entities are not one, against any rule |
| `podcast_scraper knowledge same withdraw <id> <id> --by <who>` | takes your word back; the record of it stays |
| `podcast_scraper knowledge same decisions` | lists the words that stand |
| `podcast_scraper knowledge same check --config <file>` | puts the pairs that the rules only propose to the language model of that configuration's summary provider, keeps its answers and rebuilds. `--limit` caps the questions of one run |
| `podcast_scraper knowledge same answers` | lists the kept answers, with the reason, the model and when |

Your word takes effect at once. It does not join two entities of one catalogue behind that catalogue's back: such a
set is held and reported.

## Fingerprints: addresses, domains and hashes

A source may bring the traces an attack leaves (STIX calls them indicators). Here they are **proof behind a report or
a group**: they stand in the graph with their value as their name, the day they are valid from, and what they are a
sign of. Whoever looks up an address or a hash finds who it belongs to and which report says so.

The platform is no tool of a security operations centre. It takes in no feed of fingerprints for its own sake, blocks
nothing, writes no detection rules and watches no network. What to do about an attack is told by the measures of
ATT&CK and the action CISA asks for, in words for people. An old address may belong to somebody else by now: read its
date.

## Bring your own source

The list of sources is data in the database (table `knowledge_sources`). The platform reads it there. An empty
installation is filled with the shipped list before the first command that writes. There are two ways to add your
own.

**With a file of the deployment,** named in `PODCAST_KNOWLEDGE_SOURCES`. Every fill reads it, so the file stays the
place you change:

```yaml
without: [capec]             # defaults you do without; `defaults: false` leaves out all
sources:
  - name: our-threats
    reader: stix             # a STIX 2.1 file
    url: https://intel.example.org/bundle.json
    title: Our own threat reports
    licence: Internal
    credit: Example Security Team
    show: true
  - name: partner-feed
    reader: taxii            # a TAXII 2.1 collection, read to its end
    url: https://taxii.example.org/api/collections/91a7b528-80eb-42ed-a74d-c6fbd5a26116/
    title: Partner feed
    licence: By contract
    credit: Partner
    headers: {Authorization: "Bearer ${PARTNER_TOKEN}"}
```

A key is named as `${VARIABLE}` and read from the environment. A header that may carry a key holds that name and
nothing else but one word before it, such as `Bearer`. A key written out, in a header or in an address, is refused,
and the refusal does not repeat it. No key is ever stored in the database. Headers that carry none (`Accept`,
`User-Agent`, `Content-Type`) may hold plain words. Then run `podcast_scraper knowledge refresh`, and
`podcast_scraper knowledge known` to see the list.

**As a person, by command.** What you add or change this way is yours: a fill leaves it as it is.

| Command | What it does |
| --- | --- |
| `podcast_scraper knowledge sources show` | prints the list the database holds: each source, whether it is enabled and on whose word, where it came from, who changed it last |
| `podcast_scraper knowledge sources fill` | writes the shipped list and the deployment's file into the database |
| `podcast_scraper knowledge sources load my.yaml --by <who>` | adds the sources of a file in the same form as yours, and disables the shipped ones it does without |
| `podcast_scraper knowledge sources disable <name> --by <who>` | the source is no longer fetched. What was loaded from it stays loaded. `enable` turns it on again |
| `podcast_scraper knowledge sources remove <name> --by <who>` | takes out a source that no list names any more. One on the shipped list or in your file is refused: it would come back with the next fill, so disable it |
| `podcast_scraper knowledge sources reset <name> --by <who>` | gives a source you changed back to the shipped list or your file |

**What a fill does.** It runs before every command that writes, and it speaks only for its own rows:

- A source the shipped list or your file names, and the database lacks, is added. One they now write differently
  is changed. Each is read in the order the lists give.
- A source that came from a list which no longer names it is disabled. A shipped one your file does `without` is
  disabled.
- What a person wrote or changed keeps its content and whether it is enabled. What a person enabled or disabled
  stays so.
- A process that names no file leaves your file's sources as they are: it cannot speak for a file it does not see.
- Two enabled sources never stand for one dataset. To put a mirror in place of a shipped source, do `without` it
  in your file, or disable it first. If a later build ships a source for a dataset that yours stands for, the
  shipped one is left disabled and the fill says so (`clash`).

Every change is logged with who made it and the source before and after (`knowledge_source_changes`). A person's
source is checked when it is written: it may assert only relationship types the ontology holds, its reader must be
one this build has, and it cannot take the name of a dataset a module declares.

## Map a feed's own words

A STIX feed may use object types or relationship words of its own. The reader skips an object type its mapping
does not know, and counts it (`knowledge assess` shows the count). To have it read, load a version of the mapping
`stix` of your own, with your words added.

**A load replaces the whole mapping.** So start from the one the database holds, and add to it:

```bash
podcast_scraper knowledge mappings show stix > my-stix.yaml     # the whole mapping, as a file
# in my-stix.yaml: raise the version, and add your lines, for example
#   entity_types:
#     x-acme-actor: security.group          # your object type, as an entity type of the ontology
#   relationship_types:
#     blames: security.attributed_to
podcast_scraper knowledge mappings load my-stix.yaml --by <who>
```

| Command | What it does |
| --- | --- |
| `podcast_scraper knowledge mappings show` | lists the mappings the database holds, and who loaded each; `show stix` prints one whole, as a file that `load` reads |
| `podcast_scraper knowledge mappings fill` | loads the shipped mappings the database lacks, and says which of yours it kept |
| `podcast_scraper knowledge mappings load my.yaml --by <who>` | puts your mappings in, each whole in place of the one there was. A changed mapping carries a new version; one that maps to a type the ontology does not hold is refused |
| `podcast_scraper knowledge mappings reset <name>` | gives a mapping you loaded back to the build |

What you loaded is yours: a new build never replaces it, whatever version it ships, and `fill` names it under
`kept`. A later build may bring lines yours lacks; `reset` takes the build's, and you add yours again. To map to a
type the ontology does not have, load a module of your own first (above). A mapping with relationship words names
what an unknown word is stored as (`other_relationship`).

## Reference lists and settings

Three lists that code reads, and a few values you may change, are data in the database as well.

| Command | What it does |
| --- | --- |
| `podcast_scraper knowledge reference show` | lists `countries`, `country-outlines` and `expected-security` with their version and who loaded each; `show countries` prints one whole |
| `podcast_scraper knowledge reference load countries my.json --by <who>` | puts your version of a list in, whole (JSON or YAML, with a `version` of its own). For example another name that publishers write a country by |
| `podcast_scraper knowledge reference reset countries` | gives a list back to the build |
| `podcast_scraper knowledge settings show` | lists each setting with its value, default, bounds and who set it |
| `podcast_scraper knowledge settings set assets.watch_km 500 --by <who>` | changes one. It is checked against the setting's kind and bounds |
| `podcast_scraper knowledge settings reset assets.watch_km` | gives one back to its default |

What you loaded or set is yours: a new build does not replace it. (If a build narrows a setting's bounds past
your value, the value goes back to the default.) A running server reads a change after at most 30 seconds; the
map asks the server each time whether its copy of the outlines still holds.

## Add a default source

1. **Read the terms first.** Quote the sentence that allows showing the data. No such sentence is an answer too: write
   `unclear`.
2. **Look at real data** before writing a reader: how many rows, how often it changes, what a row stands for, whether
   the file holds all or only the latest, and what changes in it without meaning (the time of the answer).
3. **Decide what a thing is.** A row is seldom one: FDA's 1,112 packages are 70 shortages. Use the publisher's permanent
   key, never the name.
4. **Decide what it bears on.** An event needs a relationship to an entity that somebody can name: a product, a
   company, a country. Its types go into the vertical's module of the ontology (`modules/<module>/ontology.yaml`, with a
   new version): an entity type whose core type is `event` or `condition`, and a relationship type that extends
   the core's *affects* or *has condition*. The Risks page then has it.
5. **Write the reader** in the module's `readers.py` (`src/podcast_scraper/modules/<module>/`): a function from
   bytes to a `Release`. Add `gather` when the source has several pages or files. Refuse what is not whole.
   **Write its mapping** in the module's `mappings.yaml`: what the source's words become, and every type the
   reader may state. A reader that states more is refused.
   **Declare the properties** it states, in the module's `ontology.yaml` under `properties`: the type each is
   of, the words for it and the kind of its value. Studio shows a declared property and no other. One that
   is not declared is kept and counted, not refused.
6. **Add the row** to the module's `sources.yaml`, with its terms, its authority, what it may assert and what
   it is for. A fill puts it into the database.
7. **Load and assess it** (below), look at it in Studio, and write down what you found.

## Assess a source

**In numbers:** `podcast_scraper knowledge assess <name>`.

| Look at | A good sign | Ask when it is not |
| --- | --- | --- |
| `release.left_out` | empty, or a reason you expected | is the reader dropping something real? |
| `release.properties_not_declared` | empty | a property no type declares is shown nowhere: declare it, or stop stating it |
| `release.values_not_of_their_kind` | empty | a word where a day is declared: is the reader wrong, or the declaration? |
| `release.days_old` | as fresh as the publisher promises | is the address an old copy? |
| `whole.without_any_link` | few | what is the thing for, if nothing leads to it? |
| `whole.same_kind_and_name` | none | two things, or one with two keys? |
| `shared` | some, for a source about the same world | should the two meet by a number? |
| `events.named_by_somebody` | more than none | see below |

**By reading:** the numbers do not say whether it is true or useful.

1. Read ten things and their links against the publisher's own page. This is where a reader that takes the wrong rows
   shows: numbers of a list of old medical devices looked as good as those of the newest plant equipment.
2. **Read every event that somebody's words lead to.** This is where false alarms show: "sterile water" was short, and a
   podcast had said "water".
3. Ask what a person would do with it, and what is missing for that.

**In Studio:** every kind of thing it brings, in the search, the details and the graph (the skill
`add-knowledge-source` has a script for it).

### What the default sources showed, 2026-12-30

| Source | In numbers | By reading |
| --- | --- | --- |
| `us-export-rules` | 86 rules, 45 countries, 6 goods, 204 links; 14 corrections and notices left out | 21 rules name no country or goods, such as those on tariffs. The rules on chips lead to Ford, General Motors, NETGEAR and Visteon by their own words |
| `usgs-earthquakes` | 6 of 462 | One in the open sea has no country, rightly. A country is too coarse: nobody is near "Japan" |
| `gdacs` | 5 of 129, 39 countries | Four are droughts over whole regions |
| `nhc-storms` | none | Out of season; it was not seen with a storm yet |
| `cisa-ics` | 1,209 weaknesses, 717 products, from the newest 150 advisories | No company report we have names such equipment. 11 weaknesses are on CISA's exploited list too |
| `misp-actors` | 1,145 groups; 75 meet ATT&CK by number and 94 links by its editors' word | 1,070 have no link: they are there to be found by name |
| `attack-flow` | 40 attacks, 602 links to techniques; 55 more name a number that is not among the current ones | It names what was done and not what was struck, so it leads to nobody |
| `ransomware-vulnerabilities` (2027-01-01) | 73 groups, 165 vulnerabilities, 287 statements that a group exploits one; no row left out. 154 of the 165 vulnerabilities are ones another source states, by their CVE number; 26 have the words the matrix puts in quotes beside the number, mostly the name the vulnerability goes by ("Log4Shell"). 12 groups are one with a group of ATT&CK or MISP, by name | 10 random rows of the publisher's tables: every statement is stored. 61 groups meet no other catalogue; 40 of them have the name of a malware or a tool of another catalogue (Conti, LockBit, Clop), and a group is not joined to a malware by name. The column holds gangs and ransomware families alike (WannaCry, NotPetya and ESXiArgs are malware): all are read as groups, as the column is named. The 11 vulnerabilities that no other source states are in the events list with only their number. The matrix writes one group two ways ("Black Basta", "BlackBasta"): its name without spaces is its key, so a group that is renamed is a new entity. Four groups are named in the development texts by exactly their name, all of them meant (BlackCat, LockBit, Qilin, The Gentlemen); no everyday word ("Fog", "Hello", "Play") matched. It says no day, so nothing tells when a vulnerability was exploited |

| `malpedia` | 3,873 families, 15,740 reports, 26,774 links. All 1,145 of its groups have the id that `misp-actors` gives them, so they are one thing | 24 random links of 2026: one or two are tutorials that only name a malware. 554 families have the name of an ATT&CK malware or tool. 3,361 reports it ties to nothing are left out |
| `orkl` | 1,019 reports of the last year, 193 links to groups; 14 without a title left out | Its own tags find a name anywhere in the text: "Earth Lusca" is on 303 of 1,027 reports, "Cron" on 48. So a report is on a group only when its title names it. In about 190 such links one is clearly wrong. The other reports are found by title and lead nowhere yet |

560 reports are in both catalogues and are joined by their address.

**FDA's shortages, the first one:** 1,112 packages made 70 shortages, 70 medicines and 88 makers with 350
links; nothing was left out. One maker, Fresenius Kabi, is in 31 of the 70. The two events that somebody's words led to
were both false, by the word "water", and are gone. None of 59 company reports names a medicine that is short, so it
stands alone until reports of hospitals or drug makers are read.

## What sources have asked of the platform so far

| Need | Found with | State |
| --- | --- | --- |
| Links between things of two sources | links to another source's thing | done: `id:` and `number:` ends |
| A feed that holds only the latest | disasters | done: `keeps` |
| A better reader on the same file | shortages | done |
| Terms, as for podcast feeds | all | done: `terms` |
| How long an event matters, and how long it is kept | disasters | done: `matters_days`, `keep_days` |
| Two names of one thing ("computer chips", "semiconductors") | trade rules | done, as a hint: "has the same name as" |
| A place, to say who is near | disasters | open: only countries |
| One report in two catalogues | reports | done: a web address is a public number too |
| What a report says, from its text | reports | open: only its title and address are read |
| What an attack struck, from its text | attack flows, campaigns | open |
| One event told by two sources (an earthquake of USGS and of GDACS) | disasters | open: it is there twice |
| Who exploits a vulnerability, on the event's page | ransomware matrix | open: the graph shows it; the event's page reads core relationships only, and "exploits" extends none |
