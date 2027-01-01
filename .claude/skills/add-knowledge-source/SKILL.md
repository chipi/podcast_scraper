---
name: add-knowledge-source
description: Take a published data source (a STIX or TAXII feed, a government list, a JSON/CSV/RSS feed of events) into the platform properly — read its terms, look at the real data, decide what is a thing and what it strikes, write the reader and its list row, load it, assess it in numbers and by reading, check it in Studio (list, details, graph), and write down what it showed. Use when asked to "add a source", "onboard a feed", "bring in <publisher>'s data", "validate this source", or "is this source any good".
---

# add-knowledge-source

`docs/guides/PUBLIC_KNOWLEDGE_SOURCES.md` describes the list, the readers and the assessment: read it first. This is the
order of work and what goes wrong.

One source at a time, to the end. The mistakes show only when it is loaded beside the others.

## Order

1. **Agree on it.** The operator agrees to a source before it is a default. Say what it is for, how much comes in, how it
   is kept sensible (a threshold, only current ones), and what its terms say.
2. **Terms.** Fetch the page and copy the sentence. A sentence from memory was wrong the first time. Compare the credit
   line with what the publisher asks for, down to the year.
3. **Look.** Save one real sample in the scratchpad. Count rows, print one, list the statuses and dates. Fetch it twice:
   what differs without meaning has to be left out in `gather`.
4. **Decide**, in two or three lines for the operator: what a thing is, its permanent key, what the event strikes, what
   is left out.
5. **Write** the reader, the kinds and links, the properties it states (declared under `properties` in the module's
   ontology file, or Studio shows none of them), the row with `terms` and `about`, and tests from a few made-up rows:
   one thing out of several rows, what is left out and counted, a file that is not whole.
6. **Load** on a development database: `podcast_scraper knowledge load <name>`, twice. The second says `unchanged`. With
   several new sources, also `knowledge refresh` twice on an empty database: the order of the list matters there.
7. **Assess in numbers:** `podcast_scraper knowledge assess <name>`.
8. **Assess by reading.** Ten things against the publisher's page. Every event under `events`, with the words that led to
   it: `such_as` names some, the Risks page all.
9. **Studio:** restart its API first, then
   `node .claude/skills/add-knowledge-source/scripts/look.mjs "<event>" "<thing>" <dir>` prints what the list, the details,
   the chain, the search and the panel say, and saves four pictures. Look at `chain.png`: can a person read the story from
   the event to who needs what it struck? A new kind gets its look in the module's ontology file, under `looks` (the icon's file goes beside it, with its licence, and the look says whose it is in `icon_credit`): an icon
   (the publisher's own first: for a STIX type the one OASIS shows for it; for what nobody has drawn, Tabler's, under MIT), a shape for its family (events are octagons) and a size. A link's name reads as a sentence
   from the first thing to the second. Then `look.mjs kinds`: one thing of every kind, its details and links.
10. **Fit.** Which facts, companies or other sources does it meet? None is a finding: write what is missing.
11. **Write it down:** the source's row and its assessment in the guide, and a new need of the platform in its last table.

## What went wrong before

- **An everyday word as another name.** "Water" is a substance of a medicine that is short, and a podcast said "water".
  Check the shortest names first.
- **A list of the newest only.** What drops out of it is not gone: `keeps: true`.
- **A pattern that takes the wrong files.** `icsma?` matched medical advisories only, and all numbers looked fine. Print
  the dates and names of what was read.
- **The same title many times.** 30 rules were called "Additions to the Entity List": put the day into the name.
- **A public number among the other names** (`G0006`). As a number it joins two sources, as a name it does nothing.
- **YAML words.** `off`, `on`, `yes` and `no` are read as true or false: quote them, and do not use them as keys.
- **A kind needs two real examples** and a counter-example, or the registry refuses to start.

## Not covered

Agreeing to a source for the operator, private sources (they go into a deployment's own list), and sources that need a
model to be read.
