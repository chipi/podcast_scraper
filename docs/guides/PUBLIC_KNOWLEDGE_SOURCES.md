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

## The default sources

The list is `src/podcast_scraper/knowledge_sources.yaml`. Each row says what its publisher allows, in the publisher's own
words, and when somebody last read them.

| Name | What it brings | Kind of event |
| --- | --- | --- |
| `attack-enterprise`, `attack-ics`, `attack-mobile` | groups, campaigns, malware, techniques, measures | attacks |
| `atlas` | attacks on AI systems | |
| `capec` | patterns of attack; last released in January 2023 | |
| `cisa-kev` | weaknesses in use, each with its product | weaknesses |
| `cisa-advisories` | every advisory on CISA's list that has a STIX file | |
| `cisa-aa23-353a` | one older advisory | |
| `fda-shortages` | medicines that are short, with their makers and reasons | shortages |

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
  of it stays.
- A file that is older or much smaller than the one held is refused, and the one held stays.
- One source that fails does not stop the others. The run then ends as failed and names it.
- A new source is hidden until somebody agrees: for all of them by `PODCAST_KNOWLEDGE_SHOW`, for your own by
  `show: true`, or for one by `podcast_scraper knowledge show <name> yes --by <who>`. One set to `no` stays hidden.

## Bring your own source

Write a file and name it in `PODCAST_KNOWLEDGE_SOURCES`:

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

Keys are named as `${VARIABLE}` and read from the environment. A file that holds a key itself is refused. Then run
`podcast_scraper knowledge refresh`, and `podcast_scraper knowledge known` to see the list.

## Add a default source

1. **Read the terms first.** Quote the sentence that allows showing the data. No such sentence is an answer too: write
   `unclear`.
2. **Look at real data** before writing a reader: how many rows, how often it changes, what a row stands for, whether
   the file holds all or only the latest, and what changes in it without meaning (the time of the answer).
3. **Decide what a thing is.** A row is seldom one: FDA's 1,112 packages are 70 shortages. Use the publisher's permanent
   key, never the name.
4. **Decide what it strikes.** An event needs a link to a thing that somebody can name: a product, a company, a country.
   Declare the kind with `event=True` and the link with `strikes=True`, and the Risks page has it.
5. **Write the reader** in `event_knowledge.py` or `security_knowledge.py`: a function from bytes to a `Release`. Add
   `gather` when the source has several pages or files. Refuse what is not whole.
6. **Add the row** to the list, with its terms and what it is for.
7. **Load and assess it** (below), look at it in Studio, and write down what you found.

## Assess a source

**In numbers:** `podcast_scraper knowledge assess <name>`.

| Look at | A good sign | Ask when it is not |
| --- | --- | --- |
| `release.left_out` | empty, or a reason you expected | is the reader dropping something real? |
| `release.days_old` | as fresh as the publisher promises | is the address an old copy? |
| `whole.without_any_link` | few | what is the thing for, if nothing leads to it? |
| `whole.same_kind_and_name` | none | two things, or one with two keys? |
| `shared` | some, for a source about the same world | should the two meet by a number? |
| `events.named_by_somebody` | more than none | see below |

**By reading:** the numbers do not say whether it is true or useful.

1. Read ten things and their links against the publisher's own page.
2. **Read every event that somebody's words lead to.** This is where false alarms show: "sterile water" was short, and a
   podcast had said "water".
3. Ask what a person would do with it, and what is missing for that.

**The first one, FDA's shortages, 2026-12-30:** 1,112 packages made 70 shortages, 70 medicines and 88 makers with 350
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
| How long an event matters, and how long it is kept | disasters | open |
| A place, to say who is near | disasters | open: only countries |
