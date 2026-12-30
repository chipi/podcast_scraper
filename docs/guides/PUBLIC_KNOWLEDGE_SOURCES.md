# Public knowledge sources

How the platform keeps published datasets, such as MITRE ATT&CK, up to date, and how to add one. The design is in
[RFC-148](../rfc/RFC-148-typed-things-and-stored-links.md).

## What is kept up to date

| Source | What it holds | Found by |
| --- | --- | --- |
| MITRE ATT&CK: enterprise, industrial, mobile | groups, malware, campaigns, techniques, measures | its address |
| MITRE ATLAS | threats to AI systems | its address |
| MITRE CAPEC | ways to attack software; last released in January 2023 | its address |
| CISA known exploited vulnerabilities | weaknesses in use, with their products | its address |
| CISA advisories with a STIX file | one report each | CISA's own list of advisories |

`podcast_scraper knowledge known` lists them all. Three example reports are there too, and are not refreshed.

## Turn it on

1. Add the job to the jobs worker's schedule file:

   ```yaml
   data_jobs:
     - name: knowledge-daily
       cron: "30 5 * * *"
       kind: knowledge
       enabled: true
   ```

2. Give the worker `pipeline_rw`, since the job writes corpus rows. A worker whose schedule does not name the job does
   not have it, and needs nothing new.

To run it once by hand: `podcast_scraper knowledge refresh`.

## What a run does

- The same file writes nothing.
- A changed file becomes a new release. What is gone is closed, not deleted.
- A file that is older or much smaller than the one held is refused, and the one held stays.
- One source that fails does not stop the others. The run then ends as failed and names it.
- **A new source is stored and not shown.** An operator looks at its licence and says so:
  `podcast_scraper knowledge show cisa-kev yes --by <name>`.
- **Or an operator agrees to all of these sources once.** Set `PODCAST_KNOWLEDGE_SHOW` for the worker to who agreed
  and when, such as `agreed by the operator, 2026-12-30`. Then each is shown as it comes in, new advisories too. One
  that somebody set to `no` stays hidden.

## Add a source

1. If it comes as STIX 2.1, add a `DatasetSpec` with `refresh=True` to `dataset_readers` in `security_knowledge.py`, or
   to the `dataset_readers` of your own extension. State the licence as its publisher does.
2. In another form, write a `Reader`: a function from the file's bytes to a `Release`.
3. If the publisher gives each report its own file, give the reader a `discover` function that returns those there are
   now. Take only addresses on the publisher's own site.
